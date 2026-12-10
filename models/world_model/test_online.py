"""OnlineMonitor (streaming, closed loop) against the offline pipeline (predict_split -> Scorer -> cusum).

    env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python -m pytest models/world_model/test_online.py -v
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from isaac.interface import REPO_ROOT, load_interface
from models.world_model.dataset import WMData
from models.world_model.ensemble import WorldModel, load_model
from models.world_model.evaluate import Scorer, predict_split
from models.world_model.layout import load_layout
from models.world_model.online import OnlineMonitor
from models.world_model.surprisal import cusum

DEPLOYED = REPO_ROOT / "logs/wm/2026-11-07_22-45-27_w4_wm_nominal/model_fall.pt"
REAL_SPLIT = REPO_ROOT / "logs/wm_data/w7_events_test"


def offline_alarms(d: WMData, model: WorldModel, itf: dict):
    """The offline reference: x, g, alarm [N, T] with the yaml's surprisal parameters (per-env h, spike_z)."""
    sp = itf["world_model"]["surprisal"]
    names = d.layout.policies
    dev = d.frames.device

    def per_env(key):
        return torch.tensor([float(sp["per_policy"][n][key]) for n in names], device=dev)[d.policy_id][:, None]

    P = predict_split(model, d)
    sc = Scorer(d, P, torch.tensor(sp["var_floor"], device=dev), int(sp["warmup_steps"]))
    S = sc.raw(torch.tensor(sp["weights"], device=dev), float(sp["clip_z2"]), sp["statistic"])
    x = (S - per_env("m0")) / per_env("s0")
    spike = sc.spike() > per_env("spike_z")
    alarm, g = cusum(x, sc.scored, sc.reset, per_env("k")[:, 0], per_env("h")[:, 0], spike=spike)
    return x, g, alarm, sc.scored


def stream(d: WMData, model: WorldModel, itf: dict):
    lay = d.layout
    mon = OnlineMonitor(model, d.policy_id, itf=itf)
    proprio_dim = 48
    xs, gs, al, sc = [], [], [], []
    for t in range(d.T):
        obs = torch.zeros(d.N, proprio_dim + 187, device=d.frames.device)
        obs[:, torch.as_tensor(lay.frame_idx, device=obs.device)] = d.frames[:, t]
        obs[:, proprio_dim:] = d.scan[:, t].float()
        out = mon.step(obs, d.action[:, t], d.episode_step[:, t])
        xs.append(out["x"]), gs.append(out["g"]), al.append(out["alarm"]), sc.append(out["scored"])
    return torch.stack(xs, 1), torch.stack(gs, 1), torch.stack(al, 1), torch.stack(sc, 1)


def write_random_split(path: Path, T: int, N: int, done_at: dict, seed: int = 0):
    """Random frames in collect_wm_data.py's format; done_at {env: [steps]} end an episode in those steps."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    term = np.zeros((T, N), bool)
    for n, steps in done_at.items():
        term[steps, n] = True
    es = np.zeros((T, N), np.int16)
    for t in range(1, T):
        es[t] = np.where(term[t - 1], 0, es[t - 1] + 1)
    fields = {
        "proprio": rng.normal(size=(T, N, 48)).astype(np.float32) * 0.3,
        "scan": rng.uniform(-0.5, 0.5, size=(T, N, 187)).astype(np.float16),
        "action": rng.normal(size=(T, N, 12)).astype(np.float32),
        "root_pos": np.zeros((T, N, 3), np.float32),
        "root_quat": np.tile(np.array([1, 0, 0, 0], np.float32), (T, N, 1)),
        "episode_step": es,
        "terminated": term,
        "truncated": np.zeros((T, N), bool),
        "push": np.zeros((T, N), bool),
    }
    for k, v in fields.items():
        np.save(path / f"{k}.npy", v)
    np.savez(path / "env_info.npz", policy_id=(np.arange(N) % 2).astype(np.int8), noise_std=np.zeros(N, np.float32),
             event_type=np.zeros(N, np.int8))
    (path / "meta.json").write_text(json.dumps({"steps_written": T}))


def test_stream_matches_offline_synthetic(tmp_path):
    """Random model and frames, with episode resets mid-recording: the streamed x, g and alarms equal the
    offline pipeline's, including the warmup and the g reset at episode starts."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(0)
    itf = load_interface()
    lay = load_layout(itf)
    T, N = 90, 6
    write_random_split(tmp_path, T, N, done_at={0: [30], 3: [10, 60], 5: [44]})
    d = WMData(tmp_path, device="cpu", layout=lay)
    model = WorldModel(dyn_dim=lay.dyn_dim, n_policy=len(lay.policies), state_dim=lay.state_dim, E=2, hidden=(32, 32))
    with torch.no_grad():
        model.out_std.fill_(0.05)  # small predicted variance -> large z, so CUSUM and spike alarms both occur
        model.max_logvar.fill_(-2.0)
    model.eval()
    x0, g0, a0, s0 = offline_alarms(d, model, itf)
    x1, g1, a1, s1 = stream(d, model, itf)
    assert torch.equal(s0, s1)
    assert s0.any() and (~s0).any()
    torch.testing.assert_close(torch.where(s0, x1, 0), torch.where(s0, x0, 0), rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g1, g0, rtol=1e-5, atol=1e-4)
    assert torch.equal(a0, a1)
    assert a0.sum() >= 3, "the test should exercise alarms"
    # nothing is scored during the first warmup steps of every episode
    warm = int(itf["world_model"]["surprisal"]["warmup_steps"])
    assert not s1[d.episode_step < warm].any()


@pytest.mark.skipif(not (DEPLOYED.exists() and (REAL_SPLIT / "meta.json").exists()), reason="needs logs/ (deployed run + w7_events_test)")
def test_stream_matches_offline_deployed():
    """The deployed model on 300 envs of w7_events_test (events at step 200): same alarms as offline."""
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    itf = load_interface()
    model, _ = load_model(DEPLOYED, dev)
    d = WMData(REAL_SPLIT, device=dev, envs=np.arange(300))
    x0, g0, a0, s0 = offline_alarms(d, model, itf)
    x1, g1, a1, s1 = stream(d, model, itf)
    assert torch.equal(s0, s1)
    assert torch.allclose(torch.where(s0, x1, 0), torch.where(s0, x0, 0), rtol=1e-4, atol=1e-3)
    assert torch.allclose(g1, g0, rtol=1e-4, atol=1e-2)
    diff = a0 != a1
    assert diff.sum() <= max(1, int(0.01 * a0.sum())), f"{int(diff.sum())} alarm flips of {int(a0.sum())}"
    assert a0.sum() > 50  # events (ice, pushes) raise alarms
