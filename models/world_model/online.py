"""Streaming world-model monitor for closed-loop use (experiment 1): the per-step surprisal + CUSUM of
robot_interface.yaml world_model, vectorized over envs. It is the online twin of the offline pipeline
(evaluate.predict_split -> Scorer -> surprisal.cusum) and is tested against it (test_online.py).

Per policy step t, after the policy produced a_t (the order Unity's WorldModelMonitor uses):
  1. score s_t against the prediction made at t-1 (if the episode step is >= warmup_steps):
     z, S, x = (S - m0) / s0, g = max(0, g + x - k); alarm if g > h (CUSUM) or max |z[spike_dims]| > spike_z;
     then g = 0. g = 0 on every episode start.
  2. push frame t into the model's own 6-frame buffer (filled with the frame on an episode start),
     assemble wm_in(t) = [history, a_t, scan_t, policy one-hot] and predict s_{t+1}.

  mon = OnlineMonitor.from_run("logs/wm/<run>", policy_id, device="cuda")
  out = mon.step(obs["policy"], actions, env.episode_length_buf)   # out["alarm"] [N] bool
"""

from __future__ import annotations

from pathlib import Path

import torch

from isaac.interface import load_interface, obs_term_slices

from .ensemble import WorldModel, load_model
from .layout import load_layout
from .surprisal import SPIKE_DIMS, score, spike_stat, zscores


class OnlineMonitor:
    def __init__(self, model: WorldModel, policy_id: torch.Tensor, itf: dict | None = None,
                 z_bias: torch.Tensor | None = None, z_scale: torch.Tensor | None = None, round_scan: bool = True):
        """policy_id [N] long: index into world_model.policies (v1 = 0, v2 = 1). z_bias / z_scale: the engine
        corrections (default: the yaml's, identity in Isaac Lab). round_scan: round the scan to float16 as in the recorded
        data the thresholds were calibrated on."""
        itf = itf or load_interface()
        self.model, self.lay = model, load_layout(itf)
        sp = itf["world_model"]["surprisal"]
        if list(sp["spike_dims"]) != list(SPIKE_DIMS):
            raise ValueError(f"spike_dims {sp['spike_dims']} != surprisal.SPIKE_DIMS {SPIKE_DIMS}")
        dev = next(model.parameters()).device
        f32 = dict(dtype=torch.float32, device=dev)
        self.device, self.N = dev, len(policy_id)
        self.policy_id = policy_id.to(dev).long()
        self.w = torch.tensor(sp["weights"], **f32)
        self.var_floor = torch.tensor(sp["var_floor"], **f32)
        self.z_bias = torch.as_tensor(z_bias if z_bias is not None else sp["z_bias"], **f32)
        self.z_scale = torch.as_tensor(z_scale if z_scale is not None else sp["z_scale"], **f32)
        self.clip, self.stat, self.warmup = float(sp["clip_z2"]), sp["statistic"], int(sp["warmup_steps"])
        pp = sp["per_policy"]
        names = self.lay.policies

        def per_env(key: str) -> torch.Tensor:
            return torch.tensor([float(pp[n][key]) for n in names], **f32)[self.policy_id]

        self.m0, self.s0, self.k, self.h, self.spike_z = (per_env(k) for k in ("m0", "s0", "k", "h", "spike_z"))
        sl = obs_term_slices(itf)["height_scan"]
        self.scan_sl = sl
        self.round_scan = round_scan
        self.frame_idx = torch.as_tensor(self.lay.frame_idx, device=dev)
        self.state_idx = torch.as_tensor(self.lay.state_in_frame, device=dev)
        self.perm = torch.as_tensor(self.lay.hist_perm, device=dev)
        self.onehot = torch.nn.functional.one_hot(self.policy_id, len(names)).float()
        H, F, S = self.lay.history_length, self.lay.frame_dim, self.lay.state_dim
        self.hist = torch.zeros(self.N, H, F, **f32)
        self.mu = torch.zeros(self.N, S, **f32)
        self.var = torch.ones(self.N, S, **f32)
        self.has_pred = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.g = torch.zeros(self.N, **f32)
        self.started = False
        self._pending = None

    @classmethod
    def from_run(cls, run: str | Path, policy_id: torch.Tensor, checkpoint: str = "model_fall.pt", device: str = "cuda",
                 **kw) -> "OnlineMonitor":
        model, _ = load_model(Path(run) / checkpoint, device)
        return cls(model, policy_id, **kw)

    @torch.no_grad()
    def step(self, obs_policy: torch.Tensor, action: torch.Tensor, episode_step: torch.Tensor) -> dict[str, torch.Tensor]:
        """score(o_t) then predict(o_t, a_t). Returns score()'s dict plus fall_prob [N, 3] for t."""
        out = self.score(obs_policy, episode_step)
        out["fall_prob"] = self.predict(obs_policy, action)
        return out

    @torch.no_grad()
    def score(self, obs_policy: torch.Tensor, episode_step: torch.Tensor) -> dict[str, torch.Tensor]:
        """Score s_t (from o_t) against the prediction made at t-1; update the CUSUM. It does not depend on a_t, so a
        closed loop can act on the alarm in the same step. Must be followed by predict() for the same step.
        obs_policy [N, 235] (rough-layout policy group), episode_step [N] (env.episode_length_buf when o_t was
        computed). Returns alarm / cusum_alarm / spike_alarm / scored [N] bool, x, g (after the alarm reset) and
        spike (max |z| over spike_dims) [N]."""
        obs_policy = obs_policy.to(self.device).float()
        es = episode_step.to(self.device)
        frame = obs_policy[:, self.frame_idx]
        s = frame[:, self.state_idx]
        reset = es == 0
        scored = self.has_pred & ~reset & (es >= self.warmup)
        z = zscores(s, self.mu, self.var, self.var_floor, self.z_bias, self.z_scale)
        S = score(z, self.var, self.var_floor, self.w, self.clip, self.stat)
        x = (S - self.m0) / self.s0
        g = torch.where(reset, torch.zeros_like(self.g), self.g)
        g = torch.where(scored, torch.clamp(g + x - self.k, min=0.0), g)
        spike = spike_stat(z)
        cus = scored & (g > self.h)
        spk = scored & (spike > self.spike_z)
        alarm = cus | spk
        self.g = torch.where(alarm, torch.zeros_like(g), g)
        self._pending = (frame, s, reset)
        return {"alarm": alarm, "cusum_alarm": cus, "spike_alarm": spk, "scored": scored, "x": x, "g": self.g.clone(),
                "spike": spike}

    @torch.no_grad()
    def predict(self, obs_policy: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Push frame t into the history and predict s_{t+1} from wm_in(t) with a_t [N, 12]. Returns fall_prob [N, 3]."""
        if self._pending is None:
            raise RuntimeError("call score() for this step first")
        frame, s, reset = self._pending
        self._pending = None
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # as models.world_model.evaluate (thresholds were set there)
        try:
            fill = reset | (not self.started)
            H = self.lay.history_length
            shifted = torch.cat([self.hist[:, 1:], frame[:, None]], dim=1)
            self.hist = torch.where(fill[:, None, None], frame[:, None].expand(-1, H, -1), shifted)
            scan = obs_policy.to(self.device).float()[:, self.scan_sl]
            if self.round_scan:
                scan = scan.half().float()
            wm_in = torch.cat([self.hist.reshape(self.N, -1)[:, self.perm], action.to(self.device).float(), scan, self.onehot], 1)
            p = self.model.predictive(wm_in)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        St = self.lay.state_dim
        self.mu = s + p["delta_mean"][:, :St]
        self.var = p["delta_var"][:, :St]
        self.has_pred = torch.ones_like(self.has_pred)
        self.started = True
        return p["fall_prob"]
