"""Closed-loop slowdown tests in Isaac Lab.

W6 (terrain risk): does slowing down where the model sees risk ahead reduce falls on unseen terrain, and what does
it cost in speed? W8 experiment 1 (surprisal): does an alarm of the world model, answered with the cautious gait
or a reset of v2's adaptation history, reduce falls after a physics change (experiments/w8_closed_loop/)?

Terrain: --terrain geo_test (seed 700), ice_test (seed 900, with its ice patches, half of them hidden; see
isaac/ice.py) or events_test (seed 310: clean conditions, difficulty 0-0.5; at --event_step every env gets one
event EVENTS[i % 7] of isaac/wm_splits.py: none, mu 0.3 / 0.1 / 0.05 on all feet, mu 0.05 on one foot, a push of
0.5 / 1.0 m/s), never trained on; rollouts are varied with --seed. With ice terrain, --ice_view sets what the risk
model is shown: map (visible patches only, as recorded), all (every patch drawn) or none (all ice hidden); falls are
classified by the ice under the feet in the last second (visible / hidden / none). Env i runs policy
(v2, v2, v1)[i % 3]. Commands are restricted to mostly-forward ones (vx 0.3-1.0, |vy| <= 0.2, |wz| <= 0.5),
the range the egocentric window covers. The cautious gait (robot_interface.yaml policies.v2.cautious_gait) is applied
by writing the clamped command into obs["policy"][:, 9:12], which both policies read; the command term itself is
left alone.

Modes (W6; the risk and random triggers update every 0.2 s and hold the cautious gait for terrain_risk.slowdown.hold_s):
  none    never slow down
  risk    slow down when risk ahead (h25) > the policy's threshold (--trigger 10pct|20pct from the eval results)
  random  slow down at random with the cautious fraction --cautious_frac (one number, or v1=..,v2=.. per policy)
  always  always cautious
Modes (W8; triggered every policy step, answered with --response for --hold_s):
  surprisal       world-model alarm (models/world_model/online.py, the yaml's Isaac thresholds)
  yoked           the alarm trains of another run (--yoke_from its alarms.csv.gz), permuted across envs of the same
                  event type and policy: same timing relative to the event, no link to this robot's state
  oracle          the true disturbance: events_test - the event itself (mu / foot: a CUSUM-type alarm, push:
                  spike-type); ice_test - a foot on ice (any patch) this step
  risk+surprisal  both the W6 risk rule (with its own hold) and the surprisal alarm
Responses:
  hold    cautious gait for --hold_s after every trigger (later triggers extend it)
  latch   CUSUM-type trigger: cautious until the episode ends; spike-type (a push): as hold
  reset   clear v2's proprio_history (refilled with the next frame, as at an episode start); no cautious gait
--latency 1 (default, Unity's order): a trigger seen at step t acts from step t+1; 0: in step t, before the policy.
With --wm_run the world model also runs in every other mode, as a shadow monitor: its alarms are recorded
(first alarm after the event, alarm counts) without acting on them.

  PATH=~/miniforge3/envs/env_isaaclab/bin:$PATH python isaac/eval_risk_slowdown.py --mode risk --trigger 10pct \
    --risk_run logs/terrain_risk/<run> --risk_eval experiments/w6_terrain_risk/results.json \
    --v2 <student ckpt> --v1 <v1 ckpt> --out experiments/w6_terrain_risk/slowdown.jsonl
  ... --terrain events_test --mode surprisal --response hold --wm_run logs/wm/<run> --fixed_command \
    --num_envs 4095 --run_id <id> --out experiments/w8_closed_loop/isaac/results.jsonl
--run_id also writes <out dir>/runs/<run_id>/{per_env.csv.gz, alarms.csv.gz, args.json} (format in isaac/closed_loop_summary.py).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

W6_MODES = ["none", "risk", "random", "always"]
W8_MODES = ["surprisal", "yoked", "oracle", "risk+surprisal"]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--mode", required=True, choices=W6_MODES + W8_MODES)
parser.add_argument("--trigger", default="10pct", choices=["10pct", "20pct"])
parser.add_argument("--cautious_frac", default=None, help="random mode: target fraction of cautious time (or v1=..,v2=..)")
parser.add_argument("--risk_run", default=None, help="risk modes: terrain-risk run dir")
parser.add_argument("--risk_eval", default=None, help="risk modes: results.json of models.terrain_risk.evaluate (trigger thresholds)")
parser.add_argument("--v2", required=True)
parser.add_argument("--v1", required=True)
parser.add_argument("--num_envs", type=int, default=1023)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=0, help="rollout seed (the terrain is always the split's)")
parser.add_argument("--terrain", default="geo_test", choices=["geo_test", "ice_test", "events_test"])
parser.add_argument("--ice_view", default="map", choices=["map", "all", "none"], help="ice channel shown to the risk model")
parser.add_argument("--risk_kind", default="total", choices=["total", "ice_excess", "deployed"],
                    help="risk mode: trigger on the total risk ahead, or only on the risk the ice adds (ice shown - none); "
                         "deployed: per policy as robot_interface.yaml terrain_risk.slowdown.trigger (v1 ice_excess, v2 total)")
parser.add_argument("--response", default="hold", choices=["hold", "latch", "reset"], help="W8 modes: answer to a trigger")
parser.add_argument("--hold_s", type=float, default=2.0, help="W8 modes: cautious time after a trigger")
parser.add_argument("--latency", type=int, default=1, choices=[0, 1], help="W8 modes: steps from trigger to response")
parser.add_argument("--wm_run", default=None, help="world-model run dir (surprisal modes; elsewhere a shadow monitor)")
parser.add_argument("--wm_checkpoint", default="model_fall.pt")
parser.add_argument("--yoke_from", default=None, help="yoked mode: alarms.csv(.gz) of the donor run (same terrain, envs, seed)")
parser.add_argument("--yoke_seed", type=int, default=0)
parser.add_argument("--event_step", type=int, default=250, help="events_test: step of the event")
parser.add_argument("--fixed_command", action="store_true", help="one command per episode (keeps envs paired across arms)")
parser.add_argument("--run_id", default=None, help="also write per-env results to <out dir>/runs/<run_id>/")
parser.add_argument("--out", required=True)
args_cli, _ = parser.parse_known_args()
if args_cli.mode in ("risk", "risk+surprisal") and not (args_cli.risk_run and args_cli.risk_eval):
    parser.error(f"--mode {args_cli.mode} needs --risk_run and --risk_eval")
if args_cli.mode in ("surprisal", "risk+surprisal") and not args_cli.wm_run:
    parser.error(f"--mode {args_cli.mode} needs --wm_run")
if args_cli.mode == "yoked" and not args_cli.yoke_from:
    parser.error("--mode yoked needs --yoke_from")
if args_cli.mode == "random" and args_cli.cautious_frac is None:
    parser.error("--mode random needs --cautious_frac")
if args_cli.mode == "oracle" and args_cli.terrain == "geo_test":
    parser.error("--mode oracle needs events_test or ice_test")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(namespace=args_cli)
args_cli.headless = True
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaac.bmb_tasks  # noqa: E402, F401
from isaac.bmb_tasks.go2_v2_env_cfg import Go2V2EnvCfg_PLAY  # noqa: E402
from isaac.interface import load_interface  # noqa: E402
from isaac.policy_loader import load_policy, policy_input  # noqa: E402
from isaac.terrain_map import raycast_height_map  # noqa: E402
from isaac.ice import IcePhysics, IceSpec, grid_meta, make_ice_map  # noqa: E402
from isaac.wm_splits import EVENTS, ICE_SPLITS, POLICY_IDS, POLICY_PATTERN, SPLITS, configure  # noqa: E402
from models.terrain_risk.evaluate import risk_ahead  # noqa: E402
from models.terrain_risk.model import load_risk_model  # noqa: E402
from models.terrain_risk.patches import HeightMap, load_risk_layout  # noqa: E402
from isaac.bmb_tasks.go2_v2_env_cfg import FEET  # noqa: E402

_SLOW = load_interface()["terrain_risk"]["slowdown"]
_DT = load_interface()["timing"]["policy_dt"]
UPDATE_EVERY, HOLD = round(_SLOW["update_period_s"] / _DT), round(_SLOW["hold_s"] / _DT)
ICE_WINDOW = round(1.0 / _DT)  # a fall counts as an ice fall if a foot was on ice within the last second
EVENT_TERRAIN = args_cli.terrain == "events_test"
CSV_COLUMNS = ["run_id", "engine", "terrain", "seed", "mode", "response", "hold_s", "latency", "policy", "env", "event",
               "alive_at_event", "fell_after_event", "fall_step", "post_steps", "dist_post_m", "cautious_steps_post",
               "first_alarm_step", "n_alarms_post", "falls_total", "dist_total_m", "cautious_steps_total", "alarms_total",
               "falls_ice_none", "falls_ice_visible", "falls_ice_hidden"]


def per_policy_value(spec: str, pid: torch.Tensor) -> torch.Tensor:
    """'0.4' -> 0.4 for every env; 'v1=0.05,v2=0.03' -> per env by policy."""
    if "=" not in spec:
        return torch.full(pid.shape, float(spec), device=pid.device)
    vals = dict(kv.split("=") for kv in spec.split(","))
    out = torch.empty(pid.shape, device=pid.device)
    for name, i in POLICY_IDS.items():
        out[pid == i] = float(vals[name])
    return out


def load_yoked(path: str, N: int, T: int, event_type: torch.Tensor, pid: torch.Tensor, seed: int, dev) -> tuple:
    """Donor alarms [N, T] (cusum-type, spike-type), env i taking the train of another env of its stratum (event
    type, policy): a random order of the stratum, each env getting its successor's train (never its own)."""
    cus = torch.zeros(N, T, dtype=torch.bool)
    spk = torch.zeros(N, T, dtype=torch.bool)
    with (gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)) as f:
        for row in csv.DictReader(f):
            e, t = int(row["env"]), int(row["step"])
            if e < N and t < T:
                (spk if row["kind"] == "spike" else cus)[e, t] = True
    g = torch.Generator().manual_seed(seed)
    donor = torch.arange(N)
    strata = event_type.cpu() * 10 + pid.cpu()
    for s in strata.unique():
        idx = (strata == s).nonzero().squeeze(1)
        if len(idx) < 2:
            continue
        order = idx[torch.randperm(len(idx), generator=g)]
        donor[order] = order.roll(-1)
    return cus[donor].to(dev), spk[donor].to(dev), donor


def main():
    N, T = args_cli.num_envs, args_cli.steps
    w8 = args_cli.mode in W8_MODES
    cfg = Go2V2EnvCfg_PLAY()
    tseed = SPLITS[args_cli.terrain]["seed"]
    configure(cfg, args_cli.terrain, N, tseed, args_cli.event_step)  # terrain of the split
    r = cfg.commands.base_velocity.ranges
    r.lin_vel_x, r.lin_vel_y, r.ang_vel_z = (0.3, 1.0), (-0.2, 0.2), (-0.5, 0.5)
    if args_cli.fixed_command:
        cfg.commands.base_velocity.resampling_time_range = (1.0e3, 1.0e3)
    env = gym.make("BMB-Go2-Rough-v2-Play", cfg=cfg).unwrapped
    dev = env.device
    robot = env.scene["robot"]
    need_risk = args_cli.mode in ("risk", "risk+surprisal")
    hm = None
    if need_risk or args_cli.terrain in ICE_SPLITS:
        hmap, hmeta = raycast_height_map(cfg.scene.terrain.terrain_generator, device=dev)
        hm = HeightMap(hmap, hmeta, device=dev)
    ice = ice_map = None
    if args_cli.terrain in ICE_SPLITS:
        grid = grid_meta(cfg.scene.terrain.terrain_generator)
        assert all(grid[k] == hmeta[k] for k in ("res", "x_min", "y_min", "nx", "ny")), (grid, hmeta)
        codes, _ = make_ice_map(cfg.scene.terrain.terrain_generator, grid, tseed, IceSpec(hidden_frac=ICE_SPLITS[args_cli.terrain]))
        foot_ids, _ = robot.find_bodies(FEET, preserve_order=True)
        ice = IcePhysics(env, codes, grid, load_interface()["terrain_risk"]["ice"]["friction"], foot_ids)
        ice_map = HeightMap(codes, grid, device=dev)
    cg = load_interface()["policies"]["v2"]["cautious_gait"]

    nets = {"v2": load_policy("student", args_cli.v2).to(dev), "v1": load_policy("v1", args_cli.v1).to(dev)}
    kinds = {"v2": "student", "v1": "v1"}
    owner = [POLICY_PATTERN[i % len(POLICY_PATTERN)] for i in range(N)]
    masks = {p: torch.tensor([o == p for o in owner], device=dev) for p in nets}
    pid = torch.tensor([POLICY_IDS[o] for o in owner], device=dev)
    env_idx = torch.arange(N, device=dev)
    event_type = env_idx % len(EVENTS) if EVENT_TERRAIN else torch.zeros(N, dtype=torch.long, device=dev)
    event_step = args_cli.event_step if EVENT_TERRAIN else 0

    if need_risk:
        lay = load_risk_layout()
        model, _ = load_risk_model(Path(args_cli.risk_run) / "model.pt", dev)
        tabs = json.loads(Path(args_cli.risk_eval).read_text())
        kinds_by_policy = ({p: args_cli.risk_kind for p in POLICY_IDS} if args_cli.risk_kind != "deployed"
                           else dict(load_interface()["terrain_risk"]["slowdown"]["trigger"]))
        key = {"total": "trigger_thresholds", "ice_excess": "trigger_thresholds_ice_excess"}
        thr = torch.where(pid == POLICY_IDS["v1"],
                          torch.tensor(tabs[key[kinds_by_policy["v1"]]]["v1"][f"trigger_{args_cli.trigger}"], device=dev),
                          torch.tensor(tabs[key[kinds_by_policy["v2"]]]["v2"][f"trigger_{args_cli.trigger}"], device=dev))
        excess_env = torch.tensor([kinds_by_policy[o] == "ice_excess" for o in owner], device=dev)
        print(f"[slowdown] risk triggers {kinds_by_policy}, thresholds v1 {float(thr[pid == 0][0]):.5f} "
              f"v2 {float(thr[pid == 1][0]):.5f}", flush=True)
    p_rand = 0.0
    if args_cli.mode == "random":
        if "=" in args_cli.cautious_frac:
            p_rand = 1.0 - (1.0 - per_policy_value(args_cli.cautious_frac, pid)) ** (UPDATE_EVERY / HOLD)
        else:  # one fraction for all envs, in Python floats as the W6 runs
            p_rand = 1.0 - (1.0 - float(args_cli.cautious_frac)) ** (UPDATE_EVERY / HOLD)

    mon = None
    if args_cli.wm_run:
        from models.world_model.online import OnlineMonitor

        mon = OnlineMonitor.from_run(args_cli.wm_run, pid, checkpoint=args_cli.wm_checkpoint, device=dev)
    yoke_cus = yoke_spk = None
    if args_cli.mode == "yoked":
        yoke_cus, yoke_spk, _ = load_yoked(args_cli.yoke_from, N, T, event_type, pid, args_cli.yoke_seed, dev)
    hold_w8 = round(args_cli.hold_s / _DT)
    fric = env.event_manager.get_term_cfg("foot_friction_reset")
    push_gen = torch.Generator(device=dev).manual_seed(10_000 + args_cli.seed)  # push directions: paired across arms
    hist_buffers = env.observation_manager._group_obs_term_history_buffer.get("proprio_history", {})
    v2_env = pid == POLICY_IDS["v2"]

    def apply_events():
        """events_test: the event of every env, right before step event_step (as isaac/collect_wm_data.py)."""
        torch.manual_seed(20_000 + args_cli.seed)  # the same random stream from here on in every arm (single-foot choice)
        for eid, name in enumerate(EVENTS):
            ids = (event_type == eid).nonzero().squeeze(1)
            if not len(ids) or name == "none":
                continue
            if name.startswith(("mu_", "foot_")):
                mu = float(name.split("_")[1])
                fric.func(env, ids, **dict(fric.params, lower_start=mu, lower_end=mu, upper=mu,
                                           single_foot_prob=1.0 if name.startswith("foot_") else 0.0))
            elif name.startswith("push_"):
                vel = robot.data.root_vel_w[ids].clone()
                ang = torch.rand(len(ids), device=dev, generator=push_gen) * 2 * math.pi
                speed = float(name.split("_")[1])
                vel[:, 0] += speed * torch.cos(ang)
                vel[:, 1] += speed * torch.sin(ang)
                robot.write_root_velocity_to_sim(vel, env_ids=ids)

    is_push_event = torch.tensor([n.startswith("push_") for n in EVENTS], device=dev)[event_type] & EVENT_TERRAIN
    is_mu_event = torch.tensor([n.startswith(("mu_", "foot_")) for n in EVENTS], device=dev)[event_type] & EVENT_TERRAIN

    obs, _ = env.reset(seed=args_cli.seed)
    hold = torch.zeros(N, dtype=torch.long, device=dev)
    latched = torch.zeros(N, dtype=torch.bool, device=dev)
    alive_first = torch.ones(N, dtype=torch.bool, device=dev)  # first episode not ended by a fall yet
    first_done = torch.zeros(N, dtype=torch.bool, device=dev)
    falls = torch.zeros(N, device=dev)
    dist = torch.zeros(N, device=dev)
    cautious_steps = torch.zeros(N, device=dev)
    last_ice = torch.full((N, 3), -10**6, dtype=torch.long, device=dev)  # last step with a foot on ice of code 1 / 2
    fall_kind = torch.zeros(N, 3, device=dev)  # falls by ice in the last second: none / visible / hidden
    last_xy = robot.data.root_pos_w[:, :2].clone()
    # per-env outcome of the episode containing the event (events_test; ice / geo: the first episode, from step 0)
    done_before = torch.zeros(N, dtype=torch.bool, device=dev)
    in_win = torch.zeros(N, dtype=torch.bool, device=dev)
    fell_post = torch.zeros(N, dtype=torch.bool, device=dev)
    fall_step = torch.full((N,), -1, dtype=torch.long, device=dev)
    post_steps = torch.zeros(N, dtype=torch.long, device=dev)
    dist_post = torch.zeros(N, device=dev)
    caut_post = torch.zeros(N, dtype=torch.long, device=dev)
    first_alarm = torch.full((N,), -1, dtype=torch.long, device=dev)
    n_alarm_post = torch.zeros(N, dtype=torch.long, device=dev)
    n_alarm = torch.zeros(N, dtype=torch.long, device=dev)
    alarm_log = []  # (env, step, kind) of the monitor's alarms
    triggers = 0
    g = torch.Generator(device=dev).manual_seed(args_cli.seed)
    t0 = time.time()

    def respond(cus: torch.Tensor, spk: torch.Tensor):
        """A W8 trigger (cusum-type, spike-type [N] bool) -> hold / latch / reset state."""
        nonlocal hold, latched, triggers
        trig = cus | spk
        triggers += int(trig.sum())
        if args_cli.response == "hold":
            hold = torch.where(trig, torch.maximum(hold, torch.full_like(hold, hold_w8)), hold)
        elif args_cli.response == "latch":
            latched |= cus
            hold = torch.where(spk & ~cus, torch.maximum(hold, torch.full_like(hold, hold_w8)), hold)
        else:  # reset: v2's adaptation history, refilled with o_{t+1} (env.step appends it to the cleared buffers)
            ids = (trig & v2_env).nonzero().squeeze(1)
            if len(ids):
                for buf in hist_buffers.values():
                    buf.reset(batch_ids=ids)

    with torch.inference_mode():
        for t in range(T):
            if EVENT_TERRAIN and t == event_step:
                apply_events()
            if t == event_step:
                in_win = ~done_before
            cmd = env.command_manager.get_command("base_velocity").clone()
            # --- triggers seen at step t
            w8_cus = torch.zeros(N, dtype=torch.bool, device=dev)
            w8_spk = torch.zeros_like(w8_cus)
            if ice is not None:
                ice.update()
                for code in (1, 2):
                    last_ice[:, code] = torch.where((ice.code == code).any(dim=1), t, last_ice[:, code])
            mon_out = None
            if mon is not None:
                mon_out = mon.score(obs["policy"], env.episode_length_buf)
                a = mon_out["alarm"]
                n_alarm += a
                n_alarm_post += a & in_win
                first_alarm = torch.where(a & in_win & (first_alarm < 0), torch.full_like(first_alarm, t), first_alarm)
                if a.any():
                    for kind, m in (("cusum", mon_out["cusum_alarm"]), ("spike", mon_out["spike_alarm"] & ~mon_out["cusum_alarm"])):
                        for e in m.nonzero().squeeze(1).tolist():
                            alarm_log.append((e, t, kind))
                if args_cli.mode in ("surprisal", "risk+surprisal"):
                    w8_cus, w8_spk = mon_out["cusum_alarm"], mon_out["spike_alarm"] & ~mon_out["cusum_alarm"]
            if args_cli.mode == "yoked":
                w8_cus, w8_spk = yoke_cus[:, t], yoke_spk[:, t] & ~yoke_cus[:, t]
            elif args_cli.mode == "oracle":
                if EVENT_TERRAIN:
                    if t == event_step:
                        w8_cus, w8_spk = is_mu_event & in_win, is_push_event & in_win
                else:
                    w8_cus = (ice.code > 0).any(dim=1)
            if t % UPDATE_EVERY == 0:
                if need_risk:
                    x, y = robot.data.root_pos_w[:, 0], robot.data.root_pos_w[:, 1]
                    q = robot.data.root_quat_w
                    yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
                    if args_cli.risk_kind != "deployed":
                        ra = risk_ahead(model, hm, lay, x, y, yaw, cmd, pid, ice_map=ice_map, ice_mode=args_cli.ice_view,
                                        ice_excess=args_cli.risk_kind == "ice_excess")
                    else:
                        ra = torch.where(excess_env, risk_ahead(model, hm, lay, x, y, yaw, cmd, pid, ice_map=ice_map,
                                                                ice_mode=args_cli.ice_view, ice_excess=True),
                                         risk_ahead(model, hm, lay, x, y, yaw, cmd, pid, ice_map=ice_map,
                                                    ice_mode=args_cli.ice_view, ice_excess=False))
                    if args_cli.mode == "risk":
                        hold = torch.where(ra > thr, torch.full_like(hold, HOLD), hold)
                    else:
                        hold = torch.where(ra > thr, torch.maximum(hold, torch.full_like(hold, HOLD)), hold)
                elif args_cli.mode == "random":
                    trig = torch.rand(N, device=dev, generator=g) < p_rand
                    hold = torch.where(trig, torch.full_like(hold, HOLD), hold)
            if w8 and args_cli.latency == 0:
                respond(w8_cus, w8_spk)
            cautious = (hold > 0) | latched | (args_cli.mode == "always")
            if cautious.any():
                v = cmd[:, :2]
                scale = torch.clamp(cg["max_lin_vel"] / v.norm(dim=1).clamp(min=1e-6), max=1.0)
                c = torch.cat([v * scale[:, None], cmd[:, 2:3].clamp(-cg["max_ang_vel"], cg["max_ang_vel"])], dim=1)
                obs["policy"][:, 9:12] = torch.where(cautious[:, None], c, cmd)
            actions = torch.zeros(N, 12, device=dev)
            for p, net in nets.items():
                actions[masks[p]] = net(policy_input(kinds[p], obs)[masks[p]])
            if mon is not None:
                mon.predict(obs["policy"], actions)
            if w8 and args_cli.latency == 1:
                respond(w8_cus, w8_spk)  # takes effect from step t+1 (a reset: in o_{t+1}'s history)
            obs, _, terminated, truncated, _ = env.step(actions)
            done = terminated | truncated
            xy = robot.data.root_pos_w[:, :2]
            step_d = (xy - last_xy).norm(dim=1)
            step_d = torch.where(done | (step_d > 1.0), torch.zeros_like(step_d), step_d)  # skip resets
            dist += step_d
            last_xy = xy.clone()
            falls += terminated.float()
            recent = (t - last_ice[:, 1:]) <= ICE_WINDOW  # foot on visible / hidden ice within the last second
            kind = torch.where(recent.any(dim=1), 1 + torch.argmax(last_ice[:, 1:], dim=1), torch.zeros_like(pid))
            fall_kind[terminated, kind[terminated]] += 1
            last_ice[done] = -10**6
            cautious_steps += cautious.float()
            # per-env window of the event's episode
            post_steps += in_win
            dist_post += step_d * in_win
            caut_post += cautious & in_win
            ended = in_win & done
            fell_post |= ended & terminated
            fall_step = torch.where(ended & terminated, torch.full_like(fall_step, t), fall_step)
            in_win &= ~done
            if t < event_step:
                done_before |= done
            alive_first &= ~(terminated & ~first_done)
            first_done |= done
            hold = torch.clamp(hold - 1, min=0)
            hold[done] = 0
            latched &= ~done
    rows = []
    for p in ("v1", "v2"):
        m = masks[p]
        rows.append({
            "mode": args_cli.mode, "trigger": args_cli.trigger if need_risk else None,
            "cautious_frac_target": args_cli.cautious_frac, "policy": p, "envs": int(m.sum()), "seed": args_cli.seed,
            "steps": T, "success_first_episode": float(alive_first[m].float().mean()),
            "falls_per_100m": float(falls[m].sum() / dist[m].sum().clamp(min=1e-6) * 100),
            "mean_speed": float(dist[m].sum() / (int(m.sum()) * T * env.step_dt)),
            "cautious_frac": float(cautious_steps[m].sum() / (int(m.sum()) * T)),
            "falls": int(falls[m].sum()), "distance_m": float(dist[m].sum()),
            "terrain": args_cli.terrain, "ice_view": args_cli.ice_view if ice is not None else None,
            "falls_by_ice": dict(zip(("none", "visible", "hidden"), fall_kind[m].sum(0).int().tolist())),
            "risk_run": args_cli.risk_run if need_risk else None,
            "risk_kind": args_cli.risk_kind if need_risk else None,
        })
        if w8 or mon is not None or EVENT_TERRAIN or args_cli.run_id:  # W8 keys (W6 rows stay as they were)
            alive = m & ~done_before
            rows[-1].update({
                "response": args_cli.response if w8 else None, "hold_s": args_cli.hold_s if w8 else None,
                "latency": args_cli.latency if w8 else None, "fixed_command": args_cli.fixed_command,
                "wm_run": args_cli.wm_run, "yoke_from": args_cli.yoke_from, "run_id": args_cli.run_id,
                "event_step": event_step, "alive_at_event": int(alive.sum()),
                "survival_after_event": float((~fell_post[alive]).float().mean()) if alive.any() else None,
                "alarms_per_10min": float(n_alarm[m].sum() / (int(m.sum()) * T * env.step_dt) * 600) if mon is not None else None,
            })
            if EVENT_TERRAIN:
                rows[-1]["survival_after_event_by_event"] = {
                    name: float((~fell_post[alive & (event_type == eid)]).float().mean()) for eid, name in enumerate(EVENTS)}
        print(f"[slowdown] {args_cli.mode:6s} {p}: success {rows[-1]['success_first_episode']:.3f} falls/100m "
              f"{rows[-1]['falls_per_100m']:.3f} speed {rows[-1]['mean_speed']:.3f} cautious {rows[-1]['cautious_frac']:.3f}", flush=True)
        if "survival_after_event_by_event" in rows[-1]:
            print("[slowdown]   survival after the event: " + "  ".join(
                f"{k} {v:.3f}" for k, v in rows[-1]["survival_after_event_by_event"].items()), flush=True)
    with open(args_cli.out, "a") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    if args_cli.run_id:
        rd = Path(args_cli.out).parent / "runs" / args_cli.run_id
        rd.mkdir(parents=True, exist_ok=True)
        c = {k: v.cpu().numpy() for k, v in dict(
            done_before=done_before, fell_post=fell_post, fall_step=fall_step, post_steps=post_steps, dist_post=dist_post,
            caut_post=caut_post, first_alarm=first_alarm, n_alarm_post=n_alarm_post, falls=falls, dist=dist,
            cautious_steps=cautious_steps, n_alarm=n_alarm, fall_kind=fall_kind, event_type=event_type).items()}
        with gzip.open(rd / "per_env.csv.gz", "wt", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(CSV_COLUMNS)
            for e in range(N):
                wr.writerow([args_cli.run_id, "isaac", args_cli.terrain, args_cli.seed, args_cli.mode,
                             args_cli.response if w8 else "", args_cli.hold_s if w8 else "", args_cli.latency if w8 else "",
                             owner[e], e, EVENTS[int(c["event_type"][e])] if EVENT_TERRAIN else "",
                             int(not c["done_before"][e]), int(c["fell_post"][e]), int(c["fall_step"][e]), int(c["post_steps"][e]),
                             round(float(c["dist_post"][e]), 4), int(c["caut_post"][e]), int(c["first_alarm"][e]),
                             int(c["n_alarm_post"][e]), int(c["falls"][e]), round(float(c["dist"][e]), 4),
                             int(c["cautious_steps"][e]), int(c["n_alarm"][e]), *[int(v) for v in c["fall_kind"][e]]])
        with gzip.open(rd / "alarms.csv.gz", "wt", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["run_id", "env", "step", "kind"])
            for e, t, kind in alarm_log:
                wr.writerow([args_cli.run_id, e, t, kind])
        (rd / "args.json").write_text(json.dumps(vars(args_cli), indent=1, default=str))
    print(f"[slowdown] {time.time() - t0:.0f} s, {triggers} W8 triggers", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
