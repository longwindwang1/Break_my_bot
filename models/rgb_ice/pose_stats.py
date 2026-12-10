"""Base pose while walking (W6 geometry data, Isaac Lab): the distribution the Unity data generator samples camera
poses from (yaml rgb_ice.posed_frames).

Base height above the terrain directly below the base origin, roll and pitch, per policy, on frames that are
- at least 1 s into the episode and at least 1 s before a fall,
- under a forward command of at least 0.3 m/s (the terrain-risk window's validity range, yaml terrain_risk).

  ~/miniforge3/envs/env_isaaclab/bin/python -m models.rgb_ice.pose_stats --data logs/wm_data/w6_geo_train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def roll_pitch(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Roll and pitch of (w, x, y, z) quaternions (ZYX Euler angles, radians)."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return roll, pitch


def pose_stats(split: Path, stride: int = 10) -> dict:
    meta = json.loads((split / "meta.json").read_text())
    hm = meta["height_map"]
    ld = lambda n: np.load(split / f"{n}.npy", mmap_mode="r")  # noqa: E731
    T = meta["steps_written"]
    t_idx = np.arange(50, T - 50, stride)
    pos, quat = np.asarray(ld("root_pos")[t_idx]), np.asarray(ld("root_quat")[t_idx])
    cmd = np.asarray(ld("proprio")[t_idx, :, 9:12])
    es = np.asarray(ld("episode_step")[t_idx])
    term = np.asarray(ld("terminated"))
    # frames within 50 steps before a termination
    soon = np.zeros_like(term)
    for k in range(1, 51):
        soon[:-k] |= term[k:]
    soon = soon[t_idx] | term[t_idx]
    keep = (es >= 50) & ~soon & (cmd[..., 0] >= 0.3)
    terrain = np.load(split / "terrain_height.npy", mmap_mode="r")
    i = np.clip(((pos[..., 0] - hm["x_min"]) / hm["res"]).astype(np.int64), 0, hm["nx"] - 1)
    j = np.clip(((pos[..., 1] - hm["y_min"]) / hm["res"]).astype(np.int64), 0, hm["ny"] - 1)
    ground = np.asarray(terrain[i[keep], j[keep]], dtype=np.float32)
    height = pos[..., 2][keep] - ground
    roll, pitch = roll_pitch(quat)
    roll, pitch = roll[keep], pitch[keep]
    pid = np.load(split / "env_info.npz")["policy_id"]
    pol = np.broadcast_to(pid[None, :], keep.shape)[keep]
    out = {"split": str(split), "stride": stride, "quantiles": list(QUANTILES), "per_policy": {}}
    for name, k in meta["policy_ids"].items():
        sel = pol == k
        q = lambda a: [round(float(v), 4) for v in np.quantile(a[sel], QUANTILES)]  # noqa: E731
        out["per_policy"][name] = {"frames": int(sel.sum()), "base_height_m": q(height),
                                   "roll_deg": q(np.degrees(roll)), "pitch_deg": q(np.degrees(pitch)),
                                   "height_std_m": round(float(height[sel].std()), 4),
                                   "roll_std_deg": round(float(np.degrees(roll[sel]).std()), 3),
                                   "pitch_std_deg": round(float(np.degrees(pitch[sel]).std()), 3)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="logs/wm_data/w6_geo_train")
    p.add_argument("--stride", type=int, default=10)
    p.add_argument("--out", default=None, help="optional JSON output")
    args = p.parse_args()
    res = pose_stats(Path(args.data), args.stride)
    txt = json.dumps(res, indent=1)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt)


if __name__ == "__main__":
    main()
