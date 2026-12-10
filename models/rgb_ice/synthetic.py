"""A tiny numpy renderer for tests and pipeline smoke runs only: flat ground, procedural textures, ice patches.

It writes the same split format as the Unity generator (data.py), so the whole Linux pipeline (train, evaluate,
export, parity) can run before Unity data exists. Its numbers mean nothing about the real model.
Ice layout follows isaac/ice.py IceSpec (rotated rectangles, side 0.4-2.5 m, Poisson 6 per 8 m tile, visible wins
over hidden); "distractor" patches are blue-tinted ground that is not ice.

  ~/miniforge3/envs/env_isaaclab/bin/python -m models.rgb_ice.synthetic --out /tmp/rgb_smoke --posed 400 --walk 6
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from isaac.interface import load_interface
from models.terrain_risk.patches import load_risk_layout

from .camera import Camera, load_camera, rpy_to_matrix
from .data import FORMAT, write_png
from .project import window_points

FAMILIES = {"train": ("checker", "noise"), "test_appearance": ("stripes",)}


@dataclass
class Level:
    patches: np.ndarray   # [P, 6]: cx, cy, half_x, half_y, angle, code (1 visible, 2 hidden, 3 distractor)
    half_size: float

    def code_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Codes 0 none / 1 visible / 2 hidden / 3 distractor; visible > hidden > distractor where they overlap."""
        out = np.zeros(np.shape(x), np.uint8)
        for prio in (3, 2, 1):
            for cx, cy, hx, hy, a, code in self.patches[self.patches[:, 5] == prio]:
                c, s = np.cos(a), np.sin(a)
                dx, dy = x - cx, y - cy
                inside = (np.abs(c * dx + s * dy) <= hx) & (np.abs(-s * dx + c * dy) <= hy)
                out[inside] = int(code)
        return out


def make_level(rng: np.random.Generator, half_size: float = 15.0, hidden_frac: float = 0.0, distractor_frac: float = 0.25,
               tile: float = 8.0, mean_patches: float = 6.0, p_free: float = 0.2, side=(0.4, 2.5)) -> Level:
    rows = []
    n_tiles = int(np.ceil(2 * half_size / tile))
    for ti in range(n_tiles):
        for tj in range(n_tiles):
            if rng.random() < p_free:
                continue
            for _ in range(rng.poisson(mean_patches)):
                cx = -half_size + tile * (ti + rng.random())
                cy = -half_size + tile * (tj + rng.random())
                hx, hy = rng.uniform(*side, 2) / 2
                r = rng.random()
                code = 3 if r < distractor_frac else (2 if rng.random() < hidden_frac else 1)
                rows.append((cx, cy, hx, hy, rng.uniform(0, np.pi), code))
    return Level(np.asarray(rows, np.float64).reshape(-1, 6), half_size)


def appearance(rng: np.random.Generator, family: str) -> dict:
    base = rng.uniform(0.3, 0.7, 3) * rng.uniform(0.8, 1.2)
    return {"family": family, "base": base, "alt": np.clip(base * rng.uniform(0.6, 0.9) + rng.uniform(-0.05, 0.05, 3), 0, 1),
            "scale": rng.uniform(0.4, 1.5), "phase": rng.uniform(0, 2 * np.pi, 4),
            "ice": np.array([rng.uniform(0.55, 0.8), rng.uniform(0.75, 0.95), rng.uniform(0.9, 1.0)]), "ice_alpha": rng.uniform(0.3, 0.7),
            "distractor": np.array([rng.uniform(0.3, 0.6), rng.uniform(0.5, 0.8), rng.uniform(0.8, 1.0)]),
            "light": rng.uniform(0.6, 1.3), "tint": rng.uniform(0.9, 1.1, 3), "sky": rng.uniform(0.5, 0.9, 3)}


def ground_colour(app: dict, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    f, s, ph = app["family"], app["scale"], app["phase"]
    if f == "checker":
        m = ((np.floor(x / s) + np.floor(y / s)) % 2)[..., None]
    elif f == "noise":
        m = (0.5 + 0.25 * (np.sin(x / s + ph[0]) * np.sin(y / s + ph[1]) + np.sin(2.3 * x / s + ph[2] + 1.7 * y / s)))[..., None]
    else:  # stripes
        m = (0.5 + 0.5 * np.sign(np.sin((x * np.cos(ph[3]) + y * np.sin(ph[3])) * 2 * np.pi / s)))[..., None]
    return app["base"] * (1 - m) + app["alt"] * m


def render(cam: Camera, cam_pos: np.ndarray, cam_R: np.ndarray, level: Level, app: dict, rng: np.random.Generator
           ) -> tuple[np.ndarray, np.ndarray]:
    """(rgb uint8 [H, W, 3], label uint8 [H, W]) of the flat level z = 0."""
    d = cam.pixel_rays(cam_R)
    down = d[..., 2] < -1e-6
    t = np.where(down, -cam_pos[2] / np.where(down, d[..., 2], -1.0), np.inf)
    hit = down & (t < 40.0)
    x, y = cam_pos[0] + t * d[..., 0], cam_pos[1] + t * d[..., 1]
    x, y = np.where(hit, x, 0.0), np.where(hit, y, 0.0)
    code = np.where(hit, level.code_at(x, y), 0)
    col = ground_colour(app, x, y)
    vis = (code == 1)[..., None]
    sparkle = 0.15 * (np.sin(37 * x) * np.sin(41 * y) > 0.6)[..., None]
    col = np.where(vis, col * (1 - app["ice_alpha"]) + app["ice"] * app["ice_alpha"] + sparkle, col)
    col = np.where((code == 3)[..., None], col * 0.4 + app["distractor"] * 0.6, col)
    col = col * app["light"] * app["tint"]
    sky = app["sky"] * (0.8 + 0.2 * np.clip(d[..., 2:3], 0, 1))
    col = np.where(hit[..., None], col, sky)
    col = col + rng.normal(0, 2 / 255, col.shape)
    label = np.where(~hit, 2, np.where(code == 1, 1, 0)).astype(np.uint8)
    return (np.clip(col, 0, 1) * 255).round().astype(np.uint8), label


def sample_quantile(rng: np.random.Generator, qs, vals) -> float:
    """Inverse CDF, linear between the given quantiles, clamped to the outer ones."""
    return float(np.interp(rng.uniform(qs[0], qs[-1]), qs, vals))


def sample_base_pose(rng: np.random.Generator, policy: str, posed: dict) -> tuple[float, float, float]:
    """(height, roll, pitch) as the Unity generator draws them (yaml rgb_ice.posed_frames)."""
    q, p = posed["quantiles"], posed[policy]
    return (sample_quantile(rng, q, p["base_height_m"]), np.radians(sample_quantile(rng, q, p["roll_deg"])),
            np.radians(sample_quantile(rng, q, p["pitch_deg"])))


def quat_wxyz(R: np.ndarray) -> list[float]:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.copysign(np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = np.copysign(np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [float(w), float(x), float(y), float(z)]


def write_split(out: Path, n_posed: int, n_walk: int, seed: int, split: str = "train", hidden_frac: float = 0.0,
                walk_s: float = 8.0) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    itf = load_interface()
    cam, lay, posed = load_camera(itf), load_risk_layout(itf), itf["rgb_ice"]["posed_frames"]
    rate = float(itf["rgb_ice"]["rate_hz"])
    rng = np.random.default_rng(seed)
    families = FAMILIES["test_appearance" if split == "test_appearance" else "train"]
    frames, n = [], 0

    def emit(rec: dict, rgb: np.ndarray, lab: np.ndarray):
        nonlocal n
        rec.update({"i": n, "rgb": f"rgb/{n:06d}.png", "label": f"label/{n:06d}.png"})
        write_png(out / rec["rgb"], rgb)
        write_png(out / rec["label"], lab)
        frames.append(rec)
        n += 1

    level = make_level(rng, hidden_frac=hidden_frac)
    for k in range(n_posed):
        if k % 50 == 0:
            level = make_level(rng, hidden_frac=hidden_frac)
        app = appearance(rng, families[k % len(families)])
        pol = ("v1", "v2")[k % 2]
        h, roll, pitch = sample_base_pose(rng, pol, posed)
        yaw = rng.uniform(-np.pi, np.pi)
        base_pos = np.array([rng.uniform(-10, 10), rng.uniform(-10, 10), h])
        cp, cR = cam.pose_from_base(base_pos, rpy_to_matrix(roll, pitch, yaw))
        rgb, lab = render(cam, cp, cR, level, app, rng)
        emit({"kind": "posed", "camera": {"pos": cp.tolist(), "quat_wxyz": quat_wxyz(cR)}, "appearance": app["family"]}, rgb, lab)
    for e in range(n_walk):
        level = make_level(rng, hidden_frac=hidden_frac)
        app = appearance(rng, families[e % len(families)])
        pol = ("v1", "v2")[e % 2]
        vx, yaw = rng.uniform(0.3, 1.0), rng.uniform(-np.pi, np.pi)
        start = np.array([rng.uniform(-6, 6), rng.uniform(-6, 6)])
        for s in range(int(walk_s * rate)):
            t = s / rate
            xy = start + vx * t * np.array([np.cos(yaw), np.sin(yaw)])
            h = 0.365 + 0.01 * np.sin(2 * np.pi * 2 * t)
            bR = rpy_to_matrix(np.radians(2) * np.sin(2 * np.pi * 2 * t), np.radians(2) * np.cos(2 * np.pi * 2 * t), yaw)
            bp = np.array([xy[0], xy[1], h])
            cp, cR = cam.pose_from_base(bp, bR)
            rgb, lab = render(cam, cp, cR, level, app, rng)
            pts = window_points(xy[0], xy[1], yaw, np.zeros((lay.ny, lay.nx)), lay)
            codes = level.code_at(pts[..., 0], pts[..., 1])
            codes = np.where(codes == 3, 0, codes)
            emit({"kind": "walk", "camera": {"pos": cp.tolist(), "quat_wxyz": quat_wxyz(cR)}, "appearance": app["family"],
                  "episode": e, "t_s": t, "policy": pol, "cmd": [vx, 0.0, 0.0],
                  "base": {"pos": bp.tolist(), "quat_wxyz": quat_wxyz(bR)},
                  "window": {"height": np.zeros((lay.ny, lay.nx)).tolist(), "ice": codes.astype(int).tolist(),
                             "occluded": np.zeros((lay.ny, lay.nx), int).tolist()}}, rgb, lab)
    (out / "manifest.json").write_text(json.dumps({"format": FORMAT, "split": split, "seed": seed, "source": "synthetic",
                                                   "width": cam.width, "height": cam.height, "hidden_frac": hidden_frac}))
    with open(out / "frames.jsonl", "w") as f:
        for fr in frames:
            f.write(json.dumps(fr) + "\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--posed", type=int, default=400)
    p.add_argument("--walk", type=int, default=6, help="walking episodes (8 s at rate_hz)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split", default="train", choices=["train", "val", "test_appearance"])
    p.add_argument("--hidden_frac", type=float, default=0.0)
    a = p.parse_args()
    print(write_split(Path(a.out), a.posed, a.walk, a.seed, a.split, a.hidden_frac))


if __name__ == "__main__":
    main()
