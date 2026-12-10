"""RGB-ice datasets: the on-disk format the Unity generator writes (docs/unity_handoff.md section 14.5), and its reader.

A split directory holds
  manifest.json   {"format": "bmb_rgb_ice/1", "split", "seed", "git", "robot_interface_sha256", "width", "height", ...}
  frames.jsonl    one JSON object per frame, in capture order:
    "i"            frame index
    "kind"         "posed" (camera placed without physics) or "walk" (a walking robot, rate_hz)
    "rgb"          relative path of an 8-bit RGB PNG, row 0 at the top (yaml rgb_ice.camera)
    "label"        relative path of an 8-bit PNG with codes 0 ground / 1 visible ice / 2 other (hidden ice = 0);
                   if it has colour channels, the first one holds the code
    "camera"       {"pos": [x, y, z], "quat_wxyz": [w, x, y, z]}: camera frame in the Isaac world frame
    "appearance"   appearance family id (string, for the per-family analysis)
  and for "walk" frames also
    "episode"      episode id (memory resets between episodes); "t_s" time since the episode started
    "policy"       "v1" | "v2";  "cmd" [vx, vy, wz] (base frame, the player's command)
    "base"         {"pos": [x, y, z], "quat_wxyz": [...]} (Isaac world frame)
    "window"       {"height": 37 x 47 world z of the terrain_risk window rays, "ice": 37 x 47 codes 0 / 1 visible /
                   2 hidden at the same points, "occluded": 37 x 47 0/1 (yaml rgb_ice ray test)}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

FORMAT = "bmb_rgb_ice/1"


def read_png(path: Path, label: bool = False) -> np.ndarray:
    a = np.asarray(Image.open(path))
    if label:
        return (a[..., 0] if a.ndim == 3 else a).astype(np.uint8)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, -1)
    return a[..., :3].astype(np.uint8)


def write_png(path: Path, a: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(a, np.uint8)).save(path)


class RgbSplit:
    """One split directory: frame records, cached image arrays, walking episodes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"{self.path}: format {self.manifest.get('format')!r}, expected {FORMAT!r}")
        with open(self.path / "frames.jsonl") as f:
            self.frames = [json.loads(line) for line in f if line.strip()]
        self.W, self.H = int(self.manifest["width"]), int(self.manifest["height"])

    def __len__(self) -> int:
        return len(self.frames)

    def images(self) -> tuple[np.ndarray, np.ndarray]:
        """(rgb uint8 [N, H, W, 3], label uint8 [N, H, W]) as memmaps, decoded once into cache_*.npy."""
        cr, cl = self.path / "cache_rgb.npy", self.path / "cache_label.npy"
        src = (self.path / "frames.jsonl").stat().st_mtime
        if not (cr.exists() and cl.exists() and cr.stat().st_mtime >= src and cl.stat().st_mtime >= src):
            N = len(self.frames)
            rgb = np.lib.format.open_memmap(cr.with_suffix(".tmp.npy"), "w+", np.uint8, (N, self.H, self.W, 3))
            lab = np.lib.format.open_memmap(cl.with_suffix(".tmp.npy"), "w+", np.uint8, (N, self.H, self.W))
            for n, fr in enumerate(self.frames):
                rgb[n] = read_png(self.path / fr["rgb"])
                lab[n] = read_png(self.path / fr["label"], label=True)
            rgb.flush(), lab.flush()
            del rgb, lab
            cr.with_suffix(".tmp.npy").replace(cr)
            cl.with_suffix(".tmp.npy").replace(cl)
        return np.load(cr, mmap_mode="r"), np.load(cl, mmap_mode="r")

    def walk_episodes(self) -> list[list[int]]:
        """Frame indices of every walking episode, in time order."""
        eps: dict[int, list[int]] = {}
        for n, fr in enumerate(self.frames):
            if fr.get("kind") == "walk":
                eps.setdefault(int(fr["episode"]), []).append(n)
        return [sorted(v, key=lambda n: self.frames[n]["t_s"]) for _, v in sorted(eps.items())]


def pose(rec: dict) -> tuple[np.ndarray, np.ndarray]:
    from .camera import quat_to_matrix

    return np.asarray(rec["pos"], np.float64), quat_to_matrix(np.asarray(rec["quat_wxyz"], np.float64))
