"""Camera probabilities -> terrain_risk's ice channel (yaml rgb_ice.projection / rgb_ice.memory): the single Python
reference for what the Unity runtime does every rgb_ice.rate_hz frame.

1. window_points: the 47 x 37 terrain_risk window points (models/terrain_risk/patches.py grid_xy) at their ray-cast
   heights, in the world frame.
2. observe: each point is projected into the image (camera.py). It is observed if it is in front of the camera, inside
   the image and not occluded; its P(visible ice) is read from the model's probability map by bilinear interpolation
   (half-pixel convention, map scaled to the image).
3. IceMemory: a world-fixed grid that keeps every cell's closest observation (or a fresher one once max_age_s has
   passed). Points are processed in window order (row j, then x index i fastest), so ties are deterministic.
4. ice_channel: 1.0 where the remembered P exceeds the threshold, else 0.0 (never observed = 0, as hidden ice).
"""

from __future__ import annotations

import numpy as np
import torch

from isaac.interface import load_interface
from models.terrain_risk.patches import RiskLayout, grid_xy, load_risk_layout

from .camera import Camera


def window_points(x: float, y: float, yaw: float, heights: np.ndarray, lay: RiskLayout | None = None) -> np.ndarray:
    """World points [ny, nx, 3] of the window centred on the base at (x, y) with yaw; heights [ny, nx] world z."""
    lay = lay or load_risk_layout()
    t = lambda a: torch.tensor([a], dtype=torch.float64)  # noqa: E731
    gx, gy = grid_xy(t(x), t(y), t(yaw), lay.nx, lay.ny, lay.x0, lay.y0, lay.res)
    return np.stack([gx[0].double().numpy(), gy[0].double().numpy(), np.asarray(heights, np.float64)], -1)


def window_forward_m(lay: RiskLayout | None = None) -> np.ndarray:
    """Forward distance (base yaw frame) of every window point [ny, nx]."""
    lay = lay or load_risk_layout()
    return np.broadcast_to(lay.x0 + lay.res * np.arange(lay.nx), (lay.ny, lay.nx))


def sample_map(m: np.ndarray, u: np.ndarray, v: np.ndarray, width: int, height: int) -> np.ndarray:
    """Bilinear read of a map [h, w] that covers a width x height image, at image points (u, v); a map cell (a, b)
    is centred at image point ((b + .5) width / w, (a + .5) height / h). Clamped at the borders."""
    h, w = m.shape
    x = np.clip(np.asarray(u) * (w / width) - 0.5, 0, w - 1)
    y = np.clip(np.asarray(v) * (h / height) - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = x - x0, y - y0
    return (m[y0, x0] * (1 - fx) * (1 - fy) + m[y0, x1] * fx * (1 - fy) + m[y1, x0] * (1 - fx) * fy + m[y1, x1] * fx * fy)


def observe(cam: Camera, cam_pos: np.ndarray, cam_R: np.ndarray, pts: np.ndarray, prob_ice: np.ndarray,
            occluded: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(P(visible ice) [...] (nan where not observed), range [...], observed [...]) for world points pts [..., 3].
    occluded: the Unity ray test (yaml rgb_ice: a ray from the camera hits something closer than range - tol)."""
    u, v, X, rng = cam.project(pts, cam_pos, cam_R)
    seen = cam.in_view(u, v, X)
    if occluded is not None:
        seen &= ~np.asarray(occluded, bool)
    p = np.full(seen.shape, np.nan)
    p[seen] = sample_map(np.asarray(prob_ice, np.float64), u[seen], v[seen], cam.width, cam.height)
    return p, rng, seen


class IceMemory:
    """World-fixed memory of P(visible ice) per res x res cell (yaml rgb_ice.memory)."""

    def __init__(self, res: float | None = None, max_age_s: float | None = None):
        m = load_interface()["rgb_ice"]["memory"] if res is None or max_age_s is None else {}
        self.res = float(res if res is not None else m["res"])
        self.max_age = float(max_age_s if max_age_s is not None else m["max_age_s"])
        self.cells: dict[tuple[int, int], tuple[float, float, float]] = {}  # key -> (p, range, time)

    def reset(self):
        self.cells.clear()

    def keys(self, xy: np.ndarray) -> np.ndarray:
        return np.round(np.asarray(xy)[..., :2] / self.res).astype(np.int64)

    def update(self, pts: np.ndarray, p: np.ndarray, rng: np.ndarray, seen: np.ndarray, t: float):
        k = self.keys(pts).reshape(-1, 2)
        p, rng, seen = p.reshape(-1), rng.reshape(-1), seen.reshape(-1)
        for n in np.nonzero(seen)[0]:
            key = (int(k[n, 0]), int(k[n, 1]))
            old = self.cells.get(key)
            if old is None or rng[n] <= old[1] or t - old[2] > self.max_age:
                self.cells[key] = (float(p[n]), float(rng[n]), float(t))

    def read(self, pts: np.ndarray) -> np.ndarray:
        """Remembered P [...] at points (nan where never observed)."""
        k = self.keys(pts)
        flat = k.reshape(-1, 2)
        out = np.array([self.cells.get((int(a), int(b)), (np.nan,))[0] for a, b in flat])
        return out.reshape(k.shape[:-1])

    def ice_channel(self, pts: np.ndarray, threshold: float) -> np.ndarray:
        p = self.read(pts)
        return np.where(np.isfinite(p) & (p > threshold), 1.0, 0.0).astype(np.float32)
