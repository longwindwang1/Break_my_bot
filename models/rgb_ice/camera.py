"""Front camera geometry (yaml rgb_ice.camera): the single Python reference for pixels <-> world points.

Frames (Isaac axes, z up): the camera frame is the base frame rotated by mount_rpy, with x along the optical axis,
y left and z up. Image: row 0 at the top, column 0 at the left, pixel (c, r) centred at (u, v) = (c + .5, r + .5).
A camera-frame point (X, Y, Z) lands at u = W/2 - f Y / X, v = H/2 - f Z / X with f = (W/2) / tan(hfov/2).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from isaac.interface import load_interface


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) quaternions [..., 4] -> rotation matrices [..., 3, 3] (body -> world)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF / ZYX convention: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


@dataclass
class Camera:
    width: int
    height: int
    hfov_deg: float
    near: float
    mount_xyz: np.ndarray      # [3] base frame
    mount_R: np.ndarray        # [3, 3] camera -> base

    @property
    def f(self) -> float:
        return (self.width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    @property
    def vfov_deg(self) -> float:
        """Vertical field of view (Unity Camera.fieldOfView)."""
        return math.degrees(2 * math.atan((self.height / 2) / self.f))

    def pose_from_base(self, base_pos: np.ndarray, base_R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Camera position [..., 3] and rotation [..., 3, 3] (camera -> world) from the base pose."""
        base_pos, base_R = np.asarray(base_pos, np.float64), np.asarray(base_R, np.float64)
        return base_pos + base_R @ self.mount_xyz, base_R @ self.mount_R

    def project(self, pts: np.ndarray, cam_pos: np.ndarray, cam_R: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """World points [..., 3] -> (u, v, X, range): image coordinates, depth along the optical axis, distance."""
        d = np.asarray(pts, np.float64) - cam_pos
        p = d @ cam_R  # world -> camera: R^T d (row vectors)
        X, Y, Z = p[..., 0], p[..., 1], p[..., 2]
        Xs = np.where(X > 1e-9, X, np.nan)
        u = self.width / 2 - self.f * Y / Xs
        v = self.height / 2 - self.f * Z / Xs
        return u, v, X, np.linalg.norm(d, axis=-1)

    def in_view(self, u: np.ndarray, v: np.ndarray, X: np.ndarray) -> np.ndarray:
        return (X > self.near) & np.isfinite(u) & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)

    def pixel_rays(self, cam_R: np.ndarray) -> np.ndarray:
        """Unit ray directions (world frame) through every pixel centre: [H, W, 3]."""
        c = np.arange(self.width) + 0.5
        r = np.arange(self.height) + 0.5
        uu, vv = np.meshgrid(c, r)
        d = np.stack([np.ones_like(uu), -(uu - self.width / 2) / self.f, -(vv - self.height / 2) / self.f], -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
        return d @ np.asarray(cam_R).T


def load_camera(itf: dict | None = None) -> Camera:
    c = (itf or load_interface())["rgb_ice"]["camera"]
    return Camera(width=int(c["width"]), height=int(c["height"]), hfov_deg=float(c["hfov_deg"]), near=float(c["near_m"]),
                  mount_xyz=np.asarray(c["mount_xyz"], np.float64), mount_R=rpy_to_matrix(*c["mount_rpy"]))
