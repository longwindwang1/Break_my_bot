"""Check a Unity RGB-ice split against the Linux conventions before training (docs/unity_handoff.md section 14.5).

  1. manifest: format, image size, the yaml hash it was made with (vs the current configs/robot_interface.yaml);
  2. files: every frame's rgb / label exists; label codes are 0 / 1 / 2 only (sample of frames);
  3. walking frames: the camera pose is base pose x yaml mount (position and rotation error);
  4. walking frames: window points projected with camera.project land on label pixels of their ice code
     (visible ice -> 1, ground and hidden ice -> 0), on points in view and not occluded;
  5. posed frames: camera roll / pitch / height spread, against yaml rgb_ice.posed_frames.

    python -m models.rgb_ice.check_data logs/rgb_data/check logs/rgb_data/train ... [--frames 400]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math

import numpy as np

from isaac.interface import REPO_ROOT, load_interface
from models.terrain_risk.patches import load_risk_layout
from models.world_model.dataset import quat_yaw

from .camera import load_camera
from .data import RgbSplit, pose, read_png
from .project import window_points


def rpy(R: np.ndarray) -> tuple[float, float]:
    """Roll and pitch (rad) of a rotation matrix (ZYX convention)."""
    return math.atan2(R[2, 1], R[2, 2]), -math.asin(max(-1.0, min(1.0, R[2, 0])))


def check_split(path: str, n_frames: int = 400, seed: int = 0) -> dict:
    sp = RgbSplit(path)
    cam, lay = load_camera(), load_risk_layout()
    m = sp.manifest
    yaml_sha = hashlib.sha256((REPO_ROOT / "configs" / "robot_interface.yaml").read_bytes()).hexdigest()
    out = {"split": m.get("split"), "frames": len(sp), "manifest_frames": m.get("frames"),
           "size_ok": (sp.W, sp.H) == (cam.width, cam.height), "yaml_sha_matches": m.get("robot_interface_sha256") == yaml_sha,
           "kinds": {}, "families": {}}
    for fr in sp.frames:
        out["kinds"][fr["kind"]] = out["kinds"].get(fr["kind"], 0) + 1
        out["families"][fr.get("appearance", "?")] = out["families"].get(fr.get("appearance", "?"), 0) + 1
    out["missing_files"] = sum(not (sp.path / fr[k]).exists() for fr in sp.frames for k in ("rgb", "label"))

    rng = np.random.default_rng(seed)
    pick = rng.choice(len(sp), size=min(n_frames, len(sp)), replace=False)
    codes = np.zeros(256, np.int64)
    for n in pick:
        lab = read_png(sp.path / sp.frames[n]["label"], label=True)
        codes += np.bincount(lab.ravel(), minlength=256)
        rgb = read_png(sp.path / sp.frames[n]["rgb"])
        if rgb.shape != (cam.height, cam.width, 3) or lab.shape != (cam.height, cam.width):
            out.setdefault("bad_shapes", []).append(int(n))
    tot = codes.sum()
    out["label_fraction"] = {str(c): float(codes[c] / tot) for c in np.nonzero(codes)[0]}

    walk = [n for n in pick if sp.frames[n]["kind"] == "walk"]
    pos_err, rot_err = [], []
    conf = np.zeros((3, 3), np.int64)  # window code (0 ground, 1 visible, 2 hidden) x label code
    conf_near = np.zeros((3, 3), np.int64)  # 0.75-1.2 m ahead, the slowdown corridor
    fwd = lay.x0 + lay.res * np.arange(lay.nx)
    for n in walk:
        fr = sp.frames[n]
        bp, bR = pose(fr["base"])
        cp, cR = pose(fr["camera"])
        ep, eR = cam.pose_from_base(bp, bR)
        pos_err.append(float(np.linalg.norm(cp - ep)))
        rot_err.append(float(np.degrees(np.arccos(np.clip((np.trace(eR.T @ cR) - 1) / 2, -1, 1)))))
        w = fr["window"]
        h, ice, occ = np.asarray(w["height"]), np.asarray(w["ice"]), np.asarray(w["occluded"], bool)
        pts = window_points(bp[0], bp[1], float(quat_yaw(np.asarray(fr["base"]["quat_wxyz"]))), h, lay)
        u, v, X, _ = cam.project(pts, cp, cR)
        ok = cam.in_view(u, v, X) & ~occ
        if not ok.any():
            continue
        lab = read_png(sp.path / fr["label"], label=True)
        lv = lab[v[ok].astype(int), u[ok].astype(int)]
        iv = ice[ok].astype(int)
        np.add.at(conf, (iv, np.minimum(lv, 2)), 1)
        near = np.broadcast_to((fwd >= 0.75) & (fwd <= 1.2), ice.shape)[ok]
        np.add.at(conf_near, (iv[near], np.minimum(lv[near], 2)), 1)
    out["walk_frames_checked"] = len(walk)
    if walk:
        out["camera_pos_err_m_max"] = max(pos_err)
        out["camera_rot_err_deg_max"] = max(rot_err)
    rows = {0: "ground", 1: "visible", 2: "hidden"}
    out["window_vs_label"] = {rows[i]: {"n": int(conf[i].sum()), "label_ground": float(conf[i, 0] / max(conf[i].sum(), 1)),
                                        "label_ice": float(conf[i, 1] / max(conf[i].sum(), 1)),
                                        "label_other": float(conf[i, 2] / max(conf[i].sum(), 1))} for i in range(3)}
    out["window_vs_label_0.75-1.2m"] = {rows[i]: {"n": int(conf_near[i].sum()),
                                                  "agree": float(conf_near[i, 1 if i == 1 else 0] / max(conf_near[i].sum(), 1))}
                                        for i in range(3)}

    posed = [n for n in pick if sp.frames[n]["kind"] == "posed"]
    if posed:
        rp = np.array([rpy(pose(sp.frames[n]["camera"])[1]) for n in posed])
        out["posed_roll_deg_q01_q99"] = np.degrees(np.quantile(rp[:, 0], [0.01, 0.99])).round(2).tolist()
        out["posed_pitch_deg_q01_q99"] = np.degrees(np.quantile(rp[:, 1], [0.01, 0.99])).round(2).tolist()
    pf = load_interface()["rgb_ice"].get("posed_frames", {})
    out["yaml_posed_frames_keys"] = sorted(pf)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--frames", type=int, default=400, help="frames sampled per split for the image checks")
    args = ap.parse_args()
    for s in args.splits:
        print(json.dumps(check_split(s, args.frames), indent=1))


if __name__ == "__main__":
    main()
