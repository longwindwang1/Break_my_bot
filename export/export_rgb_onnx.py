"""Export the RGB-ice segmentation net (TinySeg, W9) to ONNX for Unity, and write the Unity reference.

Input "rgb" [1, 3, H, W] float32 in [0, 1] (RGB, row 0 at the top; yaml rgb_ice.camera, H x W = 180 x 320); output
"probs" [1, 3, H / 4, W / 4], softmax over ground / visible ice / other. The input normalization is baked in. Static
shapes. Ops: Sub, Div, Conv (incl. depthwise, group = channels; batch norm folded in), Relu, Resize (linear; its sizes
come from Shape / Slice / Concat of the feature map), Add, Softmax.

Reference (experiments/w3_reference/go2_rgb_ice.json): consecutive walking frames of one episode with their images
(uint8), the ONNX probabilities, and the projection / memory steps of models/rgb_ice/project.py: per frame the
window points, observed P, range, observed mask, and the memory ice channel after the frame at a fixed threshold.

  ~/miniforge3/envs/env_isaaclab/bin/python export/export_rgb_onnx.py --run logs/rgb_ice/<run> \
      [--reference_split logs/rgb_data/test] -> export/models/go2_rgb_ice.onnx (+ reference)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from isaac.interface import INTERFACE_PATH, REPO_ROOT, load_interface
from models.rgb_ice.camera import load_camera
from models.rgb_ice.data import RgbSplit, pose
from models.rgb_ice.model import TinySeg, load_model
from models.rgb_ice.project import IceMemory, observe, window_points
from models.terrain_risk.patches import load_risk_layout
from models.world_model.dataset import quat_yaw

OUT = REPO_ROOT / "export" / "models" / "go2_rgb_ice.onnx"
REF = REPO_ROOT / "experiments" / "w3_reference" / "go2_rgb_ice.json"
REF_THRESHOLD = 0.5  # fixed for the reference, so it does not change when rgb_ice.threshold is set


class RgbOnnx(nn.Module):
    def __init__(self, model: TinySeg):
        super().__init__()
        self.model = model

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(rgb), dim=1)


def section_sha(name: str) -> str:
    return hashlib.sha256(json.dumps(load_interface()[name], sort_keys=True).encode()).hexdigest()


def export(run: str | Path | None, out: str | Path = OUT, opset: int = 18, model: TinySeg | None = None) -> Path:
    """Export run/model.pt (or an in-memory model, for tests) to out."""
    out = Path(out)
    ckpt = {"iter": -1}
    if model is None:
        model, ckpt = load_model(Path(run) / "model.pt", "cpu")
    cam = load_camera()
    module = RgbOnnx(model.eval()).eval()
    out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.zeros(1, 3, cam.height, cam.width)
    torch.onnx.export(module, (x,), str(out), export_params=True, opset_version=opset, input_names=["rgb"],
                      output_names=["probs"], dynamic_axes={}, dynamo=False)
    m = onnx.load(out)
    meta = {"kind": "rgb_ice", "run": os.path.relpath(Path(run), REPO_ROOT) if run is not None else "",
            "iter": str(ckpt.get("iter", -1)), "width": str(cam.width), "height": str(cam.height), "output_stride": "4",
            "classes": ",".join(load_interface()["rgb_ice"]["classes"]),
            "robot_interface_sha256": hashlib.sha256(INTERFACE_PATH.read_bytes()).hexdigest(),
            "rgb_ice_sha256": section_sha("rgb_ice")}
    del m.metadata_props[:]
    for k, v in meta.items():
        m.metadata_props.add(key=k, value=v)
    onnx.checker.check_model(m)
    onnx.save(m, out)
    return out


def arr(a: np.ndarray, integer: bool = False) -> dict:
    a = np.asarray(a)
    data = a.astype(np.int64).ravel().tolist() if integer else [float(np.float32(v)) for v in a.ravel()]
    return {"shape": list(a.shape), "data": data}


def write_reference(onnx_path: Path, split_dir: Path, out: Path = REF, n_frames: int = 3, episode: int = 0) -> Path:
    """Reference for the Unity parity tests (handoff section 14.7), from the first n_frames of a walking episode."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    split = RgbSplit(split_dir)
    rgb, _ = split.images()
    eps = split.walk_episodes()
    if not eps:
        raise ValueError(f"{split_dir} has no walking frames")
    frames = eps[min(episode, len(eps) - 1)][:n_frames]
    itf = load_interface()
    cam, lay, mc = load_camera(itf), load_risk_layout(itf), itf["rgb_ice"]["memory"]
    mem = IceMemory(mc["res"], mc["max_age_s"])
    docs = []
    for n in frames:
        fr = split.frames[n]
        img = np.asarray(rgb[n])
        probs = sess.run(["probs"], {"rgb": (img.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)})[0]
        bp, _ = pose(fr["base"])
        yaw = float(quat_yaw(np.asarray(fr["base"]["quat_wxyz"])))
        heights = np.asarray(fr["window"]["height"], np.float64)
        # the reference stores float32 points (arr): compute from exactly those, so the file is self-consistent
        pts = window_points(bp[0], bp[1], yaw, heights, lay).astype(np.float32).astype(np.float64)
        cp, cR = pose(fr["camera"])
        occ = np.asarray(fr["window"]["occluded"], bool)
        p, rng, seen = observe(cam, cp, cR, pts, probs[0, 1], occ)
        mem.update(pts, p, rng, seen, float(fr["t_s"]))
        docs.append({"frame": int(n), "t_s": float(fr["t_s"]), "camera": fr["camera"], "base": fr["base"], "base_yaw": yaw,
                     "rgb_hwc_uint8": arr(img, integer=True), "probs": arr(probs[0]),
                     "window_height": arr(heights), "window_occluded": arr(occ, integer=True),
                     "window_points": arr(pts), "observed": arr(seen, integer=True), "p_observed": arr(np.nan_to_num(p, nan=-1.0)),
                     "range": arr(rng), "memory_p": arr(np.nan_to_num(mem.read(pts), nan=-1.0)),
                     "ice_channel": arr(mem.ice_channel(pts, REF_THRESHOLD))})
    doc = {"model": os.path.relpath(onnx_path, REPO_ROOT), "source": str(split_dir), "threshold": REF_THRESHOLD,
           "note": "p_observed / memory_p: -1 = not observed. Frames are consecutive (rgb_ice.rate_hz) and share one memory.",
           "frames": docs}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--reference_split", default=None, help="split dir with walking frames for the Unity reference")
    p.add_argument("--reference_out", default=str(REF))
    a = p.parse_args()
    out = export(a.run, a.out, a.opset)
    m = onnx.load(out)
    print(f"[export_rgb] {out}: ops {sorted({n.op_type for n in m.graph.node})}")
    if a.reference_split:
        print(f"[export_rgb] reference -> {write_reference(out, Path(a.reference_split), Path(a.reference_out))}")


if __name__ == "__main__":
    main()
