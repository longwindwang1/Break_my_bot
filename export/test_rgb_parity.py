"""RGB-ice (W9) export parity tests.

- always: an untrained TinySeg exported to a temp file matches PyTorch, with the IO contract and metadata;
- tracked model (export/models/go2_rgb_ice.onnx; skipped until it exists): IO contract, PyTorch == ONNX for its run,
  and the Unity reference (experiments/w3_reference/go2_rgb_ice.json) is reproduced by the ONNX and by
  models/rgb_ice/project.py.

    ~/miniforge3/envs/env_isaaclab/bin/python -m pytest -k rgb -v
"""

import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from export.export_rgb_onnx import OUT, REF, RgbOnnx, export
from isaac.interface import REPO_ROOT
from models.rgb_ice.camera import load_camera, quat_to_matrix
from models.rgb_ice.model import TinySeg, load_model
from models.rgb_ice.project import IceMemory, observe

CAM = load_camera()


def check_contract(sess: ort.InferenceSession):
    (i,), (o,) = sess.get_inputs(), sess.get_outputs()
    assert (i.name, list(i.shape)) == ("rgb", [1, 3, CAM.height, CAM.width])
    assert (o.name, list(o.shape)) == ("probs", [1, 3, -(-CAM.height // 4), -(-CAM.width // 4)])
    meta = sess.get_modelmeta().custom_metadata_map
    for k in ("kind", "run", "iter", "width", "height", "output_stride", "classes", "robot_interface_sha256", "rgb_ice_sha256"):
        assert k in meta
    assert meta["kind"] == "rgb_ice" and meta["classes"] == "ground,visible_ice,other"


def test_rgb_untrained_export_matches_torch(tmp_path):
    torch.manual_seed(0)
    model = TinySeg().eval()
    with torch.no_grad():  # non-trivial batch-norm statistics
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.2, 0.2)
                mod.running_var.uniform_(0.5, 1.5)
    out = export(None, tmp_path / "rgb.onnx", model=model)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    check_contract(sess)
    x = torch.rand(1, 3, CAM.height, CAM.width)
    ref = RgbOnnx(model)(x).detach().numpy()
    got = sess.run(["probs"], {"rgb": x.numpy()})[0]
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)
    np.testing.assert_allclose(got.sum(1), 1.0, atol=1e-5)


@pytest.fixture(scope="module")
def session():
    if not OUT.exists():
        pytest.skip(f"missing {OUT}; train models.rgb_ice and run export/export_rgb_onnx.py")
    return ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])


def test_rgb_tracked_contract(session):
    check_contract(session)


def test_rgb_tracked_torch_vs_onnx(session):
    run = REPO_ROOT / session.get_modelmeta().custom_metadata_map["run"]
    if not (run / "model.pt").exists():
        pytest.skip(f"missing training run {run}")
    model, _ = load_model(run / "model.pt")
    x = torch.rand(1, 3, CAM.height, CAM.width, generator=torch.Generator().manual_seed(1))
    np.testing.assert_allclose(session.run(["probs"], {"rgb": x.numpy()})[0], RgbOnnx(model)(x).detach().numpy(), atol=1e-5, rtol=0)


def test_rgb_reference(session):
    if not REF.exists():
        pytest.skip(f"missing {REF}; export with --reference_split")
    doc = json.loads(REF.read_text())
    a = lambda d: np.asarray(d["data"], dtype=np.float64).reshape(d["shape"])  # noqa: E731
    mem = IceMemory()
    for fr in doc["frames"]:
        img = a(fr["rgb_hwc_uint8"])
        probs = session.run(["probs"], {"rgb": (img.transpose(2, 0, 1)[None] / 255.0).astype(np.float32)})[0][0]
        np.testing.assert_allclose(probs, a(fr["probs"]), atol=1e-5, rtol=0)
        pts = a(fr["window_points"])
        cp, cR = np.asarray(fr["camera"]["pos"]), quat_to_matrix(np.asarray(fr["camera"]["quat_wxyz"]))
        p, rng, seen = observe(CAM, cp, cR, pts, a(fr["probs"])[1], a(fr["window_occluded"]).astype(bool))
        np.testing.assert_array_equal(seen, a(fr["observed"]).astype(bool))
        np.testing.assert_allclose(np.nan_to_num(p, nan=-1.0), a(fr["p_observed"]), atol=1e-6)
        np.testing.assert_allclose(rng, a(fr["range"]), atol=1e-5)
        mem.update(pts, p, rng, seen, fr["t_s"])
        np.testing.assert_allclose(np.nan_to_num(mem.read(pts), nan=-1.0), a(fr["memory_p"]), atol=1e-6)
        np.testing.assert_array_equal(mem.ice_channel(pts, doc["threshold"]), a(fr["ice_channel"]))
