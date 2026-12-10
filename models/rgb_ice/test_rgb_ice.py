"""RGB-ice tests: camera conventions, projection, memory fusion, data format, model, training and evaluation pieces.

    env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python -m pytest models/rgb_ice -v
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from isaac.interface import REPO_ROOT
from models.terrain_risk.patches import grid_xy, load_risk_layout

from .camera import load_camera, quat_to_matrix, rpy_to_matrix
from .data import RgbSplit
from .model import TinySeg
from .project import IceMemory, observe, sample_map, window_forward_m, window_points
from .synthetic import quat_wxyz, write_split
from .train import augment, class_weights, loss_fn, seg_metrics, to_tensor

CAM = load_camera()
LAY = load_risk_layout()


@pytest.fixture(scope="module")
def syn(tmp_path_factory) -> RgbSplit:
    return RgbSplit(write_split(tmp_path_factory.mktemp("rgb") / "syn", n_posed=24, n_walk=2, seed=3, walk_s=3.0))


def test_camera_intrinsics_and_round_trip():
    assert abs(CAM.vfov_deg - 88.51) < 0.01  # Unity Camera.fieldOfView (vertical)
    R = rpy_to_matrix(0.1, -0.2, 1.3)
    pos = np.array([1.0, -2.0, 0.4])
    rays = CAM.pixel_rays(R)
    pts = pos + 3.0 * rays
    u, v, X, rng = CAM.project(pts, pos, R)
    uu, vv = np.meshgrid(np.arange(CAM.width) + 0.5, np.arange(CAM.height) + 0.5)
    np.testing.assert_allclose(u, uu, atol=1e-9)
    np.testing.assert_allclose(v, vv, atol=1e-9)
    np.testing.assert_allclose(rng, 3.0, atol=1e-12)
    np.testing.assert_allclose(quat_to_matrix(quat_wxyz(R)), R, atol=1e-12)


def test_ground_visible_from_0p75_m_at_walking_height():
    """The design note's geometry: camera ~0.41 m up, pitch 0 -> flat ground enters the image ~0.75 m ahead."""
    cp, cR = CAM.pose_from_base(np.array([0.0, 0.0, 0.365]), np.eye(3))
    np.testing.assert_allclose(cp, [0.32715, -0.00003, 0.40797])
    for d, inside in ((0.73, False), (0.77, True), (5.0, True)):
        u, v, X, _ = CAM.project(np.array([d, 0.0, 0.0]), cp, cR)
        assert bool(CAM.in_view(u, v, X)) == inside, d
    u, v, X, _ = CAM.project(np.array([-1.0, 0.0, 0.0]), cp, cR)  # behind
    assert not CAM.in_view(u, v, X)


def test_sample_map_half_pixel_convention():
    m = np.arange(12, dtype=float).reshape(3, 4)
    # map cell (a, b) is centred at image point ((b + .5) W / w, (a + .5) H / h)
    W, H = 8, 6
    for a in range(3):
        for b in range(4):
            assert sample_map(m, np.array((b + 0.5) * W / 4), np.array((a + 0.5) * H / 3), W, H) == m[a, b]
    assert sample_map(m, np.array(0.0), np.array(0.0), W, H) == m[0, 0]  # clamped
    np.testing.assert_allclose(sample_map(m, np.array(4.0), np.array(1.0), W, H), (m[0, 1] + m[0, 2]) / 2)  # halfway between cells 1 and 2


def test_window_points_match_terrain_risk_grid():
    h = np.random.default_rng(0).normal(size=(LAY.ny, LAY.nx))
    pts = window_points(3.0, -1.0, 0.7, h, LAY)
    gx, gy = grid_xy(torch.tensor([3.0]), torch.tensor([-1.0]), torch.tensor([0.7]), LAY.nx, LAY.ny, LAY.x0, LAY.y0, LAY.res)
    np.testing.assert_allclose(pts[..., 0], gx[0].numpy(), atol=1e-5)
    np.testing.assert_allclose(pts[..., 1], gy[0].numpy(), atol=1e-5)
    np.testing.assert_array_equal(pts[..., 2], h)
    assert window_forward_m(LAY)[0, 0] == pytest.approx(-1.3) and window_forward_m(LAY)[0, -1] == pytest.approx(3.3)


def test_observe_occlusion_and_view():
    cp, cR = CAM.pose_from_base(np.array([0.0, 0.0, 0.365]), np.eye(3))
    pts = window_points(0.0, 0.0, 0.0, np.zeros((LAY.ny, LAY.nx)), LAY)
    prob = np.full((45, 80), 0.9)
    p, rng, seen = observe(CAM, cp, cR, pts, prob)
    fwd = window_forward_m(LAY)
    assert not seen[fwd < 0.7].any() and seen[(fwd > 1.0) & (np.abs(pts[..., 1]) < 1.0)].all()
    np.testing.assert_allclose(p[seen], 0.9)
    assert np.isnan(p[~seen]).all()
    occ = np.zeros_like(seen)
    occ[:, 30] = True
    _, _, seen2 = observe(CAM, cp, cR, pts, prob, occ)
    assert not seen2[:, 30].any() and (seen2 == (seen & ~occ)).all()


def test_memory_keeps_closest_unless_stale():
    mem = IceMemory(res=0.1, max_age_s=2.0)
    pt = np.array([[1.0, 2.0, 0.0]])
    one = np.array([True])
    mem.update(pt, np.array([0.2]), np.array([3.0]), one, t=0.0)
    mem.update(pt, np.array([0.9]), np.array([1.0]), one, t=0.2)    # closer: replaces
    mem.update(pt, np.array([0.1]), np.array([2.0]), one, t=0.4)    # farther, fresh: kept out
    assert mem.read(pt)[0] == 0.9
    mem.update(pt, np.array([0.1]), np.array([2.0]), one, t=2.5)    # farther but stored one is stale: replaces
    assert mem.read(pt)[0] == 0.1
    mem.update(pt + 5, np.array([0.7]), np.array([1.0]), np.array([False]), t=3.0)  # not observed: ignored
    assert np.isnan(mem.read(pt + 5)[0])
    np.testing.assert_array_equal(mem.ice_channel(np.vstack([pt, pt + 5]), 0.05), [1.0, 0.0])
    mem.reset()
    assert np.isnan(mem.read(pt)[0])


def test_split_format_round_trip(syn):
    rgb, lab = syn.images()
    assert rgb.shape == (len(syn), CAM.height, CAM.width, 3) and lab.shape == (len(syn), CAM.height, CAM.width)
    assert set(np.unique(lab)) <= {0, 1, 2}
    eps = syn.walk_episodes()
    assert len(eps) == 2 and all(np.all(np.diff([syn.frames[n]["t_s"] for n in e]) > 0) for e in eps)
    rgb2, _ = RgbSplit(syn.path).images()  # cached
    np.testing.assert_array_equal(rgb2[3], rgb[3])


def test_labels_agree_with_projection(syn):
    """The renderer (pixel rays) and the projection (camera.project) use one convention: projected visible-ice
    window points land on ice pixels of the label image."""
    from .data import pose
    from models.world_model.dataset import quat_yaw

    _, lab = syn.images()
    hits = total = 0
    for e in syn.walk_episodes():
        for n in e:
            fr = syn.frames[n]
            bp, _ = pose(fr["base"])
            pts = window_points(bp[0], bp[1], float(quat_yaw(np.asarray(fr["base"]["quat_wxyz"]))), np.asarray(fr["window"]["height"]), LAY)
            cp, cR = pose(fr["camera"])
            u, v, X, _ = CAM.project(pts, cp, cR)
            ok = CAM.in_view(u, v, X) & (np.asarray(fr["window"]["ice"]) == 1)
            if ok.any():
                total += int(ok.sum())
                hits += int((lab[n][v[ok].astype(int), u[ok].astype(int)] == 1).sum())
    assert total > 20 and hits / total > 0.95


def test_model_shapes_and_size():
    m = TinySeg()
    assert sum(p.numel() for p in m.parameters()) < 50_000
    assert m(torch.rand(2, 3, CAM.height, CAM.width)).shape == (2, 3, 45, 80)


def test_training_reduces_loss(syn):
    torch.manual_seed(0)
    rgb, lab = syn.images()
    idx = np.arange(8)
    x, y = to_tensor(rgb, idx, "cpu"), torch.from_numpy(np.ascontiguousarray(lab[idx])).long()
    w = class_weights(lab)
    assert w.shape == (3,) and abs(float(w.mean()) - 1) < 1e-6
    m = TinySeg()
    opt = torch.optim.AdamW(m.parameters(), 3e-3)
    g = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(40):
        m.train()
        loss = loss_fn(m(augment(x, g)), y, w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.mean(losses[-5:]) < 0.7 * np.mean(losses[:5])
    met = seg_metrics(m, np.asarray(rgb[:8]), np.asarray(lab[:8]), "cpu")
    assert 0 <= met["ice_iou"] <= 1 and met["pixels"] == 8 * CAM.width * CAM.height


def test_augment_keeps_range_and_grey():
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 3, 8, 8)
    y = augment(x, g)
    assert y.min() >= 0 and y.max() <= 1
    grey = torch.full((1, 3, 4, 4), 0.5)
    z = augment(grey, torch.Generator().manual_seed(1))
    assert torch.allclose(z[:, 0], z[:, 1], atol=0.08) and torch.allclose(z[:, 1], z[:, 2], atol=0.08)  # hue shift keeps grey ~grey


def test_colour_threshold_and_slowdown(syn):
    from .evaluate import RISK_RUN, ColourThreshold, slowdown

    rgb, lab = syn.images()
    c = ColourThreshold.fit(rgb, lab, pixels=50_000)
    assert 0 <= c.train_iou <= 1 and set(c.p) == {"hc", "hw", "s_min", "v_min"}
    assert c(np.asarray(rgb[0])).shape == (CAM.height, CAM.width)
    run = REPO_ROOT / RISK_RUN / "model.pt"
    if not run.exists():
        pytest.skip(f"missing {run}")
    from models.terrain_risk.model import load_risk_model

    model, _ = load_risk_model(run, "cpu")
    F = 4
    h = np.zeros((F, LAY.ny, LAY.nx))
    ice = np.zeros((F, LAY.ny, LAY.nx), np.float32)
    ice[2:, :, 20:30] = 1.0  # a band of visible ice ahead
    d = slowdown(model, h, ice, np.tile([0.8, 0.0, 0.0], (F, 1)), np.array([0, 1, 0, 1]), LAY)
    assert d.shape == (F,) and not d[0]  # flat ground without ice: v1 (ice_excess) never slows
