# W9: RGB visible-ice model (front camera → terrain-risk ice input)

**Status (2026-12-10).**
- **Done (Linux side):** code, tests and a synthetic end-to-end smoke run, all CPU-only.
- **Waiting for:** the Unity data (`docs/unity_handoff.md` §14.1–14.5).
- **Results:** none yet.
- **Design and sources:** `docs/rgb_model_design.md`. **Spec:** yaml `rgb_ice`.

## Question
Can a small camera model replace the terrain-risk model's privileged visible-ice flag, and keep the slowdown
decisions and fall reductions that the flag gives?
- With the flag, W6's visible-ice fall AUROC is 0.91; without it, 0.75–0.79.
- With the flag, v1's `ice_excess` slowdown cut its ice falls by 32 %.

The model must also beat a colour threshold. Otherwise "vision" here is only colour matching, which is all the
current Unity overlay would need.

## Arms
| arm | ice input of the terrain-risk model |
|---|---|
| B0 `none` | all zero (height only) |
| B1 `privileged` | `KindAt == visible` at each ray hit: the upper bound |
| B2 `colour` | memory of an HSV box fitted on the training split (`ColourThreshold`) |
| `rgb` | memory of TinySeg's P(visible ice) > threshold (`models/rgb_ice/project.py`) |

## Data (Unity, handoff §14.5)
- **Posed frames:** 20 000 train and 2 000 val. The base poses come from Isaac walking statistics (below).
- **Walking episodes** (15 s at 5 Hz): 40 train, 30 val, 120 `test` (new levels, half of the ice hidden), and 120
  `test_appearance` (held-out texture families and light).
- **Ice layout** as `isaac/ice.py` `IceSpec`.

**Pose statistics** (`models/rgb_ice/pose_stats.py` on `w6_geo_train`, `pose_stats.json`). Frames are at least 1 s
from the episode start and from a fall, under a forward command of at least 0.3 m/s:

| policy | frames | base height above terrain (5 / 50 / 95 %) | roll (5 / 50 / 95 %) | pitch (5 / 50 / 95 %) |
|---|---:|---|---|---|
| v1 | 63 572 | 0.197 / 0.371 / 0.404 m | −18.7 / −1.8 / 13.4° | −8.5 / −0.7 / 17.5° |
| v2 | 125 087 | 0.265 / 0.364 / 0.405 m | −9.8 / 0.5 / 11.5° | −18.8 / 0.4 / 15.2° |

The wide tails come from stairs, boxes and pits, where the terrain directly below the base is not the terrain under
the feet, and from slopes, where roll and pitch are measured against the world. They are kept on purpose, for
robustness.

## Decision rule (fixed before any Unity data)
1. **Offline, primary.** On `test_appearance`, the memory BEV F1 at 0.75–1.2 m ahead (the slowdown corridor) for
   `rgb` − `colour`. The 95 % paired bootstrap CI over walking episodes must have a lower bound > 0.
2. **Offline, downstream.** On `test` and `test_appearance`, report the agreement of the deployed slowdown decision with
   `privileged`'s, for `rgb`, `colour` and `none`, with episode-bootstrap CIs. This is descriptive; there is no
   threshold.
3. **Closed loop** (Unity, handoff §14.7, after §12 and §14.6). v1 falls on ice per 100 m: `rgb` must recover at least
   half of `privileged`'s reduction relative to `none`, and beat `colour` with a paired CI over robots. v2 is reported
   but not tested: its ice risk changes only 2–4 × with the flag.
4. **If the closed loop cannot be done in time,** the offline results (1–2) are the result, and the report says so.

The threshold is chosen on `val` only (maximum memory F1 at 0.75–1.2 m), then frozen and written to yaml
`rgb_ice.threshold`.

## Run (after the Unity data is on this machine)
```
PY="env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python"
$PY -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val --name w9_rgb       # ~30 min, CPU
$PY -m models.rgb_ice.evaluate --run logs/rgb_ice/<run> --train logs/rgb_data/train --val logs/rgb_data/val \
    --test logs/rgb_data/test logs/rgb_data/test_appearance --out experiments/w9_rgb_ice
$PY export/export_rgb_onnx.py --run logs/rgb_ice/<run> --reference_split logs/rgb_data/test
$PY -m pytest -k rgb -v
```

## Checks done (2026-12-10, CPU only; the GPU was busy with experiment 1)
- **Tests:** `models/rgb_ice/test_rgb_ice.py` (11) and `export/test_rgb_parity.py` (1 run, 3 skipped until a tracked
  model exists). They cover:
  - camera round trip (pixel rays ↔ projection), Unity's vertical FOV of 88.51°;
  - the ground entering the image between 0.73 and 0.77 m ahead at walking height;
  - the half-pixel map reads;
  - window points equal to terrain-risk's `grid_xy`;
  - occlusion and view masks;
  - the memory rules;
  - the split-format round trip;
  - **label pixels agreeing with projected ice points** (more than 95 %; this checks the renderer and the projection
    use one convention);
  - model size (< 50 k parameters);
  - training reducing the loss;
  - colour box and slowdown pieces;
  - untrained ONNX = PyTorch (1e-5).
- **Synthetic end-to-end smoke** (`models/rgb_ice/synthetic.py`). Splits: 600 posed frames + 6 episodes for train,
  100 + 4 for val, and two test splits of 6 episodes each. Then 4 epochs of training (16 s on CPU), evaluate, export,
  reference, and a reference reproduction check.
  - Every stage ran and every metric was produced.
  - The numbers mean nothing: the renderer is a toy and the training was tiny.
