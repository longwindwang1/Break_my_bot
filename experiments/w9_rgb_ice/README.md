# W9: RGB visible-ice model (front camera → terrain-risk ice input)

**Status (2026-12-12).**
- **Done:**
  - Unity data (§14.1–14.5): 41.5k frames, checked against the Linux conventions;
  - training: 33 min on CPU;
  - offline evaluation, the threshold (written to the yaml), ONNX export and the Unity reference.
  - [Results](#results-2026-12-12).
- **Primary rule (offline):** passes. On held-out appearances, memory BEV F1 at 0.75–1.2 m is 0.378 for `rgb` and 0.084
  for `colour`: +0.294 [+0.214, +0.380].
- **Weak point:** on held-out appearances the model over-fires on ground. It slows 34 % of the time where the
  privileged flag slows 19 %, though it keeps 97 % of the privileged slowdowns.
- **Open:**
  - round 2: the data is specified in `docs/unity_handoff.md` §14.8, and the decision rule is fixed
    [below](#round-2-plan-and-decision-rule-fixed-2026-12-12-before-its-data);
  - the closed loop (rule 3) needs Unity §12 (the terrain-risk runner) and §14.6–14.7.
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

## Results (2026-12-12)
### Data (Unity §14.5, made on the Windows machine, copied as `rgb_data.zip` to `logs/rgb_data/`)
| split | posed | walking frames (episodes × 75) | hidden ice | appearance families |
|---|---:|---:|---:|---|
| `train` | 20 000 | 2 213 | 0 | checker, noise, speckle, tiles |
| `val` | 2 000 | 1 516 | 0 | noise, speckle, tiles (walking: tiles only) |
| `test` | 1 000 | 6 736 | 0.5 | training families, new levels |
| `test_appearance` | 1 000 | 6 943 | 0.5 | held out: cells+light, stripes+light |
| `check` | 60 | 75 | 0.5 | noise (the §14.5 pre-check split) |

The manifests record the generator commit `65eaaa4` (Windows; not yet on GitHub when this was written).
Their yaml sha256 is the current yaml with CRLF line endings, so the content is the same.

**Checks** (`models/rgb_ice/check_data.py`, 400 frames per split):
- No missing files. Images are 320 × 180. Label codes are 0 / 1 / 2 only: about 46 % ground, 3–6 % visible ice,
  49 % other (mostly sky).
- **Camera = base × yaml mount** on walking frames: max error 1.3e-5 m and 3e-6°.
- **Labels agree with the projection.** Window points projected with `camera.project` land on label pixels of their
  ice code:

  | window code | label code | overall | 0.75–1.2 m corridor |
  |---|---|---:|---:|
  | visible ice | ice | 95 % | 99 % |
  | ground | ground | 97–99.5 % | 99.7–99.9 % |
  | hidden ice | ground | 99 % | 99.7–100 % |

- **Rendering of hidden ice.** It is not rendered: the trained model fires on it as often as on ground (6.2 vs 6.4 %
  of points above threshold on `test`).
- Sample frames were inspected by eye. The blue non-slippery distractors are labelled ground.

### Training
`python -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val --name w9_rgb`
- Run `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb`: CPU with 8 threads, 30 epochs, 20 824 iterations, 33 min, seed 0.
- Best val pixel ice IoU 0.553 (P 0.69, R 0.73) at iteration 11 798.
- **Threshold:** 0.45, the maximum val memory F1 at 0.75–1.2 m. It is written to yaml `rgb_ice.threshold`.
- Export: `export/models/go2_rgb_ice.onnx` (174 kB), reference `experiments/w3_reference/go2_rgb_ice.json`.
  - `pytest models/rgb_ice export/test_rgb_parity.py`: 16 passed.
  - The reference now computes its projections from the float32 points it stores. Before, one value differed by
    1.2e-6 against the 1e-6 tolerance.

### Offline results (`results.json`, `summary.md`)
**Memory BEV F1 by distance ahead** (TinySeg at 0.45; colour = HSV box fitted on `train`, its train pixel IoU is
0.12):

| band | `test`: rgb | `test`: colour | `test`: rgb AUROC | `test_appearance`: rgb | `test_appearance`: colour | `test_appearance`: rgb AUROC |
|---|---:|---:|---:|---:|---:|---:|
| behind 0.75 m | 0.535 | 0.088 | 0.77 | 0.379 | 0.083 | 0.75 |
| **0.75–1.2 m** | **0.587** | 0.085 | 0.82 | **0.378** | 0.084 | 0.82 |
| 1.2–2.0 m | 0.626 | 0.086 | 0.88 | 0.386 | 0.085 | 0.82 |
| 2.0–3.3 m | 0.495 | 0.079 | 0.78 | 0.378 | 0.081 | 0.76 |

- **Rule 1 (primary): passes.** On `test_appearance`, rgb − colour = **+0.294 [+0.214, +0.380]** (96 episodes). On
  `test` it is +0.502 [+0.425, +0.574].
- **Pixels** (ice IoU / precision / recall):

  | split | rgb | colour |
  |---|---|---|
  | val | 0.553 / 0.69 / 0.73 | |
  | `test` | 0.377 / 0.46 / 0.68 | 0.050 |
  | `test_appearance` | 0.257 / 0.28 / 0.73 | 0.046 |

  Recall holds up. Precision is what falls on new levels and new appearances.
- **Window points** (600 walking frames per split; share above 0.45):

  | split | visible ice | ground | hidden ice |
  |---|---:|---:|---:|
  | `test` | 81 % | 6.4 % | 6.2 % |
  | `test_appearance` | 83 % | 12.2 % | 15.1 % |

**Rule 2 (descriptive): slowdown decisions of the deployed rule** (v1 `ice_excess`, v2 `total`), against
`privileged`:

| split | arm | slowdown rate | agreement | privileged slowdowns kept |
|---|---|---:|---:|---:|
| `test` | privileged | 17.4 % | 1 | 1 |
| | **rgb** | 22.8 % | **0.928** | **94.6 %** |
| | colour | 34.3 % | 0.725 | 69.6 % |
| | none | 10.4 % | 0.928 | 59.0 % |
| `test_appearance` | privileged | 19.4 % | 1 | 1 |
| | **rgb** | 34.2 % | 0.839 | **96.7 %** |
| | colour | 31.0 % | 0.775 | 72.0 % |
| | none | 13.1 % | **0.936** | 67.1 % |

- rgb − colour agreement: +0.202 [+0.122, +0.285] on `test`, and +0.064 [−0.032, +0.157] on `test_appearance`.
- **How to read it.** Slowdowns are a minority, so plain agreement favours never slowing for ice (`none`). The useful
  pair of numbers is the slowdowns kept and the extra slowdowns.
  - rgb keeps nearly all the privileged slowdowns, 95–97 %, where `none` keeps 59–67 %.
  - It adds extra slowdowns: 23 % vs 17 % on training appearances, but 34 % vs 19 % on held-out ones. About 45 % of its
    slowdowns there are ones the privileged flag would not make.

**Per appearance family** (`per_family.py`, `per_family.json`; pixel ice IoU / precision):

| split | family, frame kind | IoU / P |
|---|---|---|
| val | tiles, walking | 0.58 / 0.81 |
| val | speckle, posed | 0.67 / 0.82 |
| `test` | tiles, walking | 0.57 / 0.67 |
| `test` | noise, walking | 0.54 / 0.59 |
| `test` | speckle, walking | 0.22 / 0.28 |
| `test` | checker, walking | 0.31 / 0.50 |
| `test_appearance` | cells+light, walking | 0.26 / 0.28 |
| `test_appearance` | stripes+light, walking | 0.19 / 0.21 |
| `test_appearance` | stripes+light, posed | 0.50 / 0.67 |

The false positives concentrate in some families' walking frames, held-out and training families alike. Val's
walking frames were all `tiles`, so model selection never saw that weakness.

### Conclusion so far
- **The camera model does what the colour box cannot.** It finds the ice in the slowdown corridor (BEV F1 0.38–0.59
  vs 0.08), and it keeps 95–97 % of the privileged flag's slowdowns.
- **Its cost is extra slowdowns under unseen appearances**: 34 % of the time vs 19 %.
- **Rule 3, the closed loop, decides whether that trade is worth it.** It needs Unity §12 (terrain-risk runner) and
  §14.6–14.7.
- **Improvements, untested.** Neither has been tried yet:
  1. more appearance families and walking frames in train and val (val walks were one family);
  2. requiring two observations before a memory cell counts as ice.

## Round 2 (plan and decision rule fixed 2026-12-12, before its data)
**Why.** See round 1's results and the sample sheets: `samples_train.png`, and `samples_test_appearance.png` (round 1's
held-out split, now inspected).
- The false positives come from dark, shadowed ground and from pale sand or whitish ground.
- Some visible ice is barely visible under strong light.
- Training walking frames covered 2 families, and val's walking frames 1 family.

**Data:** `docs/unity_handoff.md` §14.8.
- Wider and dimmer light; pale-matte and dark-glossy hard negatives; a contrast floor for visible ice; walking
  episodes balanced over all training families.
- New splits `r2_train`, `r2_val`, `r2_test_dim` (training families, dim tail) and `r2_test_appearance2` (new held-out
  families `hex`, `planks`, uninspected).
- Per-frame `light` and `ice_contrast` fields.

**Why a new held-out split.** Round 1's `test_appearance` was inspected to design round 2, so it is no longer a clean
test. It stays as a secondary comparison.

**Training (Linux).**
- Two candidates on `r2_train`: **A**, round 1's augmentation; **B**, a stronger photometric augmentation (gamma,
  brightness down to 0.4 ×, colour casts, random shadow polygons).
- One of them is chosen on `r2_val` only: corridor memory F1 at its own val threshold.
- The chosen model gets its threshold from `r2_val`, as in round 1.

**Decision rule.** Round 2 replaces round 1's ONNX and `rgb_ice.threshold` only if all of these hold on
`r2_test_appearance2`. The comparison is round 2 at its threshold vs round 1 at 0.45, paired over walking episodes
with a 95 % bootstrap CI.
1. **False slowdowns** fall: the per-frame rate of the deployed slowdown rule slowing where `privileged` does not.
   Round 2 − round 1: the CI upper bound must be < 0.
2. **Privileged slowdowns kept** do not drop. Round 2 − round 1: the CI lower bound must be > −0.03 (non-inferiority,
   3 points).
3. **Rule 1 still holds:** corridor memory BEV F1, round 2 − colour (the box refit on `r2_train`), CI lower bound > 0.

**Reported, not decisive:**
- the same metrics on `r2_test_dim`, round 1's `test`, and `test_appearance` (secondary, inspected);
- pixel IoU per family;
- results binned by `ice_contrast` and by light;
- memory with a second-observation rule (a cell counts as ice only after two observations above threshold), as an
  offline ablation.

If round 2 fails rule 1 or 2, round 1 stays deployed and the report says so. The closed loop (rule 3 of round 1,
§14.7) runs with whichever model is deployed, on `hex` / `planks`.

## Round 2 data (generated 2026-12-12, handoff §14.8)
Unity generator commit `4bcd9b1` (`BMB/RGB/Round 2/...`); one zip, `logs/rgb_data/rgb_round2.zip` (2.9 GB, not in git).

| split | frames | walking episodes (counted / started) | families |
|---|---:|---|---|
| `r2_train` | 36 811 | 50 per family (200 / 302) | checker, noise, tiles, speckle |
| `r2_val` | 5 554 | 10 per family (40 / 74) | same |
| `r2_test_dim` | 5 037 | 15 per family (60 / 83), light = dim tail | same |
| `r2_test_appearance2` | 11 198 | 60 per family (120 / 186) | hex, planks |
| `r2_check` | 397 | 1 per family (4 / 6) | same as train |

- Frames include the part of an episode before a fall: a fall or leaving the arena does not count towards the quota (the
  episode is redone with a new level), so the frame counts are above the table's `posed + 75 x episodes`.
- Every episode has its own level and appearance, one walker; the policy alternates v1 / v2 within a family.
- New per-frame fields: `light` {elevation_deg, azimuth_deg, intensity, kelvin, ambient}, `ice_contrast`; manifests add
  `round`, `light_mode`, `episodes_by_family`, `walks_started`, `walks_ended_early`.
- Assumptions to know when reading the data:
  - ice-tinted ground tiles (20 %) are a same-texture patch with a colour from the ice range, labelled ground;
  - the ΔE >= 12 rule uses the texture mean of the ground (plain and tinted), so the per-frame `ice_contrast` is the
    real check (mean over frames with ice: about 15 in `r2_check`, some frames near 0 where little ice is in view).
- `r2_test_appearance2` images were not opened on the Unity side.
