# RGB visible-ice model: design (W9)

**Status (2026-12-10).**
- **Done (Linux side):** `models/rgb_ice/`, `export/export_rgb_onnx.py`, `export/test_rgb_parity.py`, yaml `rgb_ice`.
- **Open (Unity side):** `docs/unity_handoff.md` §14.
- **Protocol and results:** `experiments/w9_rgb_ice/README.md`.

Marks used below: [repo] = this repository's code or results, [meas] = measured on 2026-12-10, [n] = sources at the
end.

## 1. Role: fill the one input the height scan cannot see
The terrain-risk model (W6) takes ray-cast terrain height and a "visible ice" flag. That flag is read from the level's
ice map, so it is privileged [repo: yaml `terrain_risk.ice`].

**The flag is the missing information.**
- On visible ice, the fall AUROC is 0.91 with the flag and 0.75–0.79 without it. Geometry predictions do not change
  [repo: `experiments/w6_ice_risk`].
- v1's `ice_excess` slowdown cut its ice falls by 32 %, but only when most of the ice was visible.

**So the RGB model produces that flag from the front camera.** Everything downstream stays the same: the deployed
rule, its thresholds and the cautious gait [yaml `terrain_risk.slowdown`]. Like the world model, it never produces
actions.
- Precedents: vision predicting terrain properties, with labels from proprioception or simulation [1][2][5].
- Material class mapped to a friction distribution [4]. RGB to friction on a legged robot [6].

**Stairs are not the main task.** Steps, boxes and pits are geometry, and vertical ray casts already give it like a
perfect depth sensor: geometry AUROC 0.906 [repo: `experiments/w6_terrain_risk`]. Monocular geometry can only be
worse. A "step" class could at most serve as a far HUD hint, not counted as a result.

**What stays invisible stays with the world model.** Hidden ice and hidden pits look like the ground by design
[repo: `DeceptiveCover`, yaml]. The surprisal alarm fired within 1 s before about 45 % of ice falls [repo: W6].

## 2. Data: rendered in Unity
- The game renders with Unity (URP 17.3, Inference Engine 2.6.1) [repo].
- Isaac's ice is per-foot friction from a map, with no look at all [repo: `isaac/ice.py`].
- Isaac's TiledCamera is memory-heavy: at most 256 cameras recommended (v1.1), 512 on an RTX 4090 (v2.2) [7]. The
  laptop has 8 GB.

**Unity first has to show ice as ice.** Its only ice visual today is the debug overlay, whose colour encodes μ
(`FrictionZones.MuColour`: μ 0.05 = blue (0.25, 0.6, 1), μ 1.0 ≈ white, μ 1.5 = orange, linear between) [repo].
- A colour lookup recovers μ exactly from it, so a CNN would have nothing to learn.
- The RGB camera therefore never renders the overlay.
- Visible ice gets ice-like materials with randomized appearance, and the scenes get blue-but-grippy and glossy-dry
  distractors [8].

**Two kinds of frames** (handoff §14.5):
- **Posed frames**, with no physics. The base pose is drawn from Isaac walking statistics [meas, yaml
  `rgb_ice.posed_frames`: median base height 0.364 / 0.371 m for v2 / v1].
- **Walking episodes**, for the time fusion and the downstream decisions.

**Labels are exact and free in simulation.** They come from per-pixel rays and the cell's ice kind. Unity Perception
[10] is precedent for synthetic segmentation labels, but it is not needed.

**Self-supervised labels** are left as the path to real hardware [2][3]: the friction under a foot after it lands,
back-projected into the earlier images.

## 3. Camera
- **As on the robot:** Go2 front camera, 1280 × 720, 120° field of view [9].
  - URDF `front_camera` sits at base + (0.327, 0, 0.043) m, rpy 0 [repo].
  - At v2's walking height of 0.365 m, the camera is about 0.41 m up.
- **Geometry** [meas, pinhole, 120° horizontal]. If 120° is the diagonal, the horizontal field is about 113° and the
  pixel density about 15 % higher, so the numbers below are conservative.
  - At pitch 0, the ground enters the image 0.75 m ahead of the base: 0.57 m at −15° pitch, 0.44 m at −30°.
  - Image rows per 0.1 m window cell, straight ahead:

  | width | 0.8 m | 1.2 m | 1.5 m | 2.0 m | 2.5 m | 3.3 m |
  |---|---:|---:|---:|---:|---:|---:|
  | 256 | 13.6 | 4.0 | 2.2 | 1.1 | 0.6 | 0.3 |
  | 320 | 17.0 | 5.0 | 2.7 | 1.4 | 0.8 | 0.4 |
  | 512 | 27.3 | 7.9 | 4.4 | 2.2 | 1.3 | 0.7 |

- **Chosen: 320 × 180 at pitch 0.**
  - The slowdown corridor is 0–1.2 m ahead [yaml], where 320 gives about 5 rows per cell.
  - Farther cells are seen again as the robot approaches (at most 1 m/s, a frame every 0.2 s).
  - Beyond about 2 m the input is only a coarse early warning.
- **The view leaves gaps.** The window starts at x = −1.3 m [yaml], so cells under and behind the robot come from
  memory.

## 4. Outputs and integration (yaml `rgb_ice`; reference code `models/rgb_ice/project.py`)
- **Classes:** ground / visible ice / other, at 1/4 resolution.
- **Projection.** Each terrain-risk window point, at its ray-cast height, is projected into the image, with no
  flat-ground assumption. It counts as observed if it is in front of the camera, inside the image and not occluded
  (a ray test). Its P(ice) is read bilinearly.
- **Memory.** A world-fixed grid at 0.1 m keeps each cell's closest observation, or a fresher one after 2 s. Cells
  never seen count as 0, the same as hidden ice.
- **Input to the risk model.** It was trained on a 0/1 ice input [yaml], so it gets 1 where the memory exceeds a
  threshold. The threshold is picked on val: the maximum F1 at 0.75–1.2 m.
- **Rate:** 5 Hz, the risk update period [yaml].
- **Optional:** the Claude pilot's ice list, which today is privileged scene data [repo], could come from the same
  memory.

## 5. Model [meas: onnxruntime CPU, i9-14900HX]
TinySeg (`models/rgb_ice/model.py`) has a depthwise-separable encoder down to 1/16, a skip at 1/4 and a light head:
42 k parameters.

| input | MACs | 1 thread | 4 threads |
|---|---:|---:|---:|
| 256 × 144 | 20 M | 0.34 ms | 0.18 ms |
| 320 × 180 | 31 M | 0.59 ms | 0.27 ms |
| 512 × 288 | – | 1.23 ms | 0.45 ms |

- **Training.** About 409 images/s on 8 CPU threads at batch 32, so 20 000 frames × 30 epochs takes about 25 min.
  No cloud GPU is needed.
- **Comparison points.**
  - The world model takes 0.83 ms per step on Unity's CPU [repo].
  - Real-time segmentation precedent: Fast-SCNN, 68.0 % mIoU at 123.5 fps on Cityscapes [12].
- **ONNX ops:** Sub, Div, Conv (batch norm folded), Relu, Resize (sizes via Shape / Slice / Concat), Add, Softmax.
  Check them against the Inference Engine list [11]; the Unity parity test (§14.7) settles it.

## 6. Baselines and evaluation (`models/rgb_ice/evaluate.py`; decision rule in the experiment README)
**Baselines:**
- B0: no ice input (W6: 0.75–0.79);
- B1: the privileged flag, the upper bound (0.91);
- B2: an HSV colour box fitted on the training split.

**Offline:**
- pixel IoU;
- BEV F1 / AUROC by distance (0.75–1.2, 1.2–2.0, 2.0–3.3 m, and under / behind from memory), both "now" and from
  memory;
- agreement of the deployed slowdown decision with the privileged one;
- a held-out appearance split.

**Closed loop in Unity:** falls per 100 m on ice, for the none / privileged / RGB / colour arms (handoff §14.7).

## 7. Limits
- Visible ice only. Hidden ice and pits are invisible to RGB by design.
- Synthetic appearance: no claim about real ice. Visual friction estimates are noisy and best used as a relative or
  binary signal [5].
- Beyond about 2 m a cell is at most 1–2 image rows: a coarse warning.
- The runtime depends on the terrain-risk runner in Unity (handoff §12), which is not built yet.
- There is no Isaac cross-check.

## Sources
1. Margolis et al., *Learning to See Physical Properties with Active Sensing Motor Policies*, CoRL 2023 — https://arxiv.org/abs/2311.01405
2. Loquercio, Kumar, Malik, *Learning Visual Locomotion with Cross-Modal Supervision*, ICRA 2023 — https://arxiv.org/abs/2211.03785
3. Frey et al., *Fast Traversability Estimation for Wild Visual Navigation*, RSS 2023 — https://arxiv.org/abs/2305.08510
4. Brandão et al., *Material Recognition CNNs and Hierarchical Planning for Biped Robot Locomotion on Slippery Terrain*, Humanoids 2016 — https://arxiv.org/abs/1706.08685
5. Chen et al., *Identifying Terrain Physical Parameters from Vision*, RA-L 2024 — https://arxiv.org/abs/2408.16567
6. Prajapati et al., 2025 (RGB → friction, Go1) — https://arxiv.org/abs/2509.19105
7. Isaac Lab, tiled rendering — https://isaac-sim.github.io/IsaacLab/main/source/features/tiled_rendering.html
8. Tobin et al., *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*, IROS 2017 — https://arxiv.org/abs/1703.06907
9. Go2 launch coverage (front camera 720p, 120° FoV) — https://www.hackster.io/news/unitree-launches-next-generation-go2-quadrupedal-robot-platforms-starting-at-1-600-17fa0d4304c8
10. Borkman et al., *Unity Perception*, 2021 — https://arxiv.org/abs/2107.04259
11. Unity Inference Engine 2.6, supported operators — https://docs.unity3d.com/Packages/com.unity.ai.inference@2.6/manual/supported-operators.html
12. Poudel et al., *Fast-SCNN*, 2019 — https://arxiv.org/abs/1902.04502
