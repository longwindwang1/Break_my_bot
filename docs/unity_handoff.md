# Break My Bot — Unity handoff

For the Claude Code instance working on the **Unity side** on a separate machine. Training and export
run on a Linux machine (Isaac Lab); results reach you through this repo. Read `CLAUDE.md` too. This file
covers what you need for Unity. Last updated 2026-11-07.

Sync: `git clone https://github.com/longwindwang1/Break_my_bot.git` (branch `main`). Put the Unity project in
`unity/`; `.gitignore` already excludes Unity's Library/Temp/Obj/Build/Logs/UserSettings. Commit Unity work
to a branch or `main` only when the user asks, and `git pull` before starting: new ONNX models and
references arrive from the Linux machine.

## 1. Project in brief

10-week course project (Physical AI / world models / games). A human player builds obstacle levels and
disrupts a **Unitree Go2** robot dog in real time. The robot walks with an RL policy (trained in Isaac
Lab, exported to ONNX), and a learned world model predicts outcomes and flags physics changes
("surprisal") so the robot can adapt.

Pipeline: **Isaac Lab + PyTorch (train) → ONNX (export) → Unity + Inference Engine (play)**. Unity runs the
policy inside Unity physics, which also serves as our sim-to-sim transfer test (experiment 3).

Working rules that apply to you:
- You set up the Unity editor and scenes (terrain, model import, components, physics settings) through the Unity MCP server, and write C# scripts under `unity/Assets/Scripts`. If the MCP can't do something, tell the user exactly what to set up by hand.
- Ask before installing packages.
- `configs/robot_interface.yaml` is the single source of truth for obs ordering, action scaling, PD gains,
  dt and decimation. Unity C# must **read it** (or a generated copy), not hardcode values. If something in
  it looks wrong, report it. Don't change it on the Unity side: any change goes through the Isaac side and
  its parity tests (`export/test_parity.py`).

## 2. Status

| Milestone | State |
|---|---|
| W1–2 baseline | Done. Go2 PPO policies, flat and rough (v1) |
| W3 smoke test, Python side | Done. Interface yaml, ONNX export, parity tests (Isaac ↔ ONNX) all pass |
| W3 smoke test, Unity side | Done (2026-11-07). Flat, rough and v2 walk in Unity; §8 levels 1–4 pass. Results, model notes and open questions: `experiments/w3_unity/README.md` |
| Robust policy v2 | Trained (friction/ice, pushes, payload, hidden pits). `export/models/go2_v2.onnx` and reference `go2_v2.json` are in the repo; parity tests pass (see §9). Runs in Unity (`W3_Rough` scene) |
| W4–5 world model | Trained and exported: `export/models/go2_wm.onnx`, spec in the yaml `world_model`, Unity reference traces `go2_wm*.json`. See §11. Unity side done (2026-11-08): runner, surprisal + CUSUM in C#, ghost, Unity recalibration (`experiments/unity_wm/`) |
| Terrain-risk ("vision") model, phases 1–2 | Trained and exported: `export/models/go2_terrain_risk.onnx` (height + visible-ice input), spec in the yaml `terrain_risk`, reference windows `go2_terrain_risk.json`. See §12. Needs a ray-cast grid with an ice flag, the ONNX, a HUD heat map, the slowdown trigger (v2: total risk; v1: ice excess) and ice colliders (visible / hidden, §12.5) |
| W6–8 game | Unity (branch `unity-game`, merged into `main` 2026-12-09): Playground scene, disturbance tools, HUD, ghost, Isaac eval scenarios in Unity (`experiments/unity_eval/`), Claude pilot (`experiments/claude_pilot/`). Open: experiment 1, alarm → cautious gait |
| RGB visible-ice model (W9) | Round 1 trained on the §14.1–14.5 data (2026-12-12): `export/models/go2_rgb_ice.onnx`, yaml `rgb_ice.threshold`, results in `experiments/w9_rgb_ice/`. Next: round-2 data (§14.8), then the runtime and closed loop (§14.6–14.7, after §12) |
| W9–10 results | Later |

## 3. Your task: W3 Unity smoke test

Goal: **the v1 flat policy walks in Unity physics, driven by a velocity command, and the interface is
verified to match Isaac Lab.**

Definition of done:
1. The Go2 is imported into Unity from the official URDF as an ArticulationBody, with physics settings as in §7.
2. A C# runtime runs the controller exactly as specified in §5: obs builder, ONNX inference, action → target, DC motor torque.
3. Verification levels 1–3 in §8 pass. Level 4 (closed loop) walks stably on flat ground and follows keyboard/gamepad commands.
4. Results go in `experiments/w3_unity/README.md`: what was run, Unity and package versions, test results.

Start with the **flat** policy (48-dim obs, no height scan). The rough policy additionally needs the
height-scan raycasts (§5.6). Do it after flat works.

## 4. Files you need

| Path | What |
|---|---|
| `configs/robot_interface.yaml` | The interface contract (timing, joint order, default pose, action, actuator, obs layout, height scan, friction, commands, policy specs) |
| `export/models/go2_flat.onnx` | v1 flat policy. Input `obs` float[1,48], output `actions` float[1,12]. Opset 18. Ops: Gemm, Elu |
| `export/models/go2_rough.onnx` | v1 rough policy. Input `obs` float[1,235] |
| `export/models/go2_v2.onnx` | v2 robust policy (distilled student). Input `obs` float[1,1360], see §9 |
| `experiments/w3_reference/go2_flat.json`, `go2_rough.json`, `go2_v2.json` | Isaac Lab reference rollouts (500 policy steps = 10 s, command vx = 0.5). Every array is `{"shape": [...], "data": [...]}` flattened row-major, so it is JsonUtility-friendly. Floats round-trip exactly to float32 |
| `experiments/w3_reference/README.md` | Field-by-field description of the reference files |
| `export/test_parity.py` → `build_obs()` | **Reference implementation** of the observation builder (numpy). Port this logic to C# |
| `CLAUDE.md` | Project-wide context |

ONNX import: Unity **Inference Engine / Sentis** (package `com.unity.ai.inference`). Version 2.6+
officially supports opset ≤ 25. The 2.2/2.3 docs only list opset 7–15. If the import complains, ask the
user to re-export on the Linux machine with
`python export/export_onnx.py --run <log_dir> --variant flat --opset 15` (verified identical outputs).

## 5. The interface contract (summary; the yaml is authoritative)

### 5.1 Control loop timing
- Physics: `Time.fixedDeltaTime = 0.005` (200 Hz). Policy: every **4** physics steps (50 Hz, `policy_dt = 0.02`).
- Per policy step (same order as Isaac Lab):
  ```
  every 4th FixedUpdate (before applying torques):
      obs      = BuildObs(current state, command, last_action)   // state AFTER the previous 4 physics steps
      a        = policy(obs)                                     // raw output, 12 floats, no clipping
      q_target = default_joint_pos + 0.25 * a
      last_action = a
  every FixedUpdate:
      tau = DCMotor(q_target, q, qd)   // recomputed with the current q, qd every physics step
      apply tau as joint effort
  ```
- On reset: `last_action = 0`, joints at `default_joint_pos`, zero velocities, base 0.4 m above the ground.

### 5.2 Joint order (policy order) — **grouped by joint type, not by leg**
```
0 FL_hip   1 FR_hip   2 RL_hip   3 RR_hip
4 FL_thigh 5 FR_thigh 6 RL_thigh 7 RR_thigh
8 FL_calf  9 FR_calf 10 RL_calf 11 RR_calf      (names end in "_joint")
default_joint_pos = [0.1, -0.1, 0.1, -0.1,  0.8, 0.8, 1.0, 1.0,  -1.5, -1.5, -1.5, -1.5]   (rad)
```
Map Unity ArticulationBodies to this order **by joint name**, never by hierarchy order.

### 5.3 Action
`q_target = default_joint_pos + 0.25 * a`, held for all 4 physics steps.

### 5.4 Actuator: explicit DC motor (Isaac Lab `DCMotor`)
Compute the torque yourself every physics step and apply it as joint effort. Set the ArticulationBody
drive stiffness and damping to **0**: the PhysX drive must not add its own PD.
```
Kp = 25, Kd = 0.5, effort_limit = 23.5, saturation_effort = 23.5, velocity_limit = 30   (SI)
tau     = Kp * (q_target - q) - Kd * qd
v_e     = velocity_limit * (1 + effort_limit / saturation_effort)
qd_c    = clamp(qd, -v_e, v_e)
tau_max = min( saturation_effort * ( 1 - qd_c / velocity_limit),  effort_limit)
tau_min = max( saturation_effort * (-1 - qd_c / velocity_limit), -effort_limit)
tau     = clamp(tau, tau_min, tau_max)
```

### 5.5 Observation (no scaling; only the height scan is clipped)
Concatenated in this order. All vectors are in the **Isaac Lab base frame** (x forward, y left, z up). See §6.

| idx | term | dim | definition |
|---|---|---|---|
| 0–2 | base_lin_vel | 3 | base **COM** linear velocity, world → base frame |
| 3–5 | base_ang_vel | 3 | base angular velocity in the base frame |
| 6–8 | projected_gravity | 3 | `R_base^T * (0, 0, -1)`; upright = (0, 0, -1) |
| 9–11 | velocity_commands | 3 | (vx, vy, wz) command, base frame |
| 12–23 | joint_pos | 12 | `q - default_joint_pos` |
| 24–35 | joint_vel | 12 | `qd` |
| 36–47 | actions | 12 | **raw** policy output of the previous step (0 after reset) |
| 48–234 | height_scan | 187 | rough/v2 only, see §5.6 |

Command limits in training: vx, vy ∈ [-1, 1] m/s, wz ∈ [-1, 1] rad/s. In Unity, feed (vx, vy, wz)
directly from the input device. Heading mode was training-only.

### 5.6 Height scan (rough / v2 only)
- 17 × 11 = 187 rays on a grid of 1.6 m (x) × 1.0 m (y), resolution 0.1 m, centred on the base.
- Ray origins follow the base **position and yaw only**, ignoring roll and pitch. They start 20 m above the base and cast straight down (world −z), hitting the **terrain only**.
- Ray order "xy" (x fastest): ray k has ix = k % 17, iy = k / 17, offset (x, y) = (−0.8 + 0.1·ix, −0.5 + 0.1·iy) in the base yaw frame.
- Value: `clip(base_z − hit_z − 0.5, −1, 1)`. Here base_z is the base height itself, not including the +20 m.

### 5.7 Friction
Terrain friction 1.0, **combine mode Multiply**, so the effective contact friction equals the foot
friction. v1 used 0.8 static / 0.6 dynamic on all robot bodies. In Unity, use a PhysicMaterial with
Multiply friction combine on both robot and ground. "Ice" in the game = a low foot × ground product.

### 5.8 Timing of the first observation
In the reference rollouts, `obs[t]` is computed from the state recorded at index t, before action t is
applied. `last_action` in `obs[t]` = `actions[t-1]` (0 at t = 0).

## 6. Coordinate conventions (Isaac Lab ↔ Unity)
Isaac / URDF: right-handed, x forward, y left, z up. Unity: left-handed, x right, y up, z forward. The
Unity URDF importer maps ROS → Unity positions as `(x, y, z)_unity = (−y, z, x)_ros`.

Build the observation in Unity like this, then **verify every rule numerically** (§8, level 1):
- Polar vectors (linear velocity, gravity): `v_base = Quaternion.Inverse(baseRot) * v_world`, then
  `isaac = (v_base.z, −v_base.x, v_base.y)`.
- Axial vectors (angular velocity): the handedness flip adds a sign:
  `w_base = Quaternion.Inverse(baseRot) * w_world`, then `isaac = (−w_base.z, w_base.x, −w_base.y)`.
  Check: a robot yawing left (counter-clockwise seen from above) must give isaac wz > 0.
- Gravity: `g_world_unity = (0, −1, 0)` → base frame → polar rule. An upright robot gives (0, 0, −1).
- Joint angles: check that each Unity `jointPosition` has the same sign as the URDF joint. The importer's
  axis handling can flip it. Test: put the robot in `default_joint_pos` and compare with the Isaac pose
  (§8, level 1, using `body_link_pos_w`). Also check that positive applied effort increases `jointPosition`.
- Base velocity: use the COM velocity of the base body (ArticulationBody.velocity should be at the COM;
  if in doubt use the point velocity at `worldCenterOfMass`).

## 7. Robot model and physics settings
- **URDF**: the official Go2 URDF (unitree_ros, `robots/go2_description`). Isaac Lab simulates
  `go2.usd` from NVIDIA Nucleus, presumably converted from that URDF (not verified). The reference files include the
  physical model **as Isaac simulates it**: `body_names`, `body_mass`, `body_inertia`, `body_com_pose`,
  `joint_pos_limits`, `joint_vel_limits`, `joint_effort_limits`, `joint_armature`,
  `joint_friction_coeff`. Compare the imported URDF against these and report differences, especially
  masses, inertias and foot collision.
- Key numbers from the reference files (Isaac's simulated model):
  - Total mass 15.02 kg. base 6.921, each hip 0.678, thigh 1.152, calf 0.154, foot 0.040. `Head_upper` / `Head_lower` are 0.001 each.
  - 19 bodies in Isaac order: base, FL/FR_hip, Head_upper, RL/RR_hip, thighs, Head_lower, calves, feet.
  - Joint limits (rad): hip ±1.047, thigh [−1.571, 3.491], calf [−2.723, −0.838].
  - PhysX joint effort limit 1e9, so torque limiting happens **only** in the DC-motor code (§5.4). PhysX joint velocity limit 30.1 rad/s for hips and thighs, 15.7 rad/s for calves (`joint_vel_limits`), armature 0, joint friction 0.
  - Feet sit about 0.022 m above the ground in stance, so the foot collision sphere radius is about 0.022 m.
- ArticulationBody, floating base (root not immovable). Self-collision **off** (Isaac: disabled).
- Solver: Isaac uses 4 position iterations and 0 velocity iterations. Use 4 / 1 in Unity (minimum).
- No linear or angular damping on links. Joint friction 0. Drive stiffness and damping 0 (torques come from §5.4).
- Isaac `max_depenetration_velocity = 1.0`.
- Joint armature as in `joint_armature`, if Unity exposes it.

## 8. Verification protocol (do these in order)
Write these as Unity Edit Mode / Play Mode tests or a debug scene. Report max errors.

1. **Kinematics and conventions.** For a few frames t of `go2_flat.json`: set the base pose
   (`root_link_pos_w`, `root_link_quat_w` (w, x, y, z), converted to Unity) and the joint positions
   (`joint_pos`, policy order). Compare Unity link world positions with `body_link_pos_w` (by
   `body_names`). Tolerance about 1 mm. This catches joint sign and axis errors and URDF differences.
2. **ONNX parity.** Feed `obs[t]` for all 500 steps into the Unity model and compare with `actions[t]`.
   Tolerance 1e-4: Isaac ran the policy on a GPU, and CPU onnxruntime already matches it to < 1e-4.
3. **Observation builder.** From the recorded state at each step t (`root_link_quat_w`,
   `root_com_lin_vel_w`, `root_com_ang_vel_w`, `joint_pos`, `joint_vel`, `command`, previous `actions`),
   build the obs with your C# code, using the world-frame inputs **after converting them into Unity
   coordinates**, so the conversion code is exercised. Compare with `obs[t]`. Tolerance 1e-5. Python
   reproduces this to about 2e-7 (`test_obs_layout`).
4. **Closed loop.** Run in Unity physics with command vx = 0.5. The Isaac reference travels about 4.6 m in
   10 s at 0.47 m/s, and the flat policy's base sits low, at about 0.20 m (§10). Then keyboard/gamepad control.
   Trajectories will drift from the reference (different physics engine). That gap is experiment 3, not a bug.

## 9. Robust policy v2 (available)
Specified in `configs/robot_interface.yaml` under `policies.v2`.
- Model: `export/models/go2_v2.onnx`. Reference: `experiments/w3_reference/go2_v2.json`, recorded with foot μ = 1.0 on `random_rough`; it walks about 4.1 m in 10 s with the base about 0.37 m above the terrain.
- Training notes: `experiments/v2_teacher/` and `experiments/v2_student/`. Isaac Lab results per scenario: `experiments/v2_eval/`.
- Run the same verification levels as §8 with the v2 files. Level 2 now also checks the history buffer.
- Deployed network = distilled student. Input 1360 = the 235-dim obs above + a **proprio history** of 25
  steps × 45 dims (base_lin_vel, base_ang_vel, projected_gravity, joint_pos, joint_vel, actions; no command).
- History layout: term by term, each term block oldest → newest (current step last). After a reset —
  and when "clearing the adaptation history" after a surprisal alarm — **fill all 25 slots with the
  current frame** (not zeros).
- **Cautious gait** = clamp the command to |v| ≤ 0.3 m/s, |wz| ≤ 0.5 rad/s (no separate network).
- Trained with foot friction 0.05–1.25 (changing mid-episode), pushes, payload −1 to +3 kg, ±10 % motor
  gains, and pits where the height scan sometimes lies. Unity game mechanics like ice patches, pushes and
  breakable ice should stay within these ranges at first.

## 10. Known issues / notes
- **The v1 flat policy walks crouched** (base about 0.20 m vs about 0.40 m for rough). The stock flat config
  has no base-height reward. It still tracks commands. v2 adds a base-height reward.
- v1 rough requires the height scan. Without correct raycasts it will behave badly.
- base_lin_vel is not directly measurable on the real robot. That's fine in simulation.
- If anything in this file disagrees with `configs/robot_interface.yaml` or `export/test_parity.py`, those win. Tell the user so this file gets fixed.

## 11. World model (W4–5, available)
A learned dynamics monitor that runs next to the policy at 50 Hz and **never produces actions**.
- The dynamics part is trained on **normal physics only** (foot μ 0.6–1.25, no pushes), so ice, pushes and hidden pits stay surprising.
- The fall head was refit on the full randomization, ice and pushes included.
- At policy step t it predicts the next state s_{t+1}, the base displacement and the fall probability.
- At step t+1 the observed state is scored against that prediction (surprisal). A CUSUM over the scores raises an alarm on a physics change: ice, a push, or a hidden pit.
- Spec: `configs/robot_interface.yaml` → `world_model` (input layout, outputs, surprisal and CUSUM parameters).
- Training and evaluation notes: `experiments/w4_wm_data/`, `experiments/w4_wm_ensemble/`, `experiments/w5_surprisal/`.

| Path | What |
|---|---|
| `export/models/go2_wm.onnx` | Input `wm_in` [1, 471]. Outputs `state_mean`, `state_var` [1, 33]; `disp_mean`, `disp_var` [1, 4]; `fall_prob` [1, 3]; `disagreement` [1, 1]. Opset 18, about 17 MB. The 5 ensemble members are unrolled into Gemm chains; it also uses Sigmoid, Mul, Exp, Softplus, ReduceMean, Gather and Concat |
| `experiments/w3_reference/go2_wm.json` | Every step of the v2 reference rollout (`go2_v2.json`): `wm_in`, all six outputs, `z`, `S`, `x`, `scored`, `spike`, `g`, `alarm`. Clean rollout: no alarm |
| `experiments/w3_reference/go2_wm_mudrop.json` (+ `go2_v2_mudrop.json`) | Same format; the foot friction drops to 0.05 at `friction_drop.at_step` |

### 11.1 Input `wm_in` (471 = 270 + 12 + 187 + 2)
1. **History (270).** The world model's **own** buffer of 6 frames: the current frame and the 5 before it.
   - A frame is the 45-d proprioception: `base_lin_vel`, `base_ang_vel`, `projected_gravity`, `joint_pos`, `joint_vel`, `actions` (the previous action), with the definitions in §5.5.
   - Flatten term by term, each term oldest → newest, exactly like the v2 `proprio_history` (§9) but with 6 frames.
   - On an episode reset, fill all 6 slots with the first frame.
   - **Do not clear it on a surprisal alarm.** Only the policy's adaptation history is cleared on an alarm. Clearing this buffer too would feed the model copied frames mid-stride and trigger the next alarm.
   - Keep this buffer for v1 too (v1 has no history of its own).
2. **Action (12).** a_t, the raw output the policy just produced for this step.
3. **Height scan (187).** The height-scan term of this step (§5.6).
4. **Policy one-hot (2).** `[v1, v2]`, in the order of `world_model.policies`. Only the fall head reads it.

### 11.2 Per policy step
```
obs_t  = BuildObs(...)                 // as now
a_t    = policy(obs_t)
if step_in_episode > 0: score(s_t)     // s_t = first 33 dims of the current frame (state_terms)
wm_buffer.push(frame_t)                // after a reset: fill all 6 slots
pred   = world_model(wm_in(wm_buffer, a_t, scan_t, onehot))   // keep state_mean, state_var for the next step
```
Scoring s_{t+1} against the prediction from step t (`world_model.surprisal` in the yaml):
```
z_d = ((s_d - state_mean_d) / sqrt(state_var_d + var_floor_d) - z_bias_d) / z_scale_d
S   = sum_d weights_d * 0.5 * (min(z_d^2, clip_z2) - 1)                       // statistic "norm"
      (statistic "nll": 0.5 * (min(z_d^2, clip_z2) + log(2 pi (state_var_d + var_floor_d))) instead)
x     = (S - m0) / s0                  // m0, s0, k, h, spike_z: per_policy.<policy>
g     = max(0, g + x - k)
spike = max over d in spike_dims of |z_d| > spike_z      // spike_dims = base_lin_vel x, y: pushes
if g > h or spike: ALARM, g = 0
```
- g = 0 on every episode reset.
- Nothing is scored while the episode step is below `warmup_steps`.
- On an alarm (W6–8):
  - clear the **policy's** adaptation history (§9) by filling it with the current frame;
  - switch to the cautious gait;
  - leave the world-model buffer alone.

### 11.3 Verification (same idea as §8)
1. **ONNX.** Feed `go2_wm.json`'s `wm_in` rows and compare all six outputs.
   - Tolerance: `state_mean` and `disp_mean` 1e-4 absolute; the variance outputs and `disagreement` 1e-3 relative.
2. **Input builder.** Build `wm_in` from the `go2_v2.json` reference state with your C# code. Compare with `go2_wm.json` `wm_in` (1e-5).
3. **Surprisal and CUSUM.** From the stored states and outputs, compute `z`, `S`, `x`, `spike`, `g` and `alarm` and compare (1e-5; `spike` and `alarm` exactly).
   - `go2_wm.json` must stay alarm-free.
   - `go2_wm_mudrop.json` shows what the Isaac model does after the friction drop.
4. **Closed loop in Unity**, with the recalibration below.

### 11.4 Recalibration in Unity (expected to be necessary)
- **Why.** The thresholds were set on Isaac Lab data for one false alarm per `target_arl_steps` steps (10 min) of clean walking. Unity's physics differs: W3 measured a 15–18 % longer gait period. So in Unity the residuals are larger and shaped differently per dim, and the Isaac thresholds will raise false alarms.
- **Procedure.** Calibrate on clean walking in Unity: varied commands, flat and rough ground, μ ≥ 0.6, no pushes.
  1. Log z_d over at least 20 min of simulated walking. Headless stepping can run faster than real time.
  2. Set `z_bias_d` = median(z_d) and `z_scale_d` = 1.4826 · MAD(z_d).
  3. Recompute m0 and s0 of S with the corrected z. Keep k.
  4. Set `spike_z` to the 1 − 1/(2 · `target_arl_steps`) quantile of the spike statistic.
  5. Choose h as the smallest value with at most 1 alarm (CUSUM or spike) per `target_arl_steps` scored steps on that log. To be credible this needs at least 2 × `target_arl_steps` scored steps.
- **Where to store it.** Write the values to `experiments/w3_unity/wm_calibration_unity.json`, which the runtime prefers over the yaml values. Do not edit the yaml. Report the per-dim bias and scale: they are data for experiment 3.


## 12. Terrain-risk ("vision") model (W6 phases 1 and 2, available)
**What it predicts.** From terrain height and visible ice, the probability that the robot falls within 0.5 s or 1 s if its base were at a given cell, facing along the grid's x axis, under the current command and policy.
- It warns *before* the robot gets there. This complements the world model (§11), which notices a problem only after the fact.
- "Vision" here means height from vertical ray casts, not a camera image, so Unity and Isaac see the same numbers.
- Spec: `configs/robot_interface.yaml` → `terrain_risk`. Results: `experiments/w6_terrain_risk/README.md` (phase 1, height) and `experiments/w6_ice_risk/README.md` (phase 2, ice).

**Results in Isaac Lab (unseen terrain).**
- **v2.** Slowing down where the model sees risk ahead cut falls per 100 m by:
  - 36–46 % on terrain without ice (phase-1 model);
  - 32–33 % on terrain with ice.

  It cost 14–24 % of speed. Random slowdown with the same cautious time did not help.
- **v1.** It falls more when slowed near geometry, but less when slowed before visible ice: −32 % ice falls per 100 m and −16 % falls overall. It therefore triggers only on the risk that visible ice adds (§12.2).

| Path | What |
|---|---|
| `export/models/go2_terrain_risk.onnx` | Inputs `height` [1, 1, H, W], `ice` [1, 1, H, W] (H, W dynamic) and `cond` [1, 5] = (vx, vy, wz, policy_v1, policy_v2). Output `risk` [1, 2, H − 16, W − 16], probabilities for 25 and 50 steps. Ops: Conv (dilations 1, 1, 2, 4, no padding), MatMul, Add, Unsqueeze, Relu, Mul, Sigmoid |
| `experiments/w3_reference/go2_terrain_risk.json` | 8 windows cut from Isaac terrain with ice (4 of them show ice). Fields: `height` [37][47], `ice` [37][47], `cond`, `risk` [2][21][31], `risk_no_ice` (same window, ice all 0), `corridor_mask` [21][31], `risk_ahead`, `risk_ahead_ice_excess`, `trigger`, `threshold`, `slow_down` |

### 12.1 Egocentric window (yaml `terrain_risk.window`)
- 47 × 37 vertical ray casts, as for the height scan (§5.6): the origin follows the base position and yaw, roll and pitch are ignored, and rays hit the terrain only.
- Point (i, j) sits at (x0 + 0.1·i, y0 + 0.1·j) in the base yaw frame (Isaac axes: x forward, y left), with x0 = −1.3 and y0 = −1.8. It goes into `height[0, 0, j, i]`.
- The value is the hit z in metres. Any constant offset is fine; subtract the centre height first for float precision.
- `ice[0, 0, j, i]` comes from the same ray: 1.0 if the hit collider is **visible** ice, otherwise 0.0. Hidden ice and ground give 0. With `ice` all zero, the model behaves as a height-only model.
- Output cell (i, j) is centred at (x0 + 0.1·(i + 8), y0 + 0.1·(j + 8)). The 31 × 21 output covers x ∈ [−0.5, 2.5] m and y ∈ [−1, 1] m ahead of the robot.
- For the HUD, convert these Isaac-frame cell centres with `IsaacFrame`.
- Cost: about 33M multiply-adds per window, a few milliseconds on CPU. Run it at the update period (0.2 s) with `Schedule`, not inside FixedUpdate.

### 12.2 Slowdown trigger (yaml `terrain_risk.slowdown`)
Every 0.2 s:
1. Compute the policy's trigger value per output cell from risk channel 0. The kind is set per policy in `trigger.<policy>`:
   - `total` (v2): the risk with the real `ice` input;
   - `ice_excess` (v1): that risk minus the risk with `ice` all zero. This needs a second ONNX run.
2. Take the max over the output cells whose centres lie within 0.2 m of the segment from the base along the (vx, vy) command, from 0 to 1.2 m ahead, floored at 0. If |(vx, vy)| ≤ 0.1, use the cells within 0.4 m of the base instead.
3. If the max exceeds `threshold.<policy>`, apply the cautious gait for 1 s. The cautious gait scales |(vx, vy)| down to 0.3 m/s and clamps |wz| to 0.5 (`policies.v2.cautious_gait`).
4. Use the player's original command for the risk, never the slowed one; otherwise the trigger oscillates.

The window only looks forward, so the trigger is valid for vx ≥ 0.3, |vy| ≤ 0.2 and |wz| ≤ 0.5. This rule and the surprisal alarm (§11) both lead to the cautious gait. Either can trigger it.

### 12.3 Whole-level danger map
Run the same ONNX on a larger height grid, for example the level at 0.1 m (H and W are dynamic). Output cell (i, j) is the risk of the input cell (i + 8, j + 8) for heading +x.
- For other headings, rotate the grid. A useful summary is the max over 4–8 headings.
- Compute it when the level loads or changes, not every frame.

### 12.4 Verification
1. **ONNX.** Feed each reference window's `height`, `ice` and `cond` and compare `risk`. Then feed the same window with `ice` all zero and compare `risk_no_ice`. Tolerance 1e-5.
2. **Corridor and trigger.** From `cond[0:2]`, rebuild `corridor_mask`, then `risk_ahead`, `risk_ahead_ice_excess` and `slow_down`. All must match exactly.
3. **Ray grid.** In a Unity scene with known geometry (for example a single 0.15 m step), check that the ray grid lands at the documented positions and order.

The thresholds were set on Isaac Lab terrain. Player-built levels and Unity's slower gait are a distribution shift, so watch how often the trigger fires in Unity. If it fires far more than about 20–45 % of walking time, report it.

### 12.5 Ice (phase 2; yaml `terrain_risk.ice`)
**Physics.** Ice is flush with the ground and changes only friction.
- Build it as colliders whose top surface is level with the ground around it.
- Use a PhysicMaterial with static = dynamic friction 0.1 and frictionCombine **Multiply**. The effective contact friction is then foot friction × 0.1.
- Isaac Lab emulates the same thing per foot: a foot over an ice cell gets its friction × 0.1.

**Visible and hidden ice.** The two are physically identical.
- **Visible ice** is drawn as ice (for example a ProBuilder block with an ice material). Tag or layer it so the ray grid can tell, and set `ice = 1` there.
- **Hidden ice** is drawn like the ground around it, and `ice` stays 0. The vision model is blind to it by design. The world model's surprisal (§11) is what notices it: it fired within 1 s before about 45 % of hidden-ice falls in Isaac, against 11 % before other falls.

**HUD.** For v1, visible ice clearly raises the predicted risk (about 8 ×). For v2 it raises it only 2–4 ×, because v2 handles ice well (it survives μ 0.1 90 % of the time), and the heat map barely changes.

**Whole-level map** (§12.3): feed the level's ice grid together with the height grid.

## 13. Experiment 1: closed loop, surprisal alarm → response (Unity side)
Experiment 1 asks whether answering a world-model alarm reduces falls after a physics change, and whether the gain
comes from the alarm's timing or only from walking slower. The Isaac side and the protocol are in
`experiments/w8_closed_loop/README.md` (harness `isaac/eval_risk_slowdown.py`, summary `isaac/closed_loop_summary.py`).
**Unity is where v2 can gain:** at μ 0.1 the always-cautious gait raised v2's survival from 73.4 % to 89.1 % in Unity
(`experiments/unity_eval`), but not in Isaac (90.4 % → 88.9 %).

### 13.1 `AlarmResponse` (runtime)
A command filter inside `Go2Controller.PolicyStep`, the only place the command is decided:
`Command = response.Filter(CommandOverride ?? commandSource.Command)`. Do not add a second writer of `CommandOverride`.
It listens to the controller's own monitor alarms. Modes:

| mode | on an alarm at policy step t (acts from step t+1, the current order: the monitor runs after the policy) |
|---|---|
| `off` | nothing |
| `hold` | cautious until step t + hold_s / policy_dt; a later alarm extends it. Default hold_s = 2 s (the pilot guard's `GuardHoldSeconds`) |
| `latch` | a CUSUM alarm: cautious until the next robot reset; a spike-only alarm (a push): as `hold` |
| `reset` | v2 only: `ObservationBuilder.Reset()` (the next Build refills the 25-frame history with that frame, as at an episode start). No cautious gait. Do **not** reset the world model's own buffer (yaml: it is not cleared on an alarm) |

- Cautious gait = `policies.v2.cautious_gait`: |(vx, vy)| scaled down to `max_lin_vel`, |wz| clamped to `max_ang_vel`
  (what `PilotDrive.Cautious` does). A robot reset clears hold and latch.
- `ClaudePilot`'s guard becomes a user of it (mode `hold`, `GuardHoldSeconds`) instead of capping the command itself.
- HUD: an AUTO-CAUTION toggle (off / hold) for the player, and the state on the WORLD MODEL card (for example
  "CAUTIOUS 1.4 s"). The yaml gets `world_model.alarm_response` only after experiment 1 picks a rule; until then the
  defaults above apply.

### 13.2 Evaluation: `BMB/Eval/Experiment 1 (closed loop)`
Background job like `BMB/Eval/Run Isaac scenarios`, in `HeadlessWorld`, with `UnityEval`'s randomization (payload,
COM, gains, PGS). Same protocol as Isaac:
- **Terrain:** flat + random rough only. On stairs, boxes and pits normal walking alarms as often as ice in Unity
  (`experiments/unity_wm`, finding 4), which would mix terrain false alarms into the comparison.
- **Robots:** per policy (v1, v2) and event (`none`, `mu_0.1`, `mu_0.05` on all feet, `push_1.0` = +1.0 m/s in a random
  horizontal direction, added to the base velocity): 128 robots, more if time allows (128 gives about ±3.5 points per
  seed at 80 % survival). Rollout seeds 0, 1, 2.
- **Episode:** 1000 policy steps (20 s); the event right before step 250 (5 s). One command per episode: vx U(0.3, 1.0),
  vy U(−0.2, 0.2) m/s, heading mode with |wz| ≤ 0.5 rad/s. A fall ends the robot's window (reset it or park it).
- **Pairing:** robot e gets the same tile, spawn, payload, gains, command and push direction in every arm of a seed
  (seed the per-robot draws by (seed, e), as `UnityEval` pairs v1 and v2).
- **Thresholds:** the Unity calibration (`experiments/w3_unity/wm_calibration_unity.json`), as the game uses.
- **Arms** (required first, then optional):

  | arm | response | world model |
  |---|---|---|
  | `none` | off | runs (shadow: alarms recorded, not acted on) |
  | `always` | cautious from step 0 | not needed |
  | `oracle-latch` | cautious from step 251 for μ events to the window's end; for pushes 2 s from step 251 | not needed |
  | `surprisal-hold` | `hold`, 2 s | acts |
  | `yoked-hold` | `hold`, 2 s, on a replayed alarm train: the `surprisal-hold` alarms of the same seed, permuted within each (event, policy) group — a random order of the group, each robot taking its successor's train | runs (shadow) |
  | optional: `surprisal-latch`, `surprisal-reset` (v2) | `latch` / `reset` | acts |

- **Output:** `experiments/w8_closed_loop/unity/runs/<run_id>/` with
  - `per_env.csv`: one row per robot, the columns of the `isaac/closed_loop_summary.py` docstring. `engine` is `unity`,
    `terrain` is `unity_flat_rough`, `mode` / `response` / `hold_s` / `latency` as in the arms above. For example
    `surprisal`, `hold`, 2, 1; `none` has empty response fields; the oracle is mode `oracle`, response `latch`.
  - `alarms.csv`: `run_id, env, step, kind`, with kind `cusum` or `spike`, for every monitor alarm.
  - `args.json`: `{"steps": 1000, "event_step": 250}`.
- **Summary:** on the Linux machine after a pull, run `python isaac/closed_loop_summary.py experiments/w8_closed_loop/unity`.
- **Time:** measure one arm first. World-model inference is about 0.83 ms per robot-step on CPU, so a 1024-robot arm
  spends about 14 min in it. Skip the model in `always` and `oracle-latch`.

## 14. RGB visible-ice model (W9, Unity side)
A small segmentation net reads the front camera and produces terrain-risk's `ice` input (§12.1), which today comes
from the level's privileged ice map.
- **Why.** In Isaac the ice input lifts the fall AUROC on visible ice from 0.75–0.79 to 0.91, and v1's ice-triggered
  slowdown cut its ice falls by 32 %.
- **What exists.** The design and sources are in `docs/rgb_model_design.md`, the spec is the yaml `rgb_ice`, and the
  Linux side is done:
  - `models/rgb_ice/`: camera model, projection, memory, data reader, training, evaluation, a synthetic smoke renderer;
  - `export/export_rgb_onnx.py`, `export/test_rgb_parity.py`.
- **Why Unity.** Images must come from Unity, the renderer the game uses. Isaac's ice is only per-foot friction, with
  no look at all.
- **Order.** Do §14.1–14.5 first: they produce the training data, and the Linux machine trains on it on CPU in about
  30 min. §14.6–14.7 need §12's terrain-risk runner.

### 14.1 Visible and hidden ice in `FrictionZones`
**Today:**
- `FrictionZones` has one μ grid at 0.1 m, and no notion of visible or hidden ice.
- The only visual is the debug overlay. Its colour encodes μ (`MuColour`), it uses Sprites/Default and it is on the
  Default layer. So a colour lookup recovers μ exactly, and a camera would learn nothing.

**Add:**
- **Per-cell kind.** A byte grid parallel to the μ grid: 0 none, 1 visible ice, 2 hidden ice.
  - Painting with μ < `PilotToolbox.IceMu` (0.5) sets 1, or 2 with a "hidden" flag. The friction tool gets a HIDDEN
    toggle. Other μ values set 0.
  - Add a `KindAt(world)` accessor. `MuAt` and `FootFrictionDriver` do not change: the physics is the same for both
    kinds.
- **Visible ice looks like ice.** Draw a mesh with an ice material (§14.2) on a new layer `IceVisual` (free layers: 3,
  6, 7, 11+), flush with the ground (a few mm above it, like the overlay). Hidden ice is not drawn.
- **The debug overlay** moves to a new layer `DebugOverlay`. The player's camera can show it (HUD toggle); the RGB
  camera never renders it.
- This is also what §12.5 needs: the ray grid's ice flag is `KindAt(hit) == 1`.

### 14.2 Appearance randomization (`AppearanceRandomizer`, data generator only)
Everything is procedural (no external assets) and drawn from the frame's seed.
- **Ground.** Texture families: checker (cell size, two colours), value noise, tiles / stripes, speckle (gravel), with a
  random tint and smoothness 0–0.4.
- **Visible ice.** URP Lit material:
  - base colour from light blue to white to grey;
  - alpha 0.4–0.9, smoothness 0.7–0.98;
  - normal-map noise strength, optional frost speckle;
  - each patch varies.
- **Light.** One directional light: elevation 20–80°, any azimuth, intensity 0.6–1.5, 4000–7500 K. Ambient 0.2–0.6,
  shadows on.
- **Distractors.** These are not ice and are labelled ground:
  - blue or white painted ground patches (rough);
  - glossy dry patches (ground colour, smoothness 0.8+).
- **Held-out families.** `test_appearance` uses texture families and a light range that the other splits never use.
  Write each frame's family id into `appearance`.

### 14.3 RGB camera (`RgbCamera`)
- **Mount.** A Camera on the Go2's existing `front_camera` child, with identity local rotation, so it looks along the
  base forward axis. That transform is the URDF `front_camera` link, at base + (0.327, 0, 0.043) m.
- **Settings.**
  - `fieldOfView` is **88.51°**: Unity's is vertical, from yaml `hfov_deg` 120 and 320 × 180.
  - near = `near_m`, far 50 m.
  - RenderTexture 320 × 180 (sRGB).
  - Culling mask: everything except `DebugOverlay` and UI. Keep the Robot layer: the real camera also sees legs and
    other robots.
- **Rendering.**
  - `camera.enabled = false`; call `Render()` when a frame is due (rate_hz).
  - Read back with `AsyncGPUReadback` at runtime. Synchronous `ReadPixels` is fine in the generator.
  - **Row 0 must be the top of the image** (yaml): Unity textures start at the bottom, so flip before writing the PNG
    or building the tensor.
  - Pixel values are the displayed sRGB values: 0–255 in the PNG, /255 for the ONNX. The same values are used in
    training and at runtime.
- **Pose.** Written in the Isaac frame (`IsaacFrame`). The camera frame is x along the optical axis, y left, z up, as
  yaml `rgb_ice.camera`.

### 14.4 Labels and window fields (ray casts)
- **Label of pixel (c, r).**
  - Cast a ray from `ViewportPointToRay(((c + 0.5) / W, 1 − (r + 0.5) / H, 0))` — note the row flip — with
    `RaycastCommand` in batches. Layers: Terrain and obstacles; not Robot, ScanOnly, `IceVisual` or `DebugOverlay`.
  - Ground hit: 1 if `KindAt(hit) == 1`, else 0, so hidden ice is 0.
  - Any other collider: 2.
  - No hit within 50 m: 2.
  - Covers (hidden pits, breakable ice) are not used in RGB data levels. If any are present, they are 2.
- **Walking frames** also record the window at the base pose (§12.1):
  - `height`: the 47 × 37 world z of the vertical terrain rays;
  - `ice`: `KindAt` at each hit (0 / 1 / 2);
  - `occluded`: for each window point, a ray from the camera position to the point (Terrain and obstacles, not
    Robot); occluded if it hits closer than range − (0.05 + 0.02 · range) m (yaml `rgb_ice.projection`).

### 14.5 Data generator: `BMB/RGB/Generate dataset`
- **Scene.** `BMB/Build RGB data scene`: an ordinary scene, because rendering a `HeadlessWorld` preview scene has never
  been checked. It holds:
  - a LevelGround 60 × 60 m with a real material;
  - FrictionZones, a directional light, the randomizer;
  - Go2 robots with `RgbCamera`.

  The robots are `ExternallyStepped`, stepped by a background job like `UnityEval` (cancellable, progress bar).
- **Levels.** IsaacTiles, 8 m tiles of every sub-terrain, difficulty U(0, 1).
  - Ice as `isaac/ice.py` `IceSpec`:
    - per tile, no ice with probability 0.2, else Poisson(6) rectangles;
    - side U(0.4, 2.5) m, rotation U(0, π);
    - μ = `terrain_risk.ice.friction` (0.1);
    - hidden with the split's fraction; visible wins where they overlap.
  - Distractors: Poisson(1.5) per tile.
  - A new level and appearance every few hundred frames.
- **(a) Posed frames.** No physics.
  - Base pose per yaml `rgb_ice.posed_frames`: policy alternating; height above the terrain directly below (one
    vertical ray); roll and pitch from the quantiles; yaw uniform.
  - Camera = base pose × mount (a camera-only rig is fine: the robot is outside the view).
- **(b) Walking episodes.** v1 and v2 walk with one command per episode, as §13.2: vx U(0.3, 1.0), vy U(−0.2, 0.2),
  |wz| ≤ 0.5.
  - 15 s each, a frame every 1 / rate_hz s.
  - A fall ends the episode.
  - Write `base`, `cmd`, `policy`, `episode`, `t_s` and `window`.
- **Splits:**

  | split | posed frames | walking episodes (15 s = 75 frames) | hidden ice | appearance |
  |---|---:|---:|---:|---|
  | `train` | 20 000 | 40 | 0 | training families |
  | `val` | 2 000 | 30 | 0 | training families |
  | `test` | 1 000 | 120 | 0.5 | training families, new levels |
  | `test_appearance` | 1 000 | 120 | 0.5 | held-out families |

  This is about 45 000 frames, roughly 4–6 GB of PNG.
- **Format.** The `models/rgb_ice/data.py` docstring defines it: `manifest.json`, `frames.jsonl`, `rgb/`, `label/`.
  - Write to `logs/rgb_data/<split>/` (gitignored) and copy it to the Linux machine (shared drive or scp, not git).
  - Seeds: every draw comes from (split seed, frame index). The manifest records the seed, git hash, yaml sha256 and
    the families.
- **Check before the full run.** Generate about 100 frames and send them over. On Linux,
  `python -m models.rgb_ice.evaluate`'s reader and `test_labels_agree_with_projection`-style checks confirm the
  conventions.

### 14.6 Runtime (after §12's terrain-risk runner)
- **`RgbIceSensor` on the Go2.**
  - Every 1 / rate_hz s: render, read back, and run `go2_rgb_ice` on a CPU worker. Input [1, 3, 180, 320] = pixel /
    255, row 0 at the top.
  - `probs[0, 1]` is the 45 × 80 P(visible ice) map.
- **Projection.** Project the 47 × 37 window points (heights from §12.1's rays) and apply the view and occlusion tests
  (§14.4). Read P bilinearly with the yaml's half-pixel rule.
- **`IceMemoryMap`.** A `Dictionary<(int, int), cell>` with the rules of yaml `rgb_ice.memory`:
  - points are processed in window order (row j, then i);
  - it resets with the robot.
- **Ice source** for the terrain-risk input:
  - `Privileged`: `KindAt == 1` at the ray hit;
  - `Rgb`: memory P > `rgb_ice.threshold`;
  - `Off`.

  This is a HUD toggle. Optionally, add a small camera inset with the probability overlay.
- **Pilot (optional).** `PilotToolbox`'s ice list can come from the memory map instead of `FrictionZones.SamplePatches`,
  so it stops being privileged.

### 14.7 Verification and evaluation
- **Parity (EditMode)** against `experiments/w3_reference/go2_rgb_ice.json`, written by
  `export/export_rgb_onnx.py --reference_split`:
  - ONNX `probs` within 1e-5;
  - `observed` exact; `p_observed` and `range` within 1e-5;
  - `memory_p` and `ice_channel` exact after each of the consecutive frames.
- **Camera convention.** Put a small red quad at a known world point. It must appear at the pixel that
  `models/rgb_ice/camera.py` predicts (±1 px), upright in the PNG, and the label ray of that pixel must hit it.
- **Closed loop: `BMB/Eval/RGB ice`** (after §12 and §14.6).
  - v1 and v2 on ice levels like `ice_test` (half of the ice hidden), with the held-out appearance families.
  - Arms: `none`, `privileged`, `rgb`, and `colour` (the HSV box from `experiments/w9_rgb_ice/results.json`).
  - 1000 steps, one command per episode, pairing as in §13.2.
  - Output as §13.2's `per_env.csv`, with `mode` = arm, `terrain` = `unity_ice`, and the
    `falls_ice_none / visible / hidden` columns: the ice kind under any foot in the second before the fall.

### 14.8 Round 2 data (written 2026-12-12, after round 1)
**Why.** Round 1 is described in `experiments/w9_rgb_ice/README.md`, Results.
- It passes the offline primary rule.
- On held-out appearances it fires on 12 % of ground points, so it slows 34 % of the time where the privileged flag
  slows 19 %.
- The sample sheets (`experiments/w9_rgb_ice/samples_*.png`) show four failure modes:
  - dark, shadowed ground read as ice;
  - pale sand or whitish ground strips read as ice;
  - some "visible" ice nearly invisible under strong light;
  - narrow walking coverage. Train had 32 walking episodes in 2 families (tiles, speckle), and val's walking frames
    were all `tiles`.

**Generator changes.** They apply to every round-2 split. Round 1's `test` and `test_appearance` stay as they are and
are not regenerated.
1. **Light** (`AppearanceRandomizer`):
   - elevation 5–80°, with 30 % of levels at 5–20° (long shadows);
   - intensity 0.25–1.5, with 30 % of levels ≤ 0.5;
   - colour temperature 2700–9000 K;
   - ambient 0.05–0.6.

   Write the frame's light into `frames.jsonl` as
   `"light": {"elevation_deg", "azimuth_deg", "intensity", "kelvin", "ambient"}`.
2. **Hard negatives.** These are labelled ground. Use Poisson(3) per tile instead of 1.5:
   - **pale matte patches** in the colours of ice without its gloss: sand, white, light grey, pale blue (luminance
     0.6–0.95, smoothness ≤ 0.3);
   - **dark glossy patches** that look wet: luminance 0.05–0.3, smoothness ≥ 0.8;
   - the round-1 distractors (blue or white paint, glossy dry ground), kept;
   - in 20 % of tiles, a ground tint drawn from the ice colour range (light blue to white to grey).
3. **Visible ice must be visible.**
   - The ice colour after alpha blending must differ from the ground tint under it by ΔE (CIELAB) ≥ 12. Redraw the
     patch's material until it does.
   - Write per frame `"ice_contrast"`: the mean |ΔRGB| (0–255, mean over channels) between ice-labelled pixels and
     ground-labelled pixels within 3 px of them; −1 if the frame has no ice pixels.
4. **Walking coverage.**
   - Every training family gets the same number of episodes, one family per episode (a new level and appearance for
     each episode), and the policy alternates v1 / v2.
   - A fall ends an episode. Keep going until each family has its count.
5. **Families.**
   - Training families are unchanged: checker, noise, speckle, tiles.
   - Round 1's held-out families (cells, stripes, and its "+light" range) stay out of round-2 training.
   - **Two new held-out families**, used only by `r2_test_appearance2`: `hex` (hexagonal pavers with grout lines) and
     `planks` (board-like stripes with grain noise). Both are procedural, like the others.
   - Nobody looks at `r2_test_appearance2` images before the Linux evaluation has run. Linux will only run
     `check_data` (numbers) on it first.

**Splits.** Write each to `logs/rgb_data/r2_<split>/`, in the same format as round 1 plus `light` and `ice_contrast`.

| split | seed | posed frames | walking episodes (15 s, 75 frames) | hidden ice | appearance | light |
|---|---:|---:|---:|---:|---|---|
| `r2_train` | 21 | 20 000 | 200 (50 per family) | 0 | training families | round-2 range |
| `r2_val` | 22 | 2 000 | 40 (10 per family) | 0 | training families | round-2 range |
| `r2_test_dim` | 23 | 0 | 60 (15 per family) | 0.5 | training families | only the dim tail: elevation 5–20° or intensity ≤ 0.5 |
| `r2_test_appearance2` | 24 | 1 000 | 120 (60 per family) | 0.5 | `hex`, `planks` | round-2 range |
| `r2_check` | 25 | 60 | 4 (one per family) | 0.5 | training families | round-2 range |

- That is about 55 000 frames, roughly 2.5 GB zipped.
- Zip all five together. `r2_check` is a quick look at the new fields; there is no need to wait for Linux before the
  full run, since round 1 already confirmed the conventions.
- Push the §14 generator code (round 1's commit 65eaaa4) and these changes to `unity-game`. The manifests record the
  commit.
- §14.7's closed loop (`BMB/Eval/RGB ice`) then uses the round-2 held-out families (`hex`, `planks`), whichever model
  wins round 2.
