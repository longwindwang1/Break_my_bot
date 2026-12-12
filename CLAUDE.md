# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

# Break My Bot

Course project (Physical AI / world models / games), 10 weeks.
A human player builds obstacle levels and disrupts a Unitree Go2 robot dog in real time;
the robot uses a learned world model to predict outcomes, detect physics changes (surprisal),
and adapt online.

## Current status
- Phase: W9–10 results (report, demo video); RGB ice model trained, its Unity runtime + closed loop open   <!-- update at the start of every phase -->
- Last milestone done: W6–8 game + experiment 1, both engines (2026-12-11). Earlier: W4–5 world model, Isaac side (2026-11-07).
  - **Model.** `export/models/go2_wm.onnx`: 5-member Gaussian MLP ensemble. Its dynamics are trained on normal physics only, so
    ice and pushes stay surprising; its fall head is refit on the full randomization.
  - **Spec.** `world_model` in the yaml: input layout, outputs, surprisal and CUSUM parameters.
  - **Unity traces.** `experiments/w3_reference/go2_wm*.json`.
  - **Results** (`experiments/w5_surprisal/`), at 1 false alarm per 10 min of clean walking:
    - pushes are detected in the same step (97–100 %);
    - all-feet μ → 0.05 / 0.1 is detected within 2 s at 96 % / 81–90 %;
    - single-foot ice is weak (21–48 %);
    - fall prediction AUROC is 0.97–0.999, against 0.90–0.95 for a tilt baseline.
  - **Ablation.** A dynamics model trained with ice in its data barely notices ice (0.5–17 %).
  - **Unity side done** (`experiments/unity_wm/`, below). Closed loop: experiment 1, below (done 2026-12-11).
- Also done: terrain-risk ("vision") model, phases 1–2 (2026-11-08).
  - **Model.** `export/models/go2_terrain_risk.onnx`, spec `terrain_risk` in the yaml. Inputs are ray-cast terrain height
    plus a visible-ice flag (phase 2). Output is P(fall within 0.5/1 s) per cell. It is fully convolutional: the
    egocentric window gives a forward heat map, a whole level gives a danger map.
  - **Phase 1, height** (`experiments/w6_terrain_risk/`, unseen terrain):
    - AUROC 0.906, against 0.84 for geometric rules and 0.98 for the world-model fall head, which sees the robot's state;
    - risk-triggered slowdown cut v2's falls per 100 m by 36–46 % for 14–24 % less speed, while random slowdown did not
      help; v1 gets worse when slowed.
  - **Phase 2, ice** (`experiments/w6_ice_data/`, `experiments/w6_ice_risk/`):
    - Ice is flush and changes only friction (× 0.1). Isaac realizes it as per-foot friction from an ice map
      (`isaac/ice.py`). Visible ice is shown to the model; hidden ice is not.
    - Visible-ice falls: AUROC 0.91, against 0.75–0.79 without the ice channel. The model stays blind to hidden ice, as
      intended, and geometry prediction is unchanged.
    - The W5 surprisal fires within 1 s before about 45 % of falls on either kind of ice, against 11 % before other falls.
    - Closed loop on ice terrain:
      - v2's total-risk slowdown cut falls per 100 m by 32–33 % (43 % on terrain without ice). Slowing v2 on ice
        itself does not help.
      - v1 now slows only for the risk that visible ice adds (`trigger: ice_excess`): its ice falls dropped by 32 % and
        all falls by 16 %, but only when most of the ice is visible.
  - **Open.** Unity side (`docs/unity_handoff.md` §12, §12.5).
- Done 2026-12-11: experiment 1, closed loop: world-model alarm → cautious gait / history reset (`experiments/w8_closed_loop/`).
  - **Verdict, both engines:**
    - The trigger detects well, but the alarm-triggered cautious gait never beat yoked alarms after Holm. The
      pre-registered criterion is not met in either engine.
    - What helps is being slow *before* the change. Prevention must be proactive (terrain risk, RGB).
    - The world model's role is foresight and feedback.
  - **Done:** `models/world_model/online.py`, the streaming monitor, identical to the offline pipeline on recorded data
    (`test_online.py`). The W6 harness `isaac/eval_risk_slowdown.py` has new modes `surprisal`, `yoked`, `oracle` and
    `risk+surprisal`, responses `hold` / `latch` / `reset`, and per-env outputs; the W6 runs reproduce bit for bit.
    Also done: `isaac/closed_loop_summary.py` (paired bootstrap, Holm) and the Unity spec, `docs/unity_handoff.md` §13.
  - **Isaac results (2026-12-10)**, 3 seeds, 4095 envs, paired bootstrap, Holm:
    - Detection is not the bottleneck. Alarms come a median 0.2–0.75 s after an all-feet μ drop, and ≤ 11 % of falls
      come before the first alarm.
    - v1, alarm → 2 s cautious gait vs none: +9.6 pp survival at μ 0.05 (Holm p 0.002, oracle +9.9) and +5.8 at μ 0.1
      (Holm p 0.067).
    - Against yoked alarms the same gait gives +5.2 / +1.2, not significant after Holm. At μ 0.1 most of the gain comes
      from slowing at all.
    - The pre-registered usefulness criterion is **not met**. Falls per 100 m after the event also rise at μ 0.1.
    - v2: no effect (equivalence ±3 pp in 2 of 4 tests). The history reset **hurts**: −3.0 pp at μ 0.1, so drop it.
    - Ice terrain: reactive slowing (surprisal, or an oracle for a foot on ice) does not help. v2's risk slowdown gives
      −32 %, and surprisal on top adds nothing.
  - **Unity results (2026-12-11)**, `BMB/Eval/Experiment 1 (closed loop)`: 60 runs, 128 robots per cell, 3 seeds, flat
    and rough tiles.
    - v2 μ 0.05: +7.2 pp vs none (Holm p 0.016), but yoked gets +6.2 of it (+0.9 vs yoked).
    - Every other pre-registered test is null.
    - v1: the instant clamp after a push or a μ drop hurts at first (push 1.0: −5.3 to −5.6 pp in every post-event arm).
      `always` gives +24 / +30 pp.
    - Detection: 72–99.5 % within 2 s, 0–1 falls before the first alarm.
  - `world_model.alarm_response` stays out of the yaml.
  - The pilot's 2 s guard costs v1 after pushes. Keep it for v2 only, or ramp the deceleration (untested).
- W7 second world model: **JEPA dropped 2026-12-10** (pilots only, never trained to full length; reasons in
  `experiments/w7_jepa_wm/README.md`: 0.29 vs 0.83 key detection at 20k iterations, encoder ignores joint velocities).
  - **Done 2026-12-10:** its cheapest control A_cov, the deployed ensemble with whitened residuals (Mahalanobis; no
    new model), vs A on the W7 report splits (`experiments/w7_acov/`). 3 model seeds; the decision rule was fixed in
    advance.
    - **It passes the rule.** Key detection is 0.839 vs 0.825, +1.4 pp, stratified CI [+0.7, +2.1], and both
      false-alarm guardrails hold.
    - It also helps on ice: falls with an alarm within 1 s rise by +8 pp, visible and hidden.
    - **The post-hoc checks weaken the case.**
      - At a matched 1 false alarm per 10 min the gain is about 0: v1 −0.3, v2 +1.0 pp.
      - The deceived / truthful pit alarm ratio halves (v1 5.2 → 2.8).
      - v2's single-foot detection drops by 4.4 pp.
    - **Not deployed:** this is the user's call. The yaml, `OnlineMonitor` and Unity still use A.
  - The code in `models/world_model_jepa/` stays (`compare.py` is used).
- In progress: RGB visible-ice model (W9, `experiments/w9_rgb_ice/`, design `docs/rgb_model_design.md`, yaml `rgb_ice`).
  - **Role:** a 42k-param segmentation net (TinySeg) on the Go2 front camera (320 x 180, 120 deg) replaces terrain-risk's
    privileged visible-ice input (W6: AUROC 0.91 with it, 0.75-0.79 without); projection of the window points into the
    image + a closest-view memory grid; downstream slowdown rule unchanged. Stairs stay with the ray-cast height.
  - **Done (Linux, CPU):** `models/rgb_ice/` (camera, projection, memory, data format, training, evaluation vs an HSV colour
    box / privileged / none, synthetic smoke renderer, pose statistics), `export/export_rgb_onnx.py` + parity tests;
    a synthetic end-to-end smoke run. Decision rule fixed in the README.
  - **Trained 2026-12-12** on the Unity data of §14.1–14.5 (41.5k frames; `models/rgb_ice/check_data.py` confirms the
    conventions).
    - Run `logs/rgb_ice/2026-12-12_00-12-09_w9_rgb`; `export/models/go2_rgb_ice.onnx`; yaml `rgb_ice.threshold` 0.45.
    - **The offline primary rule passes.** Corridor (0.75–1.2 m) memory BEV F1 on held-out appearances is 0.378 vs
      0.084 for the colour box: +0.294 [+0.214, +0.380].
    - Downstream it keeps 95–97 % of the privileged flag's slowdowns.
    - But it over-fires on unseen appearances: it slows 34 % of the time vs 19 % privileged.
  - **Open:** the runtime + closed loop (§14.6–14.7, after §12), which decides whether that trade pays.
- Earlier: W3 smoke test, both sides. Python: `configs/robot_interface.yaml`, ONNX export, parity tests.
  Unity (`experiments/w3_unity/`): flat, rough and v2 walk in Unity physics; verification levels 1–4 of
  `docs/unity_handoff.md` §8 pass (ONNX ≤ 2.2e-6, obs ≤ 3.6e-7, kinematics ≤ 0.006 mm); 44 EditMode tests.
  Unity vs Isaac gait statistics are in `experiments/w3_unity/trials.md` (Unity's gait period is 15–18 % longer for flat/v2).
  Robust policy v2 (`BMB-Go2-Rough-v2`, teacher-student): `export/models/go2_v2.onnx` (student, 1360-d input).
  At foot μ 0.1 it survives 90 % vs 52 % for v1 (`experiments/v2_eval/`).
  Open: the pit / deceptive-scan test does not discriminate (pits too shallow); pushes are not better than v1.
- Unity game (branch `unity-game`, merged into `main` 2026-12-09): disturbance playground (`Playground` scene, 7 tools, neon HUD) and
  the v2_eval scenarios in Unity physics (`experiments/unity_eval/`, Experiment 3): at μ 1.0 / 0.5 and with
  pushes v2 keeps 92–97 % (Isaac 95–98 %), v1 drops to 66–78 % (Isaac 95–98 %); low friction costs both more than
  in Isaac.
- Unity world model (`experiments/unity_wm/`): `docs/unity_handoff.md` §11 levels 1–4 pass
  (ONNX 7.6e-6, wm_in 2.4e-7, surprisal 3e-7, identical alarms). It drives the blue ghost (0.5 s imagined rollout,
  0.3 cm off on flat ground) and the HUD WORLD MODEL card.
  - Isaac's thresholds give 6–13× the false alarms in Unity on flat / rough ground.
  - Recalibrated on flat + rough ground (`experiments/w3_unity/wm_calibration_unity.json`): the budget is met and
    ice μ ≤ 0.1 is still detected 89–96 % within 2 s, pushes 100 %.
  - On stairs / boxes / pits normal walking is as surprising as ice in Unity.
  - The §11.4 MAD z-scale does not suit Unity's peaked residuals; a std ratio to Isaac's is used instead.
  - Closed loop alarm → cautious gait: experiment 1 (above). `AlarmResponse` (off / hold / latch / reset) is the
    command filter in `Go2Controller`, the pilot's guard is its hold mode, and the HUD has an AUTO-CAUTION toggle.
- Claude as the Go2's pilot, route A (`experiments/claude_pilot/`): Claude Code drives the robot
  through MCP tools (`robot_walk_to`, `robot_move`, `robot_imagine`, `challenge_start`, …) in "Claude vs player"
  rounds. The world model is the safety layer:
  - veto: P(fall within 1 s) > 0.5 in the first imagined second;
  - running lookahead;
  - cautious gait for 2 s after surprise alarms.
  - Imagined vs real position: 2–9 cm at 2 s.
  - A 40 cm pit is halted 0.5 m short. With the veto off the robot falls in.
  - Route B (in-game Claude API agent on the same `PilotToolbox`) is next.

## Two machines (this file is shared by both)
- **Linux** (training): Isaac Lab, PyTorch, ONNX export, parity tests. Every command under "Commands" assumes it.
- **Windows** (Unity): Unity 6000.3.x editors. No Isaac Sim or `env_isaaclab`, and the system Python has no numpy,
  so the Isaac/export commands and pytest don't run there (the old `~/IsaacLab` clone on it is not a working install).
  Work there is Unity only: building terrain, importing the Go2 and other models, scene setup, C# scripts. Claude
  drives the editor through a Unity MCP server. Read `docs/unity_handoff.md` first (the Unity-side spec); `git pull`
  to get new models and references. Physics, friction and robot settings applied through the MCP come from
  `configs/robot_interface.yaml` / handoff §5–7, never typed in from memory.
  `*.onnx` is gitignored except under `export/models/`; Unity's copies (`unity/Assets/Resources/BMB/Models/`,
  made by `BMB/Sync models`) are gitignored on purpose.
  Unity work happens on a feature branch until merged (`unity-game` was merged into `main` on 2026-12-09); the branch
  merges `origin/main` to pick up new models.

## Architecture
Isaac Lab + PyTorch (train) → ONNX (export) → Unity + Inference Engine (play)

- **Isaac Lab**: locomotion policy (PPO), adaptation module, world model data collection
- **PyTorch**: world model + adaptation module training
- **Terrain-risk model** (PyTorch, `models/terrain_risk/`): fall risk ahead from ray-cast terrain height + visible ice; HUD heat map + proactive slowdown
- **Unity**: level editor, disruption controls, surprisal HUD, ghost-path preview;
  runs all three ONNX models in Unity physics (this is also our sim-to-sim transfer test)

## Repo layout
```
isaac/        launchers (train.py/play.py), our tasks (bmb_tasks/), training wrapper, reference recorder,
              eval_policy.py, interface.py (yaml loader, env.yaml checker, apply_to_env_cfg)
models/       world_model/ (PyTorch): dataset (masks, labels), ensemble, train, surprisal + CUSUM, evaluate/calibrate;
              terrain_risk/: height / ice patches, fully convolutional risk net, train, evaluate (+ evaluate_ice)
              rgb_ice/: front-camera visible-ice segmentation (TinySeg), projection + memory -> terrain-risk ice input
              world_model_jepa/: W7 latent model (dropped) + compare.py, the detector comparison A_cov uses
export/       ONNX export + parity tests; deployable models in export/models/ (tracked for the Unity machine)
unity/        Unity 6000.3.8f1 project: Assets/Scripts/{Runtime,Editor,Tests/EditMode}, Assets/Robots (URDF, Go2.prefab),
              Assets/Scenes (W3_Flat, W3_Rough, Playground), Assets/UI (HUD), Assets/Game (limits, materials)
configs/      shared configs, incl. robot_interface.yaml
cloud/        rented-GPU jobs (plain PyTorch, Docker): cloud/jepa/ = the W7 JEPA comparison (dropped, never run)
experiments/  results, plots, notes per experiment
docs/         design notes
```

## How the Python side fits together
- `isaac/train.py` / `isaac/play.py` run Isaac Lab's stock rsl_rl scripts through `isaac/_launch.py`, which imports
  `isaac.bmb_tasks` first so the `BMB-*` gym ids exist before hydra looks them up. Use them, not
  `~/IsaacLab/scripts/...`, for any BMB task. `ISAACLAB_DIR` / `CONDA_ENV` override the default paths.
- `isaac/interface.py` is pure Python + PyYAML (importable without Isaac Sim) and is the only Python reader of the yaml.
- v2 (`isaac/bmb_tasks/go2_v2_env_cfg.py`, `mdp/`) has three obs groups: `policy` (deployed terms; the height scan
  may lie during training), `proprio_history` (25 steps), and `teacher` (privileged, sim-only). The teacher PPO
  trains on `teacher`; the student distills onto `policy` + `proprio_history` (1360-d), which is what ships.
  `-Distill` = same env with the friction curriculum already finished; `-Play` = small scene, clean obs.
- `export/export_onnx.py` loads checkpoints into rsl-rl modules and imports Isaac Lab's exporter by file path, so it
  runs without Isaac Sim. Output has a static batch of 1 and metadata (variant, obs_dim, yaml hash).
- `export/test_parity.py::build_obs` is the reference observation builder that the Unity C# must reproduce.

## How the Unity side fits together
- `BMB.Runtime`: `RobotInterface` reads the yaml straight from the repo (YamlDotNet); `IsaacFrame` converts
  Unity ↔ Isaac axes (polar vs axial vectors); `ObservationBuilder` ports `build_obs` (incl. v2 history);
  `HeightScanner`, `DCMotor`, `PolicyRunner` (Inference Engine, CPU); `Go2Body` (articulation, policy joint order);
  `Go2Controller` runs the §5.1 loop in FixedUpdate, or headless via `ExternallyStepped` + `ControlStep()`.
- Anything that must match the yaml or the Isaac model is an idempotent editor menu (`BMB/...` in
  `Assets/Scripts/Editor`), which the MCP calls; scenes are rebuilt by `W3Scenes`, the robot by `Go2Setup`.
- `Go2.prefab` reproduces Isaac's 19-body model, not the raw URDF (which adds rotor links and 1 kg defaults).
  ArticulationBody velocity caps / solver iterations are not serialized: `Go2Body.ApplyRuntimeSettings`.
- Reference data (`experiments/w3_reference/*.json`) is read from the repo by the tests; nothing is duplicated into Assets
  except the ONNX copies Unity must import.
- Game: every disturbance goes through `DisturbanceManager` (push, drag, ball, payload, friction zones, obstacles,
  deceptive terrain), which clamps it to `DisturbanceLimits` (v2 training ranges, or hard mode) and logs an event.
  Tools (keys 1–7) only turn input into those calls. Ground is `LevelGround` (editable 0.1 m heightfield; `IsaacTiles`
  ports Isaac's sub-terrains); `FrictionZones` + `FootFrictionDriver` set per-foot μ like v2's training. HUD: UI Toolkit
  (`GameUI`, `Assets/UI/`). Headless runs and tests use `HeadlessWorld` (preview scene, many robots, stepped by hand).
- Physics: PGS solver, 4/1 iterations (Isaac uses TGS 4/0; switching to TGS did not change the eval, see `unity_eval`).
- World model (`Runtime/WorldModel/`):
  - `WorldModelSpec` is the yaml's `world_model`, and `WorldModelLayout` cuts the frame and scan from the policy obs
    (rough = v1, v2 = v2).
  - `Go2Controller` runs a `WorldModelMonitor` after each policy step if `worldModel` is on: the 6-frame buffer,
    `WorldModelRunner` and `SurprisalDetector`.
  - `SurprisalParams.Load` prefers `experiments/w3_unity/wm_calibration_unity.json` over the yaml.
  - `WorldModelDreamer` imagines H steps with the policy in the loop for `GhostView` / `GhostRobot`, a visual-only
    Go2 posed by FK.
  - Alarms → `Go2Controller.SurpriseAlarm` → "surprise" events.
  - Calibration and detection: `Editor/WorldModelEval.cs`.
- AI pilot (`Runtime/Pilot/`):
  - `ClaudePilot` executes high-level orders by writing `Go2Controller.CommandOverride` every policy step; `PilotDrive`
    is the pure walk-to / move logic.
  - `PilotToolbox` checks orders, waits for attention events and builds the structured observation. It is shared by the
    MCP tools (`Editor/Mcp/`, its own asmdef on MCP for Unity) and the planned in-game API agent.
  - `PilotImagination` / `DreamDriver` imagine orders with `WorldModelDreamer`, which takes a per-step command function.
  - `PilotChallenge` holds the goal, timer and score, and writes `experiments/claude_pilot/results.jsonl`.
  - `PilotView` draws the goal and paths; the AI PILOT card is in `GameUI`. P hands control over or takes it back.

## Core specs
- Robot: Unitree Go2, same official URDF in Isaac Lab and Unity
- Base task: `Isaac-Velocity-Rough-Unitree-Go2-v0` (config: `~/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/manager_based/locomotion/velocity/config/go2/`)
- Control: physics 200 Hz, policy every 4 physics steps (50 Hz)
- Observation / action / actuator: exact definitions in `configs/robot_interface.yaml`. Gotchas:
  - joint order is grouped by type (4 hips, 4 thighs, 4 calves), not by leg
  - base_lin_vel is the COM velocity in the base frame; height scan is clipped to [-1, 1]
  - actuator is an explicit DC motor (Kp 25, Kd 0.5, torque-speed saturation) computed every physics step
- Note: stock Go2 rough config sets `push_robot = None` and `base_com = None`; pushes must be re-enabled for our DR
- Policy: PPO + terrain curriculum + domain randomization (friction, mass, pushes, payload)
- Adaptation: RMA-style module, estimates environment latent from recent history
- World model: ensemble of 5 Gaussian MLPs (3 x 512 each, ~4M params total)
  - input: state + last 5 steps of history + action
  - output: mean & log-variance of next-state delta, base displacement, fall probability
  - multi-step rollout loss (5–10 steps); check variance calibration on clean data
- Surprisal: S_t = −log p(s_{t+1} | s_t, a_t); CUSUM accumulation;
  threshold set from a target false-alarm rate on clean data
- On alarm: clear adaptation history, re-estimate quickly, switch to a cautious gait

## Hard rules
- **Single source of truth**: obs ordering, action scaling, PD gains, dt and decimation live in
  `configs/robot_interface.yaml`. Isaac Lab code and Unity C# must both read from it. Never hardcode these.
  Current state: the v1 baselines use the stock Isaac Lab tasks, so the yaml is *checked* against each run's
  `params/env.yaml` (`check_against_env_yaml`). Our `BMB-*` tasks *inject* it (`apply_to_env_cfg(self, variant)` at
  the end of the env cfg's `__post_init__`, which also raises if the obs groups disagree); new tasks must do the same.
  The Unity side only reads the yaml and never edits it.
- Any change to the interface must update the parity test in `export/` (same input → same output
  in PyTorch and ONNX; same obs vector in Isaac Lab and Unity).
- World model runs as a side monitor at 50 Hz; it never produces actions.
- Training scripts must support headless mode and a configurable `num_envs`.
- Fix random seeds and log every run (config + seed + git hash).

## Hardware
- Linux machine: RTX 4070 Laptop (8 GB), development and single runs. Go2 rough at 4096 envs peaks at ~5.9 GB VRAM
  and ~13.7k steps/s (needs `nvidia-powerd` running, else GPU caps at 55 W); see `experiments/w1_vram_bench/`.
- Python env: conda `env_isaaclab` (Isaac Sim 5.1, Isaac Lab 0.54.2 at `~/IsaacLab`, torch 2.7 cu128, rsl-rl 3.1.2).
  `git` is only installed inside this env; rsl-rl needs it on PATH (the train wrapper handles this).
- Cloud: rented RTX 5090, only for multi-seed batch experiments. Keep scripts runnable via Docker.
- RTX 50 series needs a recent Isaac Sim / Isaac Lab and a CUDA 12.8+ PyTorch build.

## Commands
Run from the repo root. Isaac Lab writes checkpoints and `params/{env,agent}.yaml` to `logs/rsl_rl/<exp>/<time>_<run>/`
(cwd-relative); the wrapper writes `experiments/<exp_name>/run_info.txt` (seed, git hash, peak VRAM, log dir).
- Train policy (headless): `isaac/train_policy.sh <task> <num_envs> <seed> <max_iter> <exp_name> [extra train.py args]`
  (runs `isaac/train.py` = Isaac Lab's train.py with our `BMB-*` tasks registered; `isaac/play.py` likewise)
  - tasks: `Isaac-Velocity-Rough-Unitree-Go2-v0`, `Isaac-Velocity-Flat-Unitree-Go2-v0` (Play variants: `-Play-v0`),
    `BMB-Go2-Rough-v2` (teacher PPO), `BMB-Go2-Rough-v2-Distill` (student: add
    `--agent rsl_rl_distillation_cfg_entry_point --load_run <teacher run> --checkpoint model_N.pt`), `BMB-Go2-Rough-v2-Play`
  - always pass `--load_run`/`--checkpoint` for v2: teacher and student share `logs/rsl_rl/bmb_go2_v2/`
  - quick smoke test: `isaac/train_policy.sh Isaac-Velocity-Flat-Unitree-Go2-v0 512 0 5 scratch_smoke`
- Play: `PATH=~/miniforge3/envs/env_isaaclab/bin:$PATH python isaac/play.py --task <...-Play[-v0]> --load_run <time>_<run> --checkpoint model_N.pt`
  (also writes Isaac Lab's own `<log_dir>/exported/policy.onnx`; the models Unity uses come from `export/export_onnx.py`)
- TensorBoard: `~/miniforge3/envs/env_isaaclab/bin/tensorboard --logdir logs/rsl_rl`
- Collect world model data (one split per process: train / train_nominal / clean / events / events_pits; 1-7 min each, ~12 GB):
  `PATH=~/miniforge3/envs/env_isaaclab/bin:$PATH python isaac/collect_wm_data.py --split train_nominal --v2 <student ckpt> --v1 <v1 rough ckpt> --out_dir logs/wm_data/w4_train_nominal`
  (exact checkpoints in `experiments/w4_wm_data/README.md`; `--num_envs 256 --steps 160 --event_step 50` for a smoke run)
- Train world model (~37 min) and refit its fall head on the full randomization (~1 min):
  `~/miniforge3/envs/env_isaaclab/bin/python -m models.world_model.train --data logs/wm_data/w4_train_nominal --name w4_wm_nominal`,
  then `... -m models.world_model.refit_fall --run logs/wm/<run> --data logs/wm_data/w4_train` -> `logs/wm/<run>/model_fall.pt`
- Evaluate + calibrate surprisal/CUSUM (~12 min): `... -m models.world_model.evaluate --run logs/wm/<run> --checkpoint model_fall.pt --data logs/wm_data --out experiments/w5_surprisal`
  -> `results.json`, figures, `calibration.yaml` (goes into robot_interface.yaml `world_model.surprisal`)
- Export world model + Unity traces: `... export/export_wm_onnx.py --run logs/wm/<run> --checkpoint model_fall.pt --reference experiments/w3_reference/go2_v2.npz experiments/w3_reference/go2_v2_mudrop.npz`
  -> `export/models/go2_wm.onnx`, `experiments/w3_reference/go2_wm*.json`; tests: `... -m pytest -k wm` and `... -m pytest models`
- Terrain-risk model:
  - data: `collect_wm_data.py --split geo_train|geo_train2|geo_train3|geo_test` (saves `terrain_height.npy`; splits in `isaac/wm_splits.py`);
  - train (~4 min): `... -m models.terrain_risk.train --data logs/wm_data/w6_geo_train logs/wm_data/w6_geo_train2 logs/wm_data/w6_geo_train3 --name w6_risk3`;
  - evaluate: `... -m models.terrain_risk.evaluate --run logs/terrain_risk/<run> --train <3 dirs> --test logs/wm_data/w6_geo_test --wm_run logs/wm/<wm run> --out experiments/w6_terrain_risk`;
  - closed-loop slowdown: `python isaac/eval_risk_slowdown.py --mode none|always|risk|random [--terrain ice_test --ice_view all|none|map --risk_kind total|ice_excess] ...`
    (see `experiments/w6_terrain_risk/README.md`, `experiments/w6_ice_risk/README.md`);
  - phase 2 (ice): data `collect_wm_data.py --split ice_train|ice_train2|ice_train3|ice_test` (adds `ice_mask.npy`, `foot_ice.npy`);
    train on the 3 geo + 3 ice splits; evaluate with `... -m models.terrain_risk.evaluate_ice --run ... --phase1_run ... --test logs/wm_data/w6_ice_test ...`;
  - export + Unity reference: `... export/export_risk_onnx.py --run logs/terrain_risk/<run> --reference_split logs/wm_data/w6_ice_test`.
- W7 A_cov vs A (`experiments/w7_acov/`; JEPA dropped, its commands are in `cloud/jepa/README.md`):
  - all stages, resumable, one GPU job at a time: `experiments/w7_acov/run_all.sh [train] [report] [summary]`
    (A seeds 1-2 retrained, then `models.world_model_jepa.compare --stage select report` per ensemble, which gives the
    NAME and NAME_cov detectors, then `--stage summary --baseline A`);
  - tests: `... -m pytest models/world_model models/world_model_jepa`.
- RGB visible-ice model (`experiments/w9_rgb_ice/`; data from Unity, handoff §14.5, in `logs/rgb_data/<split>/`):
  - train (CPU, ~30 min): `... -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val --name <name>`;
  - evaluate: `... -m models.rgb_ice.evaluate --run logs/rgb_ice/<run> --train ... --val ... --test logs/rgb_data/test logs/rgb_data/test_appearance --out experiments/w9_rgb_ice`;
  - export + Unity reference: `... export/export_rgb_onnx.py --run logs/rgb_ice/<run> --reference_split logs/rgb_data/test`;
  - check a new Unity split before training: `... -m models.rgb_ice.check_data logs/rgb_data/<split> ...`;
  - synthetic smoke data (pipeline checks only): `... -m models.rgb_ice.synthetic --out <dir> --posed 600 --walk 6`;
  - tests: `... -m pytest models/rgb_ice -k rgb`.
- Experiment 1, closed loop (`experiments/w8_closed_loop/`):
  - all Isaac runs, resumable, one GPU job at a time: `experiments/w8_closed_loop/run_all.sh [A] [B] [S] [C] [summary]`;
  - one run: `python isaac/eval_risk_slowdown.py --terrain events_test --mode surprisal --response hold --wm_run logs/wm/<run> --fixed_command --num_envs 4095 --run_id <id> --out experiments/w8_closed_loop/isaac/results.jsonl --v2 ... --v1 ...`;
  - summary (Isaac or Unity runs): `python isaac/closed_loop_summary.py experiments/w8_closed_loop/isaac`;
  - pytest needs ROS's PYTHONPATH removed on this machine: `env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python -m pytest`.
- Export ONNX: `~/miniforge3/envs/env_isaaclab/bin/python export/export_onnx.py --run <log_dir> --variant flat|rough|v2 [--checkpoint model_N.pt] [--opset 15]`
  → `export/models/go2_<variant>.onnx` (input `obs` [1,48|235|1360], output `actions` [1,12]; v2 exports the student;
  opset 18 default, 15 for older Unity Inference Engine versions)
- Parity tests: `~/miniforge3/envs/env_isaaclab/bin/python -m pytest -v`; one test: `... -m pytest -k "obs_layout and rough"`.
  Driven by `experiments/w3_reference/go2_<variant>.npz`; tests that need the training run (`logs/`, gitignored)
  skip when it's missing. The module imports torch/rsl_rl/onnxruntime, so it only runs in `env_isaaclab`.
- Check yaml vs a run: `~/miniforge3/envs/env_isaaclab/bin/python isaac/interface.py <log_dir>/params`
- Record reference rollout (needs Isaac Sim, ~1 min): see `experiments/w3_reference/README.md`;
  then `python export/npz_to_json.py <npz>` for the Unity-readable JSON
- Evaluate policies side by side (scenarios: friction levels, friction drop, pushes, pits ± deceptive scan):
  `python isaac/eval_policy.py --scenarios all --policy name=v1|teacher|student:<ckpt> ... --out experiments/v2_eval/results.jsonl`
  (one subprocess per scenario; `python isaac/eval_summary.py <results.jsonl>` reprints the table)

Unity (Windows; editor menu or MCP `execute_menu_item`):
- After pulling new models: `BMB/Sync models`; after yaml / reference changes: `BMB/Apply interface settings`, `BMB/Setup Go2`
- Scenes: `BMB/Build W3_Flat scene`, `BMB/Build W3_Rough scene`, `BMB/Build Playground scene` (the game; F1 in Play
  lists the controls). Play needs the editor in the foreground.
- Unity vs Isaac report: `BMB/Headless trials/Run all and write report` → `experiments/w3_unity/trials.md`
- Isaac eval scenarios in Unity: `BMB/Eval/Run Isaac scenarios (v1 + v2, 64 envs)` (background job, ~10 min, cancel from
  the progress bar; entering Play or recompiling stops it) → `experiments/unity_eval/{results.jsonl, episodes.csv, summary.md}`
- World-model surprisal in Unity: `BMB/World model/Calibrate + detect events (v1 + v2, ~15 min)`, or `Recalibrate (clean
  split only, reuse saved events)` (~9 min) → `experiments/w3_unity/wm_calibration_unity.json` (used by the runtime) and
  `experiments/unity_wm/{calibration,detection}.md`; raw z goes to `logs/unity_wm/*.bin`, and `Re-analyse saved runs`
  redoes the tables without simulating. Background jobs like the eval.
- Experiment 1 in Unity: `BMB/Eval/Experiment 1 (closed loop)` (background job, resumable after a crash) →
  `experiments/w8_closed_loop/unity/runs/`; summarize on Linux with `python isaac/closed_loop_summary.py experiments/w8_closed_loop/unity`
- AI pilot: enter Play in the Playground scene; Claude Code then has the MCP tools `robot_observe`, `robot_walk_to`,
  `robot_move`, `robot_stop`, `robot_wait`, `robot_imagine`, `challenge_start`, `challenge_status`, `pilot_config`
  (restart the MCP server after changing a tool's parameters). Set `Application.runInBackground` so play continues
  unfocused; the pilot does this when it takes control.
- Tests: MCP `run_tests` (EditMode, assembly `BMB.Tests.EditMode`), or with the project closed:
  `Unity.exe -batchmode -projectPath unity -runTests -testPlatform EditMode -testResults results.xml`.
  Keep a saved scene open: a modified untitled scene makes the test runner block on a save dialog.

## Working rules for Claude
- Work on one milestone at a time; use plan mode before multi-file changes.
- Ask before installing packages or modifying Isaac Lab source.
- Unity editor/scene setup (terrain, model import, components, physics settings) is done by Claude through the
  Unity MCP on the Windows machine. Anything the MCP can't do: tell us exactly what to set up by hand.
- On the Linux machine an `isaac-sim` MCP server is connected: use it to inspect and debug scenes
  (prim sizes, joint config, stepping). Training itself runs headless from scripts, not through MCP.
- Put experiment outputs in `experiments/<name>/` with a short README of what was run.
- Update "Current status" above when a milestone is finished.

## Milestones
- [x] W1–2 Baseline: Isaac Lab setup, Go2 PPO policy, measure VRAM/speed locally
- [x] W3 Smoke test: flat-ground policy running in Unity, interface parity verified (also rough and v2)
- [x] W4–5 World model: data collection, ensemble training, surprisal + CUSUM (Isaac and Unity)
- [x] W6–8 Game: level editor, disruptions, HUD, ghost path, AI pilot (Unity); adaptation trigger evaluated (experiment 1: not useful as a reflex)
- [ ] W9–10 Results: 3 experiments, demo video, report

## Experiments
1. Robustness: success rate under disruption, with vs. without surprisal trigger
2. Foresight: fall prediction lead time and accuracy
3. Transfer: success rate retained from Isaac Lab to Unity physics

## Stretch (only after core loop works)
Level Scout AI (world model screens candidate levels) · MuJoCo sim-to-sim · C++ ROS 2 inference node
