# W8 experiment 1: closed loop — world-model alarm → response

**Status (2026-12-10).** Isaac code, tests and the Unity spec (`docs/unity_handoff.md` §13) are done; the Isaac runs are
in progress. Results: below once the runs finish.

## Question
CLAUDE.md, experiment 1: success rate under disruption, with vs without the surprisal trigger. We ask four things:
1. Does answering a world-model alarm reduce falls after a physics change?
2. Is the gain due to the alarm's **timing**, or only to walking slower?
3. Does the **dose** matter: how long the response lasts?
4. Does "clear the adaptation history" (the CLAUDE.md design: *on alarm, clear adaptation history, re-estimate quickly,
   switch to a cautious gait*) help?

**Priors** decide what each engine can show:
- In Isaac the cautious gait (|v| ≤ 0.3 m/s, |wz| ≤ 0.5 rad/s) does not help v2.
  - At μ 0.1: 88.9 % with it vs 90.4 % without (`experiments/v2_eval`).
  - On ice terrain, always cautious gives +17 % falls per 100 m (`experiments/w6_ice_risk`).
- In Isaac it does help v1: 52 % → 73 % at μ 0.1.
- In Unity it helps v2: 73.4 % → 89.1 % at μ 0.1 (`experiments/unity_eval`).

So the Isaac side should answer the question for v1 and give an equivalence result for v2. Unity is where v2 can gain.

## Arms
| arm | trigger | response | what it controls for |
|---|---|---|---|
| `none` | – | – | baseline. The world model runs as a **shadow monitor**: its alarms are recorded, not acted on |
| `always` | – | cautious the whole time | pure slowing |
| `oracle-latch` | the true event (μ changes; pushes) | μ: cautious from step 251 to the episode's end; pushes: 2 s | perfect detection at the maximum dose: the upper bound. If it does not help, no trigger can |
| `surprisal-hold` | world-model alarm (CUSUM or spike, the yaml's Isaac thresholds) | cautious for 2 s, extended by later alarms | the rule the game uses (the pilot's guard) |
| `surprisal-latch` | world-model alarm | CUSUM: cautious to the episode's end; spike: 2 s | the dose (vs hold) and the detection quality (vs oracle-latch) |
| `yoked-hold` | the `surprisal-hold` alarm trains of the same seed, permuted within each (event type, policy) group | as `surprisal-hold` | **timing**: the same number of alarms, timing relative to the event and cautious time, but no link to this robot's state |
| `surprisal-reset` | world-model alarm | clear v2's 25-frame `proprio_history` (refilled with the next frame, as at an episode start); no cautious gait | the CLAUDE.md design. Pre-registered expectation: no gain. At the alarm the history already holds post-event frames, and a history of one repeated frame is outside the student's training |
| ice only: `random`, `oracle-hold`, `risk`, `risk+surprisal-hold` | random at `surprisal-hold`'s per-policy cautious fraction; a foot on ice; the deployed W6 terrain-risk rule (v1 `ice_excess`, v2 `total`, 20 % thresholds); both | cautious, 2 s (risk: its own 1 s) | the W6-style controls, and the full system: vision for visible ice, world model for hidden ice |

**Timing.** The default is Unity's order: the monitor scores o_t after the policy acted, so an alarm acts from step t+1.
`--latency 0` acts in the same step and is run as a sensitivity check.

## Setup (`isaac/eval_risk_slowdown.py`, all runs: `run_all.sh`)
- **`events_test` terrain** (seed 310; the W5 detector was tuned on `events`, seed 300).
  - Clean conditions (foot μ 0.6–1.25), difficulty 0–0.5, 4095 envs, 1000 steps (one 20 s episode).
  - Right before step 250, every env gets one event `EVENTS[i % 7]`: none, μ 0.3 / 0.1 / 0.05 on all feet, μ 0.05 on one
    foot, or a push of 0.5 / 1.0 m/s. Per seed that is 585 envs per event: 390 v2, 195 v1.
- **`ice_test` terrain** (as W6: half the ice patches hidden): 2046 envs, 1000 steps.
- **Commands:** mostly forward (vx 0.3–1.0 m/s, |vy| ≤ 0.2, |wz| ≤ 0.5), so the cautious gait always binds. One command
  per episode (`--fixed_command`).
- **Pairing across arms.** Env i keeps its tile in every seed (the tile comes from the terrain seed), its command, and its
  push direction (a dedicated generator). The global random stream is reseeded at the event, so the single-foot choice
  matches. Before the event, all arms except `always` behave identically.
- **Seeds:** 0, 1, 2. Sensitivity runs, seed 0 only: a hold of 1 s and of 4 s, and latency 0.

## Metrics and tests (`isaac/closed_loop_summary.py`)
- **Primary:** survival from the event to the end of its episode, on envs alive at the event in every arm (`always`
  changes who survives to step 250).
- **Secondary:**
  - survival 2 s and 5 s after the event, and survival curves;
  - falls per 100 m and speed after the event;
  - cautious time;
  - from the shadow monitor in `none`: detection within 2 s, and falls that came before the first alarm (no trigger
    can prevent those).
- **Ice terrain:** falls per 100 m over the run, by the ice under the feet in the last second (none / visible / hidden),
  as in W6.
- **Paired bootstrap** over env indices (outcomes averaged over seeds; env i sits on the same tile in every seed).
- **Pre-registered tests, Holm-corrected:** {v1, v2} × {μ 0.1, μ 0.05} × {`surprisal-hold` vs `none`, vs `yoked-hold`}.
  v2 is also reported as equivalence within ±3 points.
- **A response counts as useful only if all three hold:**
  1. it beats `none` on the primary metric;
  2. it beats `yoked-hold`;
  3. falls per 100 m after the event do not get worse.

## Checks
- **Online monitor.** `models/world_model/online.py` is the streaming twin of the offline pipeline (`predict_split` →
  `Scorer` → `cusum`). `test_online.py` covers it two ways:
  - Synthetic data with mid-recording resets and warmup: x, g and alarms are identical.
  - The deployed model on 300 envs of `w7_events_test`: 1104 alarms both ways, 0 different, max |Δx| = max |Δg| = 0.
- **W6 unchanged.** With the extended script, the W6 runs `ice_test none` and `risk 20pct map` (seed 0, 1023 envs)
  reproduce every field of `experiments/w6_ice_risk/slowdown.jsonl`.
- **Determinism.** Stage A repeats `none` seed 0 and compares the per-env results.

## Files
- `run_all.sh`: every run, stages A (none, always, oracle-latch), B (surprisal-hold, surprisal-latch, yoked-hold,
  surprisal-reset), S (sensitivity), C (ice) and the summary. It can be resumed.
- `isaac/`: the Isaac results.
  - `results.jsonl`: one row per run and policy.
  - `runs/<run_id>/{per_env.csv.gz, alarms.csv.gz, args.json}`.
  - `summary_*.md`, `summary.json`, figures.
  - `logs/`.
- `unity/`: the same from Unity (`docs/unity_handoff.md` §13), summarized by the same script.
