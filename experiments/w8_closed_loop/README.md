# W8 experiment 1: closed loop — world-model alarm → response

**Status (2026-12-11): done in both engines.**
- Isaac (2026-12-10): every run in `run_all.sh` (stages A, B, S, C); [results](#results-isaac).
- Unity (2026-12-11): `BMB/Eval/Experiment 1 (closed loop)`, 60 runs, `docs/unity_handoff.md` §13;
  [results](#results-unity).

**Verdict, both engines.**
- The pre-registered usefulness criterion is not met in either engine.
- The world model detects the physics change fast and almost always before the falls. Answering its alarm with the
  cautious gait is no better than the same amount of slowing on a yoked alarm train, in any pre-registered test.
- What helps is being slow *before* the change (`always`, or the proactive terrain-risk slowdown).
- Switching to the cautious gait *after* a push or a friction drop can hurt v1 in Unity: −5.6 pp after a 1 m/s push.

**In short, Isaac.**
- The world model's alarm is fast, and few falls come before it. Detection is not the bottleneck.
- The cautious gait is the bottleneck.
  - For v1 on sudden all-feet μ 0.05, the alarm-triggered gait raises survival by +9.6 pp (Holm p 0.002). That is as
    much as perfect detection gives (+9.9).
  - Against the yoked control the gain is +5.2 pp, which is not significant after Holm.
  - At μ 0.1 the gain (+5.8) is mostly that of slowing at all: yoked gives +4.6.
- So the pre-registered usefulness criterion is **not met**. v2 shows no effect, as the priors predicted.
- Clearing v2's adaptation history on an alarm **hurts**: −3.0 pp at μ 0.1.
- On ice terrain, reactive slowing does not help. This holds for the surprisal trigger and for an oracle that knows a foot
  is on ice. Proactive risk slowdown still helps v2 (−32 % falls per 100 m), and surprisal adds nothing to it.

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
- **Determinism.** Stage A repeats `none` seed 0 and compares the per-env results. They are identical
  (`isaac/determinism/`).
- **Cross-env noise floor.** v1 has no adaptation history, so for v1 the `surprisal-reset` arm is a no-op. Its v1 envs
  still differ slightly from `none`:
  - per seed, 18–30 of 1365 v1 envs have a different fall step, and about 300 a different distance;
  - survival differs by ≤ 0.5 pp.

  The likely cause is that the v2 envs in the same scene move differently, which changes the GPU solver's contact
  ordering. That is the noise floor for paired differences: about ±0.5 pp.

## Results (Isaac)
Full tables: `isaac/summary_events_test.md` and `isaac/summary_ice_test.md`, plus `summary.json` and the figures. The
numbers below are survival after the event in pp, with 95 % paired-bootstrap CIs over envs and 3 seeds unless noted.

### Pre-registered tests (Holm over the 8 rows)
| policy | event | `surprisal-hold` vs | Δ survival | 95 % CI | p (Holm) | within ±3 pp |
|---|---|---|---:|---|---:|---|
| v1 | μ 0.1 | `none` | +5.8 | [+1.6, +10.0] | 0.067 | – |
| v1 | μ 0.1 | `yoked-hold` | +1.2 | [−3.1, +5.7] | 1.0 | – |
| v1 | μ 0.05 | `none` | **+9.6** | [+4.9, +14.4] | **0.002** | – |
| v1 | μ 0.05 | `yoked-hold` | +5.2 | [+0.8, +9.6] | 0.12 (raw 0.02) | – |
| v2 | μ 0.1 | `none` | −1.2 | [−3.5, +1.1] | 1.0 | no (−3.5) |
| v2 | μ 0.1 | `yoked-hold` | +0.6 | [−1.5, +2.8] | 1.0 | yes |
| v2 | μ 0.05 | `none` | +0.0 | [−2.5, +2.4] | 1.0 | yes |
| v2 | μ 0.05 | `yoked-hold` | +0.7 | [−1.6, +3.1] | 1.0 | no (+3.1) |

**Against the usefulness criterion** (all three must hold):
1. It must beat `none`. This holds only for v1 at μ 0.05 after Holm. At μ 0.1 the raw CI excludes 0, but the Holm p is
   0.067.
2. It must beat `yoked-hold`. This holds for no row after Holm. v1 at μ 0.05 comes closest (raw p 0.02).
3. Falls per 100 m after the event must not get worse.
   - v1 at μ 0.05 passes: 31.8 → 29.3.
   - v1 at μ 0.1 fails: 9.7 → 12.3. The robot walks slower, so it covers fewer metres per fall. Every slowing arm does
     this, `always` and `oracle-latch` included.

**Verdict: not useful by the pre-registered rule.** The alarm does help v1 at μ 0.05 against doing nothing. Part of
that gain, about +5 of +9.6 pp, may come from the alarm's per-robot timing, but this part is not significant after
correction.

For v2 the effect is ≈ 0, as the priors predicted. Equivalence within ±3 pp is shown in 2 of 4 comparisons; the other
two CIs miss the margin narrowly, at −3.5 and +3.1.

### v1: what explains the gain
| μ event | `none` | `always` | `oracle-latch` | `surprisal-hold` | `surprisal-latch` | `yoked-hold` |
|---|---:|---:|---:|---:|---:|---:|
| 0.1: survival | 67.0 % | +6.4 | +8.6 | +5.8 | +4.7 | +4.6 |
| 0.05: survival | 45.1 % | **+14.3** | +9.9 | +9.6 | +10.4 | +4.4 |
| 0.05: survival 2 s after | 79.0 % | **92.0 %** | 81.4 % | 81.5 % | 81.5 % | 80.9 % |
| clean walking (event `none`) | 98.5 % | −3.3 [−5.9, −1.0] | 0 | 0 | 0 | −0.2 |

- **Detection is close to the oracle.**
  - `surprisal-hold` reaches 67 % (μ 0.1) and 97 % (μ 0.05) of the `oracle-latch` upper bound.
  - The shadow monitor in `none` detects μ 0.1 within 2 s in 88.9 % of v1 envs, with a median delay of 15 steps
    (0.3 s). For μ 0.05 the numbers are 88.6 % and 10 steps.
  - Only 3 of 188 v1 falls at μ 0.1 came before the first alarm, and 7 of 320 at μ 0.05.
- **The response is what limits the gain.**
  - At μ 0.05, `always` beats even the oracle. The difference comes in the first 2 s after the event (92.0 % vs
    81.4 %), before any reaction can act: a robot that is already slow when it reaches the ice survives the transition
    better.
  - `always` is not a usable answer, though. It costs 3.3 pp on clean walking and +65 % falls per 100 m on ice terrain.
    The alarm costs nothing on clean walking: v1 is cautious 0.2 % of the time.
- **Timing vs dose.**
  - At μ 0.1, `yoked-hold` gets most of `surprisal-hold`'s gain (+4.6 vs +5.8). Slowing down after the event at all is
    what helps; slowing at this robot's slip adds little.
  - At μ 0.05 the per-robot timing is worth +5.2 (raw CI [+0.8, +9.6], not significant after Holm).
- **Dose.**
  - Latching instead of holding changes little (+4.7 / +10.4 vs +5.8 / +9.6).
  - Seed 0 alone (n ≈ 195 per cell, CIs about ±8 pp), compared with the 2 s hold on the same envs:

    | v1 hold | 1 s | 2 s | 4 s | 2 s, latency 0 |
    |---|---:|---:|---:|---:|
    | μ 0.1 | +0.5 | +4.1 | +0.5 | +4.7 |
    | μ 0.05 | +8.2 | +9.7 | +8.7 | +6.7 |

    The hold length and the latency do not change the picture.
- **Other events** have no effect beyond noise.
  - μ 0.3 and single-foot μ 0.05 are detected late or rarely: 21 % and 37 % within 2 s.
  - Pushes are detected in the same step, so `yoked-hold` and `surprisal-hold` slow the robot at the same moments. Both
    give about +2 pp at push 1.0.

### v2
- No arm helps. `always` hurts: −2.6 at μ 0.3 and −3.1 [−5.8, −0.3] at μ 0.1.
- Detection is as good as for v1: 82.3 % / 94.8 % within 2 s at μ 0.1 / 0.05, with medians of 37 / 18 steps. Only 13 of
  114 and 7 of 141 falls came before the first alarm.
- **History reset hurts:**
  - −3.0 [−5.3, −0.9] at μ 0.1, and −1.9 [−4.4, +0.5] at μ 0.05.
  - The pre-registered expectation was no gain: at the alarm the history already holds post-event frames, and a history
    of one repeated frame is outside the student's training.
  - Conclusion: drop "clear adaptation history" from the alarm response.

### Ice terrain (`ice_test`, falls per 100 m over the run, relative Δ vs `none`)
| arm | v1 | v2 |
|---|---|---|
| `none` (falls/100 m) | 2.64 | 1.59 |
| `always` | +65 % [+40, +93] | +5 % [−9, +20] |
| `oracle-hold` (a foot on ice → 2 s) | +3 % [−7, +15] | +18 % [+9, +27] |
| `surprisal-hold` | +12 % [+2, +22] | +7 % [−1, +15] |
| `random` (same cautious fraction) | +13 % [+3, +25] | +4 % [−5, +13] |
| `risk` (W6 rule) | −5 % [−13, +4] | **−32 % [−40, −23]** |
| `risk+surprisal-hold` | −1 % [−10, +8] | −28 % [−36, −19] |

- **Reactive slowing does not help on ice terrain**, for either policy. This includes the oracle that knows a foot is on
  ice.
  - `surprisal-hold` is no better than `random` slowing.
  - Falls on hidden ice are not reduced: for v1, 0.79 with `none`, 0.86 with `surprisal-hold` and 0.72 with `random`.
- **Proactive slowdown helps v2.**
  - The W6 risk rule gives v2 −32 %, which reproduces W6 (−32 to −33 %).
  - Adding surprisal on top adds nothing: −28 %.
  - For v1, the `ice_excess` rule cuts visible-ice falls (0.88 → 0.65), but all falls only by −5 %. W6 already found
    that v1 gains only when most of the ice is visible, and here half of it is hidden.

### Conclusions for the project
1. **The world model as a detector works in closed loop.** Its alarms come a median 0.2–0.75 s after an all-feet friction
   drop, nearly every fall comes after an alarm, and on clean walking it costs nothing.
2. **The cautious gait is too weak a response in Isaac.**
   - For v1 it recovers about as much as perfect detection would at μ 0.05 (+9.6 vs +9.9).
   - That is less than being slow beforehand (+14.3), and at μ 0.1 most of it does not depend on the alarm's timing.
   - For v2 it does nothing, as known from `experiments/v2_eval`.
3. **Drop the history reset.** It hurts v2.
4. **On ice terrain only proactive (vision) slowdown helps.** Surprisal is a detector of what has already happened. Its
   use is the HUD, the pilot's attention events and the game's feedback, not fall prevention on ice.
5. **Unity is where v2 can gain** (cautious gait 73.4 % → 89.1 % at μ 0.1 there). §13 runs the same arms. If the alarm
   is to enter the yaml as `world_model.alarm_response`, the Unity result should decide it. (It did, below: no.)

## Results (Unity)
**Setup** (`experiments/w8_closed_loop/unity/README.md`, §13):
- `HeadlessWorld` with `UnityEval`'s randomization and the PGS solver, on flat and random-rough tiles (half flat).
- 128 robots per policy and event, seeds 0–2, and the Unity surprisal calibration.
- Events: none, μ 0.1, μ 0.05, a 1 m/s push. One run per (arm, event, seed): 5 arms × 4 events × 3 seeds = 60 runs.
- Robot e gets the same per-robot draws in every arm of a seed.
- Two editor interruptions were resumed with the same paired draws.
- Summary: `unity/summary_unity_flat_rough.md`, `unity/summary.json`, figures.
  - `closed_loop_summary.py` now concatenates Unity's per-event runs and checks the pairing. The Isaac summaries it
    writes are byte-identical.

### Pre-registered tests (Holm over the 8 rows)
| policy | event | `surprisal-hold` vs | Δ survival | 95 % CI | p (Holm) |
|---|---|---|---:|---|---:|
| v1 | μ 0.1 | `none` | −3.1 | [−8.7, +2.7] | 1.0 |
| v1 | μ 0.1 | `yoked-hold` | +1.0 | [−4.4, +6.5] | 1.0 |
| v1 | μ 0.05 | `none` | +0.8 | [−5.2, +6.8] | 1.0 |
| v1 | μ 0.05 | `yoked-hold` | −0.3 | [−6.0, +6.0] | 1.0 |
| v2 | μ 0.1 | `none` | +1.0 | [−2.9, +4.9] | 1.0 |
| v2 | μ 0.1 | `yoked-hold` | −0.7 | [−4.4, +3.0] | 1.0 |
| v2 | μ 0.05 | `none` | **+7.2** | [+2.6, +11.7] | **0.016** |
| v2 | μ 0.05 | `yoked-hold` | +0.9 | [−3.9, +5.5] | 1.0 |

**Against the usefulness criterion.** Only v2 at μ 0.05 beats `none`. It fails criterion 2: `yoked-hold` gets +6.2 of
the +7.2. Falls per 100 m after the event are unchanged (4.91 → 4.92). **Not useful.**

The gain v2 gets at μ 0.05 is real, but it comes from slowing down after the friction drop at all. When this robot
raised its alarm adds nothing.

### Survival after the event (3 seeds, about 128 robots per cell)
| policy, event | `none` | `always` | `oracle-latch` | `surprisal-hold` | `yoked-hold` |
|---|---:|---:|---:|---:|---:|
| v1, μ 0.1 | 58.5 % | **+24.3** | +9.6 | −3.1 | −4.2 |
| v1, μ 0.05 | 35.0 % | **+30.1** | +6.1 | +0.8 | +1.0 |
| v1, push 1.0 | 96.4 % | +1.0 | **−5.3** | **−5.6** | **−5.6** |
| v2, μ 0.1 | 89.3 % | +2.5 | −0.1 | +1.0 | +1.7 |
| v2, μ 0.05 | 77.6 % | +10.8 | +7.0 | +7.2 | +6.2 |
| v2, push 1.0 | 99.0 % | −1.8 | +0.5 | +0.5 | +0.5 |
| clean walking (event `none`), v1 / v2 | 100 / 99.7 % | −0.3 / −1.0 | 0 / 0 | 0 / 0 | 0 / 0 |

- **Detection is not the bottleneck in Unity either** (shadow monitor in `none`, Unity calibration):

  | | v1 | v2 |
  |---|---|---|
  | μ 0.05, detected within 2 s | 99.5 % | 98.4 % |
  | μ 0.1, detected within 2 s | 90.8 % | 72.2 % |
  | median delay (μ 0.05 / 0.1) | 22 / 37 steps | 17 / 40 steps |
  | falls before the first alarm | 0 of 248 / 1 of 159 | 0 of 86 / 1 of 41 |

  On clean walking the alarm costs nothing: cautious 0–0.1 % of the time.
- **v1: slowing down after the event hurts at first.** The cautious gait is an instant command clamp, in both engines.
  - In the first 2 s after a μ drop, more v1 robots fall with an immediate switch than with no reaction: at μ 0.05,
    84.9 % survive 2 s with `oracle-latch` against 91.0 % with `none` (μ 0.1: 89.1 against 95.3 %).
  - After a 1 m/s push, every arm that slows for 2 s loses about 5.5 pp (−5.6 [−8.2, −3.1] for `surprisal-hold`).
    Being slow from the start does not (+1.0).
  - So it is the abrupt deceleration during a recovery that costs. In Isaac the same push gave +2.0.
  - Over the whole window the oracle still gains at μ 0.1 (+9.6), but `surprisal-hold`'s 2 s holds do not.
- **Being slow beforehand helps a lot in Unity**: v1 +24 / +30 pp, v2 +10.8 at μ 0.05. It is a large effect.
  Unity's friction is effectively more slippery at the same μ (`experiments/unity_eval`), so speed at the moment of
  the drop matters more.
- **The prior did not carry over.** It was 73.4 % → 89.1 % for v2 at μ 0.1 with the cautious gait in `unity_eval`, but
  there μ 0.1 held for the whole episode, on a different terrain mix. Here the drop comes at 5 s on flat and rough
  tiles, where v2 already survives 89.3 %.

### Conclusions for the project (both engines)
1. **Experiment 1's answer.** The surprisal trigger is a good detector and a poor trigger for the cautious gait.
   - In the 8 pre-registered comparisons with the yoked control (4 per engine), the alarm-triggered gait never won
     after Holm correction. The closest was Isaac v1 at μ 0.05: +5.2 [+0.8, +9.6], Holm p 0.12.
   - The two significant gains over doing nothing (Isaac v1 μ 0.05, Unity v2 μ 0.05) are matched largely (Isaac v1:
     +4.4 of +9.6) or wholly (Unity v2: +6.2 of +7.2) by slowing on a yoked train.
2. **`world_model.alarm_response` stays out of the yaml.** Drop the history reset; it hurt v2 in Isaac.
3. **The pilot's guard** (cautious 2 s after an alarm) needs a change.
   - It is neutral to mildly helpful for v2.
   - It costs v1 5.6 pp after a push in Unity.
   - Either keep it for v2 only, or replace the instant clamp with a ramped deceleration. The ramp is untested.
4. **Prevention has to be proactive.** That means the terrain-risk slowdown (Isaac: v2 −32 % falls per 100 m on ice
   terrain) and its Unity runtime (§12), which the RGB model (§14) feeds.
5. **The world model's role in the game is foresight and feedback**: the HUD surprise card, the ghost, the pilot's
   veto and attention events, and experiment 2 (fall prediction). It is not the reflex.

## Files
- `run_all.sh`: every run, stages A (none, always, oracle-latch), B (surprisal-hold, surprisal-latch, yoked-hold,
  surprisal-reset), S (sensitivity), C (ice) and the summary. It can be resumed.
- `isaac/`: the Isaac results.
  - `results.jsonl`: one row per run and policy.
  - `runs/<run_id>/{per_env.csv.gz, alarms.csv.gz, args.json}`.
  - `summary_*.md`, `summary.json`, figures.
  - `logs/`.
- `unity/`: the same from Unity (`docs/unity_handoff.md` §13), summarized by the same script.
