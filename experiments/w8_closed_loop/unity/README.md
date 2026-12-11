# Experiment 1, Unity side (docs/unity_handoff.md §13) — PARTIAL

Run: `BMB/Eval/Experiment 1 (closed loop)` (`unity/Assets/Scripts/Editor/ClosedLoopEval.cs`), started 2026-12-10 17:15.
v1 + v2, 128 robots per policy, 1000 policy steps, event at step 250, flat + random-rough tiles (flat share 0.5),
arms none / always / oracle-latch / surprisal-hold / yoked-hold, events none / mu_0.1 / mu_0.05 / push_1.0, seeds 0-2.

**Status: 24 of 60 runs.** Seed 0 is complete (20 runs); seed 1 has none, always, oracle-latch and surprisal-hold
for event `none`. The editor crashed natively at 19:02 (in `ArticulationBody.set_jointForce`) during
`unity_yoked-hold_none_s1`; the remaining runs will be resumed (finished runs are kept).

- `runs/<run_id>/`: `per_env.csv` (columns of `isaac/closed_loop_summary.py`), `alarms.csv`, `args.json`.
- `timing/`: one timing arm (surprisal-hold, mu_0.1, seed 0), ~5 min.

Summary (Linux): `python isaac/closed_loop_summary.py experiments/w8_closed_loop/unity`
