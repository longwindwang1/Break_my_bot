# Experiment 1, Unity side (docs/unity_handoff.md §13)

Run: `BMB/Eval/Experiment 1 (closed loop)` (`unity/Assets/Scripts/Editor/ClosedLoopEval.cs`), started 2026-12-10 17:15.
v1 + v2, 128 robots per policy, 1000 policy steps, event at step 250, flat + random-rough tiles (flat share 0.5),
arms none / always / oracle-latch / surprisal-hold / yoked-hold, events none / mu_0.1 / mu_0.05 / push_1.0, seeds 0-2.

**Status: 60 of 60 runs, complete.** Two editor interruptions (a native crash in `ArticulationBody.set_jointForce` on 2026-12-10, 
an editor exit on 2026-12-11 08:24) were resumed; finished runs were kept and the rest re-run with the same paired draws.

- `runs/<run_id>/`: `per_env.csv` (columns of `isaac/closed_loop_summary.py`), `alarms.csv`, `args.json`.
- `timing/`: one timing arm (surprisal-hold, mu_0.1, seed 0), ~5 min.

Summary (Linux): `python isaac/closed_loop_summary.py experiments/w8_closed_loop/unity`
