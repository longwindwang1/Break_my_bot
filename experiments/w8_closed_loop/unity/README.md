# Experiment 1, Unity side (docs/unity_handoff.md §13) — PARTIAL

Run: `BMB/Eval/Experiment 1 (closed loop)` (`unity/Assets/Scripts/Editor/ClosedLoopEval.cs`), started 2026-12-10 17:15.
v1 + v2, 128 robots per policy, 1000 policy steps, event at step 250, flat + random-rough tiles (flat share 0.5),
arms none / always / oracle-latch / surprisal-hold / yoked-hold, events none / mu_0.1 / mu_0.05 / push_1.0, seeds 0-2.

**Status: 44 of 60 runs.** Seeds 0 and 1 are complete (40 runs). Seed 2 has `none`, `always`, `oracle-latch` and 
`surprisal-hold` for event `none`. Missing: `yoked-hold` for `none`, and all five arms for `mu_0.1`, `mu_0.05` and `push_1.0` 
at seed 2. The resumed run (`BMB/Eval/Experiment 1: resume`) ended when the Unity editor exited on 2026-12-11 08:24 
(no crash report). Finished runs are kept; the rest will be resumed.

- `runs/<run_id>/`: `per_env.csv` (columns of `isaac/closed_loop_summary.py`), `alarms.csv`, `args.json`.
- `timing/`: one timing arm (surprisal-hold, mu_0.1, seed 0), ~5 min.

Summary (Linux): `python isaac/closed_loop_summary.py experiments/w8_closed_loop/unity`
