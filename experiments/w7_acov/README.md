# W7 (reduced): whitened residuals (A_cov) vs the deployed diagonal surprisal (A)

**Status (2026-12-10).** The code and this plan are committed before any run. The runs wait for the GPU, after
experiment 1. **Results:** none yet.

The JEPA latent model of W7 was dropped on 2026-12-10, so it was never trained to full length. The reasons are in
`../w7_jepa_wm/README.md`: at 20k iterations it detected 0.29 of the key events against A's 0.83, and its encoder
gave joint velocities, where slipping shows, only 3 % of its sensitivity. What remains of W7 is its cheapest control,
which needs no new model.

## Question
The deployed world model (A) scores surprise as a weighted sum of per-dimension z² of the standardized
residual (`norm joints clip 25`). Those dimensions are correlated (the joints of one leg move together), so a sum of z²
counts one correlated deviation several times, and normal gait variation can look surprising.
**A_cov** whitens z with its covariance before the sum (Mahalanobis, `models/world_model/evaluate.py::whitening`):
- the covariance is estimated on the held-out val envs of the dynamics training split (`w4_train_nominal`, normal
  physics), never on a calibration or test split;
- weightings `maha_all` (all 33 state dims) and `maha_joints` (the joint dims, as A's best weighting);
- same model, same CUSUM and spike detector, same false-alarm budget: only the score changes.

**Hint from the November pipeline check.** This was one model and no paired test: `../w7_jepa_wm/pilots/report_A_pipeline_check.json`.

| `w7_events_test` / `w6_ice_test` | A | A_cov |
|---|---:|---:|
| key events detected within 2 s | 0.833 | 0.845 |
| v2, μ → 0.1, within 2 s | 0.813 | 0.856 |
| v2, single foot μ → 0.05 | 0.283 | 0.270 |
| falls on visible / hidden ice with an alarm within 1 s | 46 % / 45 % | 56 % / 49 % |
| false alarms per 10 min on unseen terrain (`w6_geo_test`), v2 | 1.49 | 1.67 |

## Protocol
The W7 protocol is in `../w7_jepa_wm/README.md` "Protocol" and is unchanged:
- **Selection.** Each detector's grid (statistic, weighting, clip, CUSUM k) is chosen on `w4_clean`, `w4_events` and
  `w4_events_pits` only. A chooses among 16 diagonal configurations × 4 k, and A_cov among 4 Mahalanobis
  configurations × 4 k.
- **Report.** Splits never used for a choice: `w7_events_test`, `w7_events_pits_test`, `w6_ice_test`, `w6_geo_test`.
- **Models.** Three trained ensembles:
  - A = the deployed run `logs/wm/2026-11-07_22-45-27_w4_wm_nominal` (seed 0);
  - A@s1 and A@s2 are retrained with the same settings and seeds 1 and 2.

  Each of them gives an A and an A_cov detector.
- **Paired comparison.**
  - Events: per env, the hit (alarm within 2 s), averaged over the 3 seeds.
  - Ice: per fall.
  - Bootstrap over envs or falls (`compare.py` summary).
  - The primary metric uses a stratified bootstrap (`strat_paired_boot`): envs are resampled within each
    (policy, key event) cell, and cells are averaged without weights, as `key_detect_2s` is.

## Decision rule (fixed before the runs)
A_cov replaces A in the deployed monitor only if all of these hold:
1. **Primary.** Key-event detection within 2 s on `w7_events_test`, A_cov − A, averaged over the 3 seeds: the lower
   bound of the 95 % stratified paired bootstrap CI is > 0. Key events are μ → 0.1, μ → 0.05, a single foot
   μ → 0.05, and pushes of 0.5 and 1.0 m/s, for v1 and v2.
2. **False-alarm guardrails, per policy.**
   - On `w4_clean` half B: at most 2 × the target, as the selection rule.
   - On `w6_geo_test`, unseen terrain: the 3-seed mean is at most 1.25 × A's.
3. **Reported but not decisive:**
   - detection per event;
   - falls on visible / hidden / no ice with an alarm within 1 s (paired per fall);
   - the alarm ratio on deceived vs truthful pits;
   - fall-head AUROC and ghost-path error, which should be identical because the model is the same.

If A_cov passes, deploying it is a separate step:
- the whitening matrix goes into the yaml's `world_model.surprisal`;
- `OnlineMonitor` gets whitening support;
- the Unity `SurprisalDetector` gets the port, and Unity re-estimates W and recalibrates on its own clean runs, since
  its residuals differ from Isaac's;
- the ONNX does not change, because whitening happens after the model.

Experiment 1 keeps using A unless it is re-run.

## Run
```
experiments/w7_acov/run_all.sh                 # train (2 x ~38 min) + report (3 x ~25-30 min) + summary; resumable
experiments/w7_acov/run_all.sh summary         # tables and paired tests only
```
- Logs go to `logs/`.
- Outputs:
  - `models/<A | A@s1 | A@s2>/{selection,report}.json` and `arrays.npz`;
  - `results.json`;
  - `detection_vs_false_alarms.png`, `event_traces.png`.

**Checks.**
- On seed 0, A must select the deployed `norm joints clip 25 k 1` and reproduce key detection 0.833.
- A_cov may differ slightly from the November 0.845, because the whitening subsample now has a fixed seed
  (`whitening(seed=0)`). Before, it came from the unseeded global stream.
