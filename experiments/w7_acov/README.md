# W7 (reduced): whitened residuals (A_cov) vs the deployed diagonal surprisal (A)

**Status (2026-12-10).** The code and this plan were committed before any run (4cd3fcd). The runs finished on
2026-12-10: [Results](#results).

- **A_cov passes the pre-registered decision rule.** Key detection is +1.4 pp [+0.7, +2.1], and both false-alarm
  guardrails hold.
- **A post-hoc check weakens the case.**
  - At the same false-alarm rate (1 per 10 min) the gain is about 0: −0.3 pp for v1, +1.0 for v2. It appears only
    above 1.5 per 10 min.
  - A_cov halves the alarm ratio on deceived vs truthful pits.
- **Not deployed.** Deploying is a separate step that needs the user's decision; see the recommendation.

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

## Results
3 ensembles (A = deployed seed 0, A@s1, A@s2). Each gives an A detector and an A_cov detector; all are in `results.json`
and `models/<name>/report.json`. Logs are in `logs/`.

**Checks.**
- Seed-0 A selects `norm joints clip 25 k 1` and reproduces key detection 0.833 on `w7_events_test`.
- Seed-0 A_cov reproduces the November 0.845, and the same ice numbers.
- All three seeds select the same configurations: A `norm joints clip 25 k 1`, A_cov `norm maha_joints clip 25 k 1`.
- Fall-head AUROC and ghost-path error are identical for A and A_cov, as they must be: it is the same model.

### Decision rule
| criterion | A | A_cov | result |
|---|---:|---:|---|
| 1. key detection within 2 s, `w7_events_test`, 3-seed mean | 0.825 | 0.839 | +0.0138, stratified 95 % CI [+0.0071, +0.0208] (10 cells, 2921 envs): **pass** |
| 2a. false alarms per 10 min, `w4_clean` half B, worst seed (limit 2.0) | v1 1.28, v2 0.61 | v1 1.46, v2 0.67 | **pass** |
| 2b. false alarms per 10 min, `w6_geo_test`, 3-seed mean (limit 1.25 × A) | v1 3.26, v2 1.62 | v1 3.80 (1.16 ×), v2 1.68 (1.04 ×) | **pass** |

Per seed, key detection is 0.833 → 0.845, 0.816 → 0.837 and 0.826 → 0.834.

### Reported, not decisive (3-seed mean, paired bootstrap 95 % CI)
| | A | A_cov | Δ |
|---|---:|---:|---|
| v1 μ 0.3, within 2 s | 0.270 | 0.328 | +0.058 [+0.015, +0.101] |
| v1 μ 0.1 | 0.931 | 0.959 | +0.027 [+0.007, +0.050] |
| v1 μ 0.05 | 0.935 | 0.959 | +0.024 [+0.007, +0.046] |
| v1 single foot μ 0.05 | 0.403 | 0.497 | **+0.094** [+0.051, +0.138] |
| v2 μ 0.3 | 0.061 | 0.037 | −0.024 [−0.040, −0.009] |
| v2 μ 0.1 | 0.815 | 0.847 | +0.032 [+0.014, +0.054] |
| v2 μ 0.05 | 0.936 | 0.940 | +0.004 [−0.012, +0.021] |
| v2 single foot μ 0.05 | 0.278 | 0.234 | **−0.044** [−0.080, −0.007] |
| pushes 0.5 / 1.0 (both policies) | 0.96–1.00 | same | 0 |
| ice falls with an alarm within 1 s: visible | 0.474 | 0.555 | +0.081 [+0.028, +0.137] |
| ice falls with an alarm within 1 s: hidden | 0.418 | 0.498 | +0.081 [+0.018, +0.150] |
| ice falls with an alarm within 1 s: no ice | 0.111 | 0.123 | +0.012 [−0.011, +0.035] |
| alarms per 10 min off ice, no fall (`w6_ice_test`) | 2.99 | 3.47 | +16 % |
| alarm ratio, deceived / truthful pits: v1 | 5.15 | **2.82** | |
| alarm ratio, deceived / truthful pits: v2 | 6.96 | **3.80** | |
| alarms per s on deceived pits, v1 / v2 | 0.205 / 0.173 | 0.130 / 0.093 | |

### Post-hoc check: matched false-alarm rate (`matched_fa.py`, `matched_fa.json`)
This check was not pre-registered. Criterion 1 compares each detector at its own calibrated operating point, and on
`w4_clean` half B those points differ: v1 runs at 1.14 false alarms per 10 min for A and at 1.30 for A_cov.

The script interpolates each detector's h-scaled curve (key detection vs half-B false alarms) at a common rate and
compares the two there:

| false alarms per 10 min | v1: A_cov − A (per seed) | v2: A_cov − A (per seed) |
|---|---|---|
| 0.75 | −0.020 (−0.027, n/a, −0.012) | +0.004 (−0.003, +0.013, +0.001) |
| **1.0 (the budget)** | **−0.003** (+0.004, −0.033, +0.021) | **+0.010** (+0.008, +0.014, +0.008) |
| 1.5 | +0.019 (+0.017, +0.019, +0.019) | +0.020 (+0.023, +0.017, +0.019) |
| 2.0 | +0.015 (+0.016, +0.013, +0.016) | +0.026 (+0.026, +0.026, +0.026) |

A_cov's curve is steeper:
- At the budget it is no better for v1 and about 1 pp better for v2.
- The consistent gain of 1.5–2.6 pp appears only at 1.5 false alarms per 10 min and above.
- So part of criterion 1's +1.4 pp comes from A_cov landing at a slightly higher false-alarm rate. The guardrails
  allowed that shift.
- The curves come from 9 h-scales and a half-B rate quantized by few alarms, so these numbers are coarse. They have no
  CIs.

### Interpretation
- **What whitening gains.** It stops counting one correlated deviation several times. That helps where the deviation
  is spread over uncorrelated dimensions: v1's single-foot slip, and the ice falls (+8 pp alarms within 1 s, visible
  and hidden).
- **What it loses.** It hurts where the deviation *is* a correlated pattern. A leg stepping into a hole the height scan
  did not show is one: deceived-pit alarms drop by 36 % (v1) and 46 % (v2), and the deceived / truthful ratio halves.
  v2's single-foot slip is another (−4.4 pp).
- **The game's deceptive-terrain tool** relies on that pit signal.

## Recommendation (the decision is the user's)
By the fixed rule A_cov qualifies. I recommend **not deploying it now**:
1. The post-hoc matched-false-alarm check shows almost no gain at the deployed budget.
2. Deploying costs a yaml change, `OnlineMonitor` whitening support, a Unity `SurprisalDetector` port and a Unity
   recalibration.
3. It halves the deceived-pit signal.
4. Experiment 1 showed that detection is not the bottleneck of the closed loop: alarms already come a median
   0.2–0.75 s after an all-feet μ drop, and few falls precede them.

The ice gain (+8 pp of falls with an alarm within 1 s) is the one real argument for A_cov. If ice alarms for the HUD or
the pilot matter more than deceived pits, deploy it with a budget re-check in Unity.

Either way, W7 ends here: the dropped JEPA and its cheapest control are both reported.
