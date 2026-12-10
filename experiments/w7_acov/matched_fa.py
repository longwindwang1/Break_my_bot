"""Post-hoc check (not part of the pre-registered rule): A_cov vs A at matched false-alarm rates.

The primary metric compares each detector at its own calibrated operating point, and those land at slightly different
false-alarm rates on w4_clean half B. Here each detector's h-scaled curve (report.json "fa_curve": key detection within
2 s on w7_events_test vs false alarms per 10 min on w4_clean half B) is interpolated in log false-alarm rate, and the two
are compared at the same rate, per policy and seed.

    python experiments/w7_acov/matched_fa.py   # -> experiments/w7_acov/matched_fa.json + a table on stdout
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ("A", "A@s1", "A@s2")
POLICIES = ("v1", "v2")
RATES = (0.75, 1.0, 1.5, 2.0)  # false alarms per 10 min; the budget is 1


def interp(curve: list, rate: float) -> float:
    c = sorted(curve, key=lambda r: r["false_alarms_per_10min"])
    x = np.log([max(r["false_alarms_per_10min"], 1e-3) for r in c])
    y = [r["key_detect_2s"] for r in c]
    lx = np.log(rate)
    return float(np.interp(lx, x, y)) if x[0] <= lx <= x[-1] else float("nan")


def main():
    out = {}
    for rate in RATES:
        for p in POLICIES:
            diffs = {}
            for m in MODELS:
                rep = json.loads((ROOT / "models" / m / "report.json").read_text())
                a, b = interp(rep[m]["fa_curve"][p], rate), interp(rep[m + "_cov"]["fa_curve"][p], rate)
                diffs[m] = {"A": a, "A_cov": b, "diff": b - a}
            mean = float(np.nanmean([d["diff"] for d in diffs.values()]))
            out[f"{p}@{rate}"] = {"per_seed": diffs, "mean_diff": mean}
            print(f"{p} at {rate:4.2f} FA/10 min: A_cov - A = {mean:+.3f}  (per seed "
                  + ", ".join(f"{d['diff']:+.3f}" for d in diffs.values()) + ")")
    (ROOT / "matched_fa.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
