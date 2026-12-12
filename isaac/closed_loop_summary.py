"""Experiment 1 summary: closed-loop arms (isaac/eval_risk_slowdown.py --run_id, or Unity's BMB/Eval/Experiment 1)
-> tables, paired bootstrap against the baselines, Holm-corrected pre-registered tests, figures. Pure numpy, no Isaac.

Input: run directories <root>/runs/<run_id>/ with per_env.csv or per_env.csv.gz (one row per env) and args.json
(steps, event_step). A run holds every event (Isaac) or one event (Unity: one run per arm, event and seed; the
single-event runs of an arm and seed are concatenated, merge_event_runs).
per_env.csv columns (the same for Isaac and Unity):
  run_id, engine (isaac | unity), terrain, seed, mode, response, hold_s, latency, policy (v1 | v2), env, event,
  alive_at_event (no episode end before the event), fell_after_event (the episode containing the event ended in a
  fall), fall_step (-1 if none), post_steps, dist_post_m, cautious_steps_post (from the event to that episode's end),
  first_alarm_step (first world-model alarm in that window, -1 if none; the shadow monitor in arms that do not act
  on it), n_alarms_post, falls_total, dist_total_m, cautious_steps_total, alarms_total (whole run),
  falls_ice_none, falls_ice_visible, falls_ice_hidden (whole run; by the ice under the feet in the last second)

Event terrain (events_test): survival from the event to the end of its episode, on the envs alive at the event in
every arm of the table (per seed); env i sits on the same tile in every rollout seed, so the bootstrap unit is the
env index (outcomes averaged over seeds). Ice / geo terrain: falls per 100 m (whole run), bootstrap over envs.

  python isaac/closed_loop_summary.py experiments/w8_closed_loop/isaac [--out experiments/w8_closed_loop/isaac]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

W8_MODES = ("surprisal", "yoked", "oracle", "risk+surprisal")
INT_COLS = ("seed", "env", "alive_at_event", "fell_after_event", "fall_step", "post_steps", "cautious_steps_post",
            "first_alarm_step", "n_alarms_post", "falls_total", "cautious_steps_total", "alarms_total",
            "falls_ice_none", "falls_ice_visible", "falls_ice_hidden")
FLOAT_COLS = ("dist_post_m", "dist_total_m")
DT = 0.02
# pre-registered (README): {v1, v2} x {mu_0.1, mu_0.05} x these comparisons, Holm-corrected
PRIMARY = [("surprisal-hold", "none"), ("surprisal-hold", "yoked-hold")]
PRIMARY_EVENTS = ("mu_0.1", "mu_0.05")
EQUIV_MARGIN = 0.03  # v2 in Isaac: equivalence margin on the survival difference
ARM_ORDER = ["none", "always", "oracle-latch", "oracle-hold", "surprisal-hold", "surprisal-latch", "yoked-hold",
             "surprisal-reset", "random", "risk", "risk+surprisal-hold"]


def arm_label(r: dict) -> str:
    mode = r["mode"]
    if mode not in W8_MODES:
        return mode
    lab = f"{mode}-{r['response']}"
    if r["hold_s"] not in ("", None) and abs(float(r["hold_s"]) - 2.0) > 1e-6:
        lab += f"-{float(r['hold_s']):g}s"
    if str(r["latency"]) == "0":
        lab += "-lat0"
    return lab


def load_runs(root: Path) -> list[dict]:
    runs = []
    for f in sorted([*root.glob("runs/*/per_env.csv"), *root.glob("runs/*/per_env.csv.gz")]):
        with (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)) as fh:
            rows = list(csv.DictReader(fh))
        if not rows:
            continue
        a = json.loads((f.parent / "args.json").read_text()) if (f.parent / "args.json").exists() else {}
        cols = {k: np.array([int(r[k]) for r in rows]) for k in INT_COLS}
        cols.update({k: np.array([float(r[k]) for r in rows]) for k in FLOAT_COLS})
        cols["policy"] = np.array([r["policy"] for r in rows])
        cols["event"] = np.array([r["event"] for r in rows])
        r0 = rows[0]
        order = np.argsort(cols["env"])
        cols = {k: v[order] for k, v in cols.items()}
        runs.append({"run_id": r0["run_id"], "engine": r0["engine"], "terrain": r0["terrain"], "seed": int(r0["seed"]),
                     "label": arm_label(r0), "steps": int(a.get("steps", 1000)),
                     "event_step": int(a.get("event_step", 250)) if r0["terrain"] == "events_test" or r0["event"] else 0,
                     "cols": cols})
    return merge_event_runs(runs)


def merge_event_runs(runs: list[dict]) -> list[dict]:
    """Isaac writes one run per (arm, seed) holding every event; Unity's BMB/Eval/Experiment 1 writes one run per
    (arm, event, seed). Concatenate the single-event runs of an (arm, seed), ordered by event then robot, so that row i
    is the same (event, robot) in every arm of a seed; event_tables checks that pairing."""
    groups = defaultdict(list)
    for r in runs:
        groups[(r["terrain"], r["label"], r["seed"])].append(r)
    out = []
    for (terrain, label, seed), rs in groups.items():
        if len(rs) == 1:
            out.append(rs[0])
            continue
        events = [set(r["cols"]["event"].tolist()) for r in rs]
        if any(len(e) != 1 for e in events) or len({e.pop() for e in events}) != len(rs):
            raise ValueError(f"{terrain} {label} seed {seed}: several runs, but not one per event: "
                             + ", ".join(r["run_id"] for r in rs))
        if len({(r["steps"], r["event_step"]) for r in rs}) != 1:
            raise ValueError(f"{terrain} {label} seed {seed}: runs disagree on steps / event_step")
        rs = sorted(rs, key=lambda r: r["cols"]["event"][0])
        cols = {k: np.concatenate([r["cols"][k] for r in rs]) for k in rs[0]["cols"]}
        cols["env"] = np.arange(len(cols["env"]))
        out.append({**rs[0], "run_id": "+".join(r["run_id"] for r in rs), "cols": cols})
    return out


def boot_ci(per_env: np.ndarray, B: int = 4000, seed: int = 0) -> tuple[float, float, float, float]:
    """Mean of per-env values, 95 % bootstrap CI over envs, two-sided bootstrap p for mean != 0."""
    x = per_env[~np.isnan(per_env)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return float(x.mean()), float(lo), float(hi), max(p, 1.0 / B)


def key_seed(*parts) -> int:
    """A reproducible bootstrap seed per comparison (Python's hash() is salted per process)."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


# --- event terrain ---------------------------------------------------------------------------------------
def event_tables(runs: list[dict], horizon_s: tuple = (2.0, 5.0)) -> dict:
    arms = defaultdict(dict)  # label -> seed -> run
    for r in runs:
        arms[r["label"]][r["seed"]] = r
    seeds = sorted({s for a in arms.values() for s in a})
    labels = [a for a in ARM_ORDER if a in arms] + sorted(a for a in arms if a not in ARM_ORDER)
    first = next(iter(arms[labels[0]].values()))["cols"]
    N = len(first["env"])
    ev_step = next(iter(arms[labels[0]].values()))["event_step"]
    policy, event = first["policy"], first["event"]
    for a in labels:  # pairing: row i must be the same (policy, event) robot in every arm and seed
        for s, r in arms[a].items():
            c = r["cols"]
            if len(c["env"]) != N or not (np.array_equal(c["policy"], policy) and np.array_equal(c["event"], event)):
                raise ValueError(f"arm {a} seed {s} ({r['run_id']}): its robots do not pair with arm {labels[0]}")
    # comparison set per seed: alive at the event in every arm that has this seed
    common = {s: np.all([arms[a][s]["cols"]["alive_at_event"] == 1 for a in labels if s in arms[a]], axis=0) for s in seeds}

    def outcome(a: str, s: int, what: str) -> np.ndarray:
        c = arms[a][s]["cols"]
        fell = c["fell_after_event"] == 1
        if what == "survival":
            return (~fell).astype(float)
        tau = float(what.split("@")[1]) / DT
        return (~(fell & (c["fall_step"] - ev_step < tau))).astype(float)

    def per_env(a: str, what: str, base: str | None = None) -> np.ndarray:
        vals = np.full((len(seeds), N), np.nan)
        for i, s in enumerate(seeds):
            if s not in arms[a] or (base and s not in arms[base]):
                continue
            v = outcome(a, s, what) - (outcome(base, s, what) if base else 0.0)
            vals[i] = np.where(common[s], v, np.nan)
        with np.errstate(invalid="ignore"):
            return np.nanmean(vals, axis=0) if np.isfinite(vals).any() else np.full(N, np.nan)

    out = {"seeds": seeds, "arms": labels, "event_step": ev_step, "rows": [], "tests": [], "detection": []}
    events = list(dict.fromkeys(event.tolist()))
    for p in ("v1", "v2"):
        for e in events:
            m = (policy == p) & (event == e)
            for a in labels:
                row = {"policy": p, "event": e, "arm": a}
                for what in ["survival"] + [f"survival@{h:g}" for h in horizon_s]:
                    v = per_env(a, what)[m]
                    row[what] = float(np.nanmean(v))
                n_env = 0
                sums = defaultdict(float)
                for s in seeds:
                    if s not in arms[a]:
                        continue
                    c, k = arms[a][s]["cols"], m & common[s]
                    n_env += int(k.sum())
                    for key in ("fell_after_event", "dist_post_m", "post_steps", "cautious_steps_post", "n_alarms_post"):
                        sums[key] += float(c[key][k].sum())
                row["n"] = n_env
                row["falls_per_100m_post"] = 100 * sums["fell_after_event"] / max(sums["dist_post_m"], 1e-9)
                row["speed_post"] = sums["dist_post_m"] / max(sums["post_steps"] * DT, 1e-9)
                row["cautious_frac_post"] = sums["cautious_steps_post"] / max(sums["post_steps"], 1e-9)
                row["alarms_per_10min_post"] = sums["n_alarms_post"] / max(sums["post_steps"] * DT, 1e-9) * 600
                for base in ("none", "yoked-hold"):
                    if base in arms and a != base:
                        mean, lo, hi, pv = boot_ci(per_env(a, "survival", base)[m], seed=key_seed(p, e, a, base))
                        row[f"d_vs_{base}"] = [mean, lo, hi, pv]
                out["rows"].append(row)
            # detection by the world model (its own or shadow alarms) in the none arm
            if "none" in arms:
                fa, fell_before, fell_n, det2 = [], 0, 0, 0
                for s in seeds:
                    c = arms["none"][s]["cols"]
                    k = m & common[s]
                    fa.extend(c["first_alarm_step"][k].tolist())
                    fell = k & (c["fell_after_event"] == 1)
                    fell_n += int(fell.sum())
                    before = fell & ((c["first_alarm_step"] < 0) | (c["first_alarm_step"] > c["fall_step"]))
                    fell_before += int(before.sum())
                fa = np.array(fa)
                delay = fa[fa >= 0] - ev_step
                out["detection"].append({"policy": p, "event": e, "n": int(len(fa)),
                                         "detected_2s": float(((fa >= 0) & (fa - ev_step <= 100)).mean()) if len(fa) else None,
                                         "median_delay_steps": float(np.median(delay)) if len(delay) else None,
                                         "falls": fell_n, "falls_before_first_alarm": fell_before})
    # pre-registered tests
    tests = []
    for p in ("v1", "v2"):
        for e in PRIMARY_EVENTS:
            m = (policy == p) & (event == e)
            for a, b in PRIMARY:
                if a in arms and b in arms:
                    mean, lo, hi, pv = boot_ci(per_env(a, "survival", b)[m], seed=key_seed(p, e, a, b, "test"))
                    tests.append({"policy": p, "event": e, "arm": a, "vs": b, "diff": mean, "ci": [lo, hi], "p": pv})
    for t, adj in zip(tests, holm([t["p"] for t in tests]) if tests else []):
        t["p_holm"] = adj
        t["equivalent_within_3pp"] = bool(t["ci"][0] > -EQUIV_MARGIN and t["ci"][1] < EQUIV_MARGIN)
    out["tests"] = tests
    out["_per_env"] = per_env
    out["_arms"] = arms
    out["_policy"], out["_event"], out["_common"] = policy, event, common
    return out


# --- ice / geo terrain ---------------------------------------------------------------------------------------
def rate_tables(runs: list[dict], B: int = 2000) -> dict:
    arms = defaultdict(dict)
    for r in runs:
        arms[r["label"]][r["seed"]] = r
    labels = [a for a in ARM_ORDER if a in arms] + sorted(a for a in arms if a not in ARM_ORDER)
    seeds = sorted({s for a in arms.values() for s in a})
    any_run = next(iter(arms[labels[0]].values()))
    policy, N, T = any_run["cols"]["policy"], len(any_run["cols"]["env"]), any_run["steps"]
    rng = np.random.default_rng(0)
    rows = []
    for p in ("v1", "v2"):
        idx = np.nonzero(policy == p)[0]
        boots = rng.integers(0, len(idx), size=(B, len(idx)))

        def sums(a, key):  # [N] summed over the seeds the arm has
            return np.sum([arms[a][s]["cols"][key] for s in seeds if s in arms[a]], axis=0).astype(float)

        base = None
        if "none" in arms:
            bf, bd = sums("none", "falls_total")[idx], sums("none", "dist_total_m")[idx]
            base = (bf[boots].sum(1) / bd[boots].sum(1))
        for a in labels:
            f, d = sums(a, "falls_total")[idx], sums(a, "dist_total_m")[idx]
            ns = sum(s in arms[a] for s in seeds)
            row = {"policy": p, "arm": a, "seeds": ns, "falls": int(f.sum()), "falls_per_100m": 100 * f.sum() / d.sum(),
                   "speed": d.sum() / (len(idx) * ns * T * DT),
                   "cautious_frac": sums(a, "cautious_steps_total")[idx].sum() / (len(idx) * ns * T)}
            for kind in ("none", "visible", "hidden"):
                row[f"falls_per_100m_{kind}_ice"] = 100 * sums(a, f"falls_ice_{kind}")[idx].sum() / d.sum()
            if base is not None and a != "none":
                with np.errstate(divide="ignore", invalid="ignore"):  # a resample without baseline falls: dropped
                    rel = (f[boots].sum(1) / d[boots].sum(1)) / base - 1
                rel = rel[np.isfinite(rel)]
                row["rel_vs_none"] = [float((f.sum() / d.sum()) / (bf.sum() / bd.sum()) - 1), *np.percentile(rel, [2.5, 97.5]).tolist()]
            rows.append(row)
    return {"arms": labels, "seeds": seeds, "rows": rows}


# --- output ---------------------------------------------------------------------------------------------------
def pct(x: float) -> str:
    return "–" if x is None or x != x else f"{100 * x:.1f} %"


def fmt_d(d) -> str:
    if not d:
        return "–"
    m, lo, hi, _ = d
    return f"{100 * m:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def write_markdown(ev: dict | None, rates: dict | None, path: Path, title: str):
    L = [f"# {title}", ""]
    if ev:
        L += [f"Event terrain: seeds {ev['seeds']}, event at step {ev['event_step']}. Survival = no fall from the event "
              "to the end of its episode, on envs alive at the event in every arm. Δ = arm − baseline in "
              "percentage points, 95 % bootstrap CI over envs (paired, averaged over seeds).", ""]
        if ev["tests"]:
            L += ["**Pre-registered tests** (Holm over all rows)", "",
                  "| policy | event | arm | vs | Δ survival | 95 % CI | p | p (Holm) | within ±3 pp |", "|---|---|---|---|---:|---|---:|---:|---|"]
            for t in ev["tests"]:
                L.append(f"| {t['policy']} | {t['event']} | {t['arm']} | {t['vs']} | {100 * t['diff']:+.1f} | "
                         f"[{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}] | {t['p']:.4f} | {t['p_holm']:.4f} | "
                         f"{'yes' if t['equivalent_within_3pp'] else 'no'} |")
            L.append("")
        for p in ("v1", "v2"):
            L += [f"**{p}: survival after the event**", "",
                  "| event | arm | n | survival | @2 s | @5 s | Δ vs none | Δ vs yoked | falls/100 m after | speed after | cautious |",
                  "|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|"]
            for r in ev["rows"]:
                if r["policy"] != p:
                    continue
                L.append(f"| {r['event']} | {r['arm']} | {r['n']} | {pct(r['survival'])} | {pct(r['survival@2'])} | "
                         f"{pct(r['survival@5'])} | {fmt_d(r.get('d_vs_none'))} | {fmt_d(r.get('d_vs_yoked-hold'))} | "
                         f"{r['falls_per_100m_post']:.2f} | {r['speed_post']:.2f} | {pct(r['cautious_frac_post'])} |")
            L.append("")
        if ev["detection"]:
            L += ["**World-model detection in the none arm** (shadow monitor)", "",
                  "| policy | event | n | detected ≤ 2 s | median delay (steps) | falls | falls before the first alarm |",
                  "|---|---|---:|---:|---:|---:|---:|"]
            for d in ev["detection"]:
                L.append(f"| {d['policy']} | {d['event']} | {d['n']} | {pct(d['detected_2s'])} | "
                         f"{d['median_delay_steps'] if d['median_delay_steps'] is not None else '–'} | {d['falls']} | {d['falls_before_first_alarm']} |")
            L.append("")
    if rates:
        L += [f"Ice / geo terrain: seeds {rates['seeds']}; falls per 100 m over the whole run; Δ vs none relative, "
              "95 % bootstrap CI over envs.", "",
              "| policy | arm | falls | falls/100 m | Δ vs none | no ice | visible ice | hidden ice | speed | cautious |",
              "|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
        for r in rates["rows"]:
            d = r.get("rel_vs_none")
            ds = f"{100 * d[0]:+.0f} % [{100 * d[1]:+.0f}, {100 * d[2]:+.0f}]" if d else "–"
            L.append(f"| {r['policy']} | {r['arm']} | {r['falls']} | {r['falls_per_100m']:.2f} | {ds} | "
                     f"{r['falls_per_100m_none_ice']:.2f} | {r['falls_per_100m_visible_ice']:.2f} | "
                     f"{r['falls_per_100m_hidden_ice']:.2f} | {r['speed']:.2f} | {pct(r['cautious_frac'])} |")
        L.append("")
    path.write_text("\n".join(L))


def figures(ev: dict, out: Path, prefix: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms, policy, event, common = ev["_arms"], ev["_policy"], ev["_event"], ev["_common"]
    shown = [e for e in ("mu_0.1", "mu_0.05", "foot_0.05", "push_1.0", "none") if e in set(event.tolist())]
    labels = [a for a in ev["arms"] if a in ("none", "always", "oracle-latch", "surprisal-hold", "surprisal-latch", "yoked-hold", "surprisal-reset")]
    fig, axes = plt.subplots(2, len(shown), figsize=(3.2 * len(shown), 6), sharey="row", squeeze=False)
    any_run = next(iter(arms[labels[0]].values()))
    taus = np.arange(0, any_run["steps"] - ev["event_step"] + 1)
    for i, p in enumerate(("v1", "v2")):
        for j, e in enumerate(shown):
            ax = axes[i, j]
            m = (policy == p) & (event == e)
            for a in labels:
                surv = []
                for s, r in arms[a].items():
                    c, k = r["cols"], m & common[s]
                    ft = np.where(c["fell_after_event"][k] == 1, c["fall_step"][k] - ev["event_step"], 10**6)
                    surv.append((ft[None, :] > taus[:, None]).mean(1))
                ax.plot(taus * DT, np.mean(surv, 0), label=a, lw=1.4)
            ax.set_title(f"{p} · {e}", fontsize=9)
            ax.set_xlabel("s after the event", fontsize=8)
            ax.grid(alpha=0.3)
        axes[i, 0].set_ylabel("survival")
    axes[0, -1].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / f"{prefix}survival_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), squeeze=False)
    for i, p in enumerate(("v1", "v2")):
        ax = axes[0, i]
        for r in ev["rows"]:
            if r["policy"] == p and r["event"] in ("mu_0.1", "mu_0.05") and r["arm"] in labels:
                mk = "o" if r["event"] == "mu_0.1" else "s"
                ax.scatter(r["speed_post"], r["survival"], marker=mk, s=28)
                ax.annotate(r["arm"], (r["speed_post"], r["survival"]), fontsize=6, xytext=(3, 2), textcoords="offset points")
        ax.set_title(f"{p}: μ 0.1 (o), μ 0.05 (□)", fontsize=9)
        ax.set_xlabel("mean speed after the event (m/s)")
        ax.set_ylabel("survival after the event")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"{prefix}survival_vs_speed.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="directory with runs/<run_id>/per_env.csv")
    ap.add_argument("--out", default=None, help="output dir (default: root)")
    ap.add_argument("--no_figures", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f"no runs under {root}/runs")
    res = {}
    for terrain in sorted({r["terrain"] for r in runs}):
        rs = [r for r in runs if r["terrain"] == terrain]
        engine = rs[0]["engine"]
        title = f"Experiment 1 ({engine}, {terrain})"
        if terrain == "events_test" or rs[0]["event_step"] > 0:
            ev = event_tables(rs)
            write_markdown(ev, None, out / f"summary_{terrain}.md", title)
            if not args.no_figures:
                figures(ev, out, f"{terrain}_")
            res[terrain] = {k: v for k, v in ev.items() if not k.startswith("_")}
        else:
            rt = rate_tables(rs)
            write_markdown(None, rt, out / f"summary_{terrain}.md", title)
            res[terrain] = rt
        print((out / f"summary_{terrain}.md").read_text())
    (out / "summary.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
