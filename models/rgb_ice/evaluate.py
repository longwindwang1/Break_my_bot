"""Evaluate the RGB-ice model against the colour-threshold baseline, the privileged ice flag and no ice channel.

  ~/miniforge3/envs/env_isaaclab/bin/python -m models.rgb_ice.evaluate --run logs/rgb_ice/<run> \
      --train logs/rgb_data/train --val logs/rgb_data/val --test logs/rgb_data/test logs/rgb_data/test_appearance \
      --out experiments/w9_rgb_ice

Per test split:
- pixels: ice IoU / precision / recall of TinySeg and of the colour threshold (HSV box fitted on the training split);
- BEV, on walking episodes, terrain_risk window points against the true visible-ice codes, by forward distance:
  "now" = points observed in the current frame (P from the image); "memory" = the fused ice channel the risk model
  gets (models/rgb_ice/project.py; unseen = 0); F1 at the threshold (TinySeg: chosen on the val split, the max F1 at
  0.75-1.2 m of the memory channel; colour: binary), AUROC of TinySeg's P;
- slowdown agreement: the deployed terrain-risk model and rule (yaml terrain_risk.slowdown, v1 ice_excess / v2 total)
  on every walking frame with the ice channel from TinySeg / colour / none, against the privileged channel;
- paired bootstraps over walking episodes: TinySeg - colour (memory F1 at 0.75-1.2 m; slowdown agreement).
-> <out>/results.json, <out>/summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from isaac.interface import load_interface
from models.terrain_risk.evaluate import corridor_mask
from models.terrain_risk.model import load_risk_model
from models.terrain_risk.patches import cond_vector, load_risk_layout
from models.world_model.dataset import quat_yaw

from .camera import load_camera
from .data import RgbSplit, pose
from .model import load_model
from .project import IceMemory, observe, window_forward_m, window_points
from .train import predict, seg_metrics

BANDS = {"behind_0.75": (-1.31, 0.75), "0.75-1.2": (0.75, 1.2), "1.2-2.0": (1.2, 2.0), "2.0-3.3": (2.0, 3.31)}
KEY_BAND = "0.75-1.2"
RISK_RUN = "logs/terrain_risk/2026-11-08_17-11-33_w6_ice_risk"


# --- colour threshold baseline --------------------------------------------------------------------------------
def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    x = np.asarray(rgb, np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-9), 0)
    return np.stack([h, s, mx], -1)


class ColourThreshold:
    """Ice if the pixel's hue is within hw of hc (circular), saturation >= s_min and value >= v_min."""

    GRID = {"hc": np.linspace(0, 1, 24, endpoint=False), "hw": [0.04, 0.08, 0.12], "s_min": [0.05, 0.15, 0.3, 0.45],
            "v_min": [0.2, 0.4, 0.6, 0.75]}

    def __init__(self, hc=0.58, hw=0.08, s_min=0.15, v_min=0.4):
        self.p = {"hc": hc, "hw": hw, "s_min": s_min, "v_min": v_min}

    @staticmethod
    def _mask(hsv, hc, hw, s_min, v_min):
        dh = np.abs(hsv[..., 0] - hc)
        dh = np.minimum(dh, 1 - dh)
        return (dh <= hw) & (hsv[..., 1] >= s_min) & (hsv[..., 2] >= v_min)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        return self._mask(rgb_to_hsv(rgb), **self.p).astype(np.float32)

    @classmethod
    def fit(cls, rgb: np.ndarray, lab: np.ndarray, pixels: int = 500_000, seed: int = 0) -> ColourThreshold:
        rng = np.random.default_rng(seed)
        fi = np.sort(rng.choice(len(rgb), min(len(rgb), 400), replace=False))
        x, y = np.asarray(rgb[fi]).reshape(-1, 3), np.asarray(lab[fi]).reshape(-1)
        sel = rng.choice(len(y), min(pixels, len(y)), replace=False)
        hsv, ice = rgb_to_hsv(x[sel]), y[sel] == 1
        best, arg = -1.0, None
        for hc in cls.GRID["hc"]:
            for hw in cls.GRID["hw"]:
                for s in cls.GRID["s_min"]:
                    for v in cls.GRID["v_min"]:
                        m = cls._mask(hsv, hc, hw, s, v)
                        iou = (m & ice).sum() / max(1, (m | ice).sum())
                        if iou > best:
                            best, arg = iou, (hc, hw, s, v)
        out = cls(*arg)
        out.p = {k: float(v) for k, v in out.p.items()}
        out.train_iou = float(best)
        return out


# --- BEV ------------------------------------------------------------------------------------------------------
def auroc(score: np.ndarray, y: np.ndarray) -> float:
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            ranks[order[st:st + c]] = st + (c + 1) / 2
    n1 = y.sum()
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def f1(pred: np.ndarray, y: np.ndarray) -> float:
    tp, fp, fn = (pred & y).sum(), (pred & ~y).sum(), (~pred & y).sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def walk_bev(split: RgbSplit, prob_ice: dict[str, list], cam, lay, mem_cfg: dict) -> dict:
    """Per method: per walking frame, the current observation P and the memory P at every window point.
    prob_ice[method][n]: probability map (any resolution covering the image) of walking frame n.
    -> {"gt": [F, ny, nx] bool, "episode": [F], "frame": [F], method: {"now": [F, ny, nx] (nan unseen), "mem": ...}}"""
    eps = split.walk_episodes()
    out = {"gt": [], "episode": [], "frame": [], "height": [], "cmd": [], "policy": []}
    out.update({m: {"now": [], "mem": []} for m in prob_ice})
    pol_ids = {p: i for i, p in enumerate(load_interface()["world_model"]["policies"])}
    for e, frames in enumerate(eps):
        mems = {m: IceMemory(mem_cfg["res"], mem_cfg["max_age_s"]) for m in prob_ice}
        for n in frames:
            fr = split.frames[n]
            bp, _ = pose(fr["base"])
            yaw = float(quat_yaw(np.asarray(fr["base"]["quat_wxyz"])))
            heights = np.asarray(fr["window"]["height"], np.float64)
            pts = window_points(bp[0], bp[1], yaw, heights, lay)
            cp, cR = pose(fr["camera"])
            occ = np.asarray(fr["window"]["occluded"], bool)
            for m, maps in prob_ice.items():
                p, rng, seen = observe(cam, cp, cR, pts, maps[n], occ)
                mems[m].update(pts, p, rng, seen, float(fr["t_s"]))
                out[m]["now"].append(p)
                out[m]["mem"].append(mems[m].read(pts))
            out["gt"].append(np.asarray(fr["window"]["ice"]) == 1)
            out["episode"].append(e)
            out["frame"].append(n)
            out["height"].append(heights)
            out["cmd"].append(fr["cmd"])
            out["policy"].append(pol_ids[fr["policy"]])
    res = {k: np.asarray(v) for k, v in out.items() if not isinstance(v, dict)}
    for m in prob_ice:
        res[m] = {k: np.asarray(v) for k, v in out[m].items()}
    return res


def band_masks(lay) -> dict[str, np.ndarray]:
    fwd = window_forward_m(lay)
    return {b: (fwd >= lo) & (fwd < hi) for b, (lo, hi) in BANDS.items()}


def select_threshold(bev: dict, method: str, lay) -> float:
    band = band_masks(lay)[KEY_BAND][None]
    p, y = bev[method]["mem"], bev["gt"]
    sel = np.broadcast_to(band, y.shape)
    pp, yy = np.nan_to_num(p[sel], nan=0.0), y[sel]
    cands = np.unique(np.round(np.concatenate([np.linspace(0.05, 0.95, 19), np.quantile(pp[pp > 0], np.linspace(0, 1, 21)) if (pp > 0).any() else []]), 4))
    scores = [(f1(pp > t, yy), -abs(t - 0.5), t) for t in cands]
    return float(max(scores)[2])


def bev_metrics(bev: dict, method: str, thr: float, lay) -> dict:
    out = {}
    y = bev["gt"]
    for b, m in band_masks(lay).items():
        sel = np.broadcast_to(m[None], y.shape)
        now, mem = bev[method]["now"][sel], bev[method]["mem"][sel]
        yy = y[sel]
        seen = np.isfinite(now)
        out[b] = {"points": int(sel.sum()), "ice_frac": float(yy.mean()) if len(yy) else float("nan"),
                  "observed_frac_now": float(seen.mean()) if len(seen) else float("nan"),
                  "f1_now": f1(now[seen] > thr, yy[seen]) if seen.any() else float("nan"),
                  "auroc_now": auroc(now[seen], yy[seen]) if seen.any() else float("nan"),
                  "f1_memory": f1(np.nan_to_num(mem, nan=0.0) > thr, yy),
                  "auroc_memory": auroc(np.nan_to_num(mem, nan=0.0), yy)}
    return out


# --- slowdown agreement ---------------------------------------------------------------------------------------
@torch.no_grad()
def slowdown(risk_model, heights: np.ndarray, ice: np.ndarray, cmd: np.ndarray, pid: np.ndarray, lay, chunk: int = 256) -> np.ndarray:
    """Deployed slowdown decisions [F] (yaml terrain_risk.slowdown) for windows heights / ice [F, ny, nx]."""
    slow = load_interface()["terrain_risk"]["slowdown"]
    pols = load_interface()["world_model"]["policies"]
    out = []
    for s in range(0, len(heights), chunk):
        sl = slice(s, s + chunk)
        h = torch.as_tensor(heights[sl] - heights[sl].mean(axis=(1, 2), keepdims=True), dtype=torch.float32)[:, None]
        ic = torch.as_tensor(ice[sl], dtype=torch.float32)[:, None]
        c = torch.as_tensor(cmd[sl], dtype=torch.float32)
        cond = cond_vector(c, torch.as_tensor(pid[sl]))
        r = risk_model(h, cond, ic)[:, 0]
        r0 = risk_model(h, cond, torch.zeros_like(ic))[:, 0]
        m = corridor_mask(c, lay)
        total = torch.where(m, r, 0).amax((1, 2)).numpy()
        excess = torch.where(m, r - r0, 0).amax((1, 2)).numpy()
        for k, p in enumerate(pid[sl]):
            pol = pols[int(p)]
            kind, thr = slow["trigger"][pol], slow["threshold"][pol]
            v = total[k] if kind == "total" else excess[k]
            out.append(bool(thr is not None and v > thr))
    return np.asarray(out)


def boot_episodes(ep: np.ndarray, stat, n: int = 2000, seed: int = 0) -> list[float]:
    """95 % CI of stat(sel) over episode resamples; stat takes a boolean/int index array of frames."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(ep)
    rows = {e: np.nonzero(ep == e)[0] for e in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        vals.append(stat(np.concatenate([rows[e] for e in pick])))
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))] if len(vals) else [float("nan")] * 2


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--train", nargs="+", required=True, help="splits the colour threshold is fitted on")
    p.add_argument("--val", nargs="+", required=True, help="splits the TinySeg threshold is chosen on")
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--risk_run", default=RISK_RUN)
    p.add_argument("--threshold", type=float, default=None, help="override the val-selected threshold")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    itf = load_interface()
    cam, lay, mem_cfg = load_camera(itf), load_risk_layout(itf), itf["rgb_ice"]["memory"]
    model, ck = load_model(Path(args.run) / "model.pt", args.device)
    risk_model, _ = load_risk_model(Path(args.risk_run) / "model.pt", "cpu")

    from .train import load_arrays

    trgb, tlab, _ = load_arrays(args.train)
    colour = ColourThreshold.fit(trgb, tlab)
    print(f"[rgb_eval] colour threshold {colour.p} (train ice IoU {colour.train_iou:.3f})", flush=True)

    def maps_for(split: RgbSplit, rgb: np.ndarray) -> dict[str, dict]:
        """Probability maps of the walking frames only (the BEV metrics need no others)."""
        walk = [n for e in split.walk_episodes() for n in e]
        if not walk:
            return {"tinyseg": {}, "colour": {}}
        probs = predict(model, np.asarray(rgb[np.asarray(walk)]), args.device)[:, 1]
        return {"tinyseg": dict(zip(walk, probs)), "colour": {n: colour(np.asarray(rgb[n])) for n in walk}}

    # threshold on val
    thr = args.threshold
    if thr is None:
        vs = RgbSplit(args.val[0])
        vrgb, _ = vs.images()
        vbev = walk_bev(vs, {"tinyseg": maps_for(vs, vrgb)["tinyseg"]}, cam, lay, mem_cfg)
        thr = select_threshold(vbev, "tinyseg", lay) if len(vbev["gt"]) else 0.5
    print(f"[rgb_eval] TinySeg threshold {thr:.4f}", flush=True)

    results = {"run": str(args.run), "checkpoint_iter": ck.get("iter"), "threshold": thr, "colour": colour.p,
               "colour_train_iou": colour.train_iou, "bands_m": BANDS, "splits": {}}
    for d in args.test:
        s = RgbSplit(d)
        rgb, lab = s.images()
        r = {"frames": len(s), "pixels": {"tinyseg": seg_metrics(model, rgb, lab, args.device)}}
        cm = maps_for(s, rgb)
        tp = fp = fn = 0
        for n in range(len(s)):  # pooled over all pixels, as TinySeg's
            pr, y = colour(np.asarray(rgb[n])) > 0.5, np.asarray(lab[n]) == 1
            tp, fp, fn = tp + int((pr & y).sum()), fp + int((pr & ~y).sum()), fn + int((~pr & y).sum())
        r["pixels"]["colour"] = {"ice_iou": tp / max(1, tp + fp + fn), "ice_precision": tp / max(1, tp + fp),
                                 "ice_recall": tp / max(1, tp + fn)}
        bev = walk_bev(s, cm, cam, lay, mem_cfg)
        if len(bev["gt"]):
            r["bev"] = {"tinyseg": bev_metrics(bev, "tinyseg", thr, lay), "colour": bev_metrics(bev, "colour", 0.5, lay)}
            band = np.broadcast_to(band_masks(lay)[KEY_BAND][None], bev["gt"].shape)
            ep = bev["episode"]

            def band_f1(method, t):
                def stat(idx):
                    mm = np.nan_to_num(bev[method]["mem"][idx], nan=0.0)[band[idx]]
                    return f1(mm > t, bev["gt"][idx][band[idx]])
                return stat

            diff = lambda idx: band_f1("tinyseg", thr)(idx) - band_f1("colour", 0.5)(idx)  # noqa: E731
            allf = np.arange(len(ep))
            r["paired_memory_f1_key_band"] = {"diff": diff(allf), "ci95": boot_episodes(ep, diff), "episodes": int(len(np.unique(ep)))}
            # slowdown decisions
            ice_ch = {"privileged": bev["gt"].astype(np.float32),
                      "tinyseg": (np.nan_to_num(bev["tinyseg"]["mem"], nan=0.0) > thr).astype(np.float32),
                      "colour": (np.nan_to_num(bev["colour"]["mem"], nan=0.0) > 0.5).astype(np.float32),
                      "none": np.zeros_like(bev["gt"], np.float32)}
            dec = {k: slowdown(risk_model, bev["height"], v, bev["cmd"], bev["policy"], lay) for k, v in ice_ch.items()}
            agree = {k: float((dec[k] == dec["privileged"]).mean()) for k in ("tinyseg", "colour", "none")}
            r["slowdown"] = {"rate": {k: float(v.mean()) for k, v in dec.items()}, "agreement_with_privileged": agree,
                             "privileged_slow_recall": {k: float((dec[k] & dec["privileged"]).sum() / max(1, dec["privileged"].sum()))
                                                        for k in ("tinyseg", "colour", "none")}}
            ad = lambda idx: float((dec["tinyseg"][idx] == dec["privileged"][idx]).mean() - (dec["colour"][idx] == dec["privileged"][idx]).mean())  # noqa: E731
            r["paired_slowdown_agreement"] = {"diff": ad(allf), "ci95": boot_episodes(ep, ad)}
        results["splits"][Path(d).name] = r
        print(f"[rgb_eval] {Path(d).name}: {json.dumps({k: r[k] for k in r if k in ('pixels', 'paired_memory_f1_key_band')}, default=float)}", flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    write_summary(out / "summary.md", results)
    print(f"[rgb_eval] wrote {out / 'results.json'}")


def write_summary(path: Path, res: dict):
    L = [f"# RGB-ice evaluation\n", f"run `{res['run']}`, TinySeg threshold {res['threshold']:.3f} (val), colour box {res['colour']}\n"]
    for name, r in res["splits"].items():
        L.append(f"## {name} ({r['frames']} frames)\n")
        L.append("| pixels | ice IoU | precision | recall |\n|---|---:|---:|---:|")
        for m in ("tinyseg", "colour"):
            x = r["pixels"].get(m, {})
            if x:
                L.append(f"| {m} | {x['ice_iou']:.3f} | {x['ice_precision']:.3f} | {x['ice_recall']:.3f} |")
        if "bev" in r:
            L.append("\n| BEV band (m ahead) | ice share | observed now | TinySeg F1 now | TinySeg F1 memory | TinySeg AUROC memory | colour F1 memory |")
            L.append("|---|---:|---:|---:|---:|---:|---:|")
            for b in BANDS:
                t, c = r["bev"]["tinyseg"][b], r["bev"]["colour"][b]
                L.append(f"| {b} | {t['ice_frac']:.3f} | {t['observed_frac_now']:.2f} | {t['f1_now']:.3f} | {t['f1_memory']:.3f} | "
                         f"{t['auroc_memory']:.3f} | {c['f1_memory']:.3f} |")
            pf = r["paired_memory_f1_key_band"]
            L.append(f"\nMemory F1 at {KEY_BAND} m, TinySeg - colour: {pf['diff']:+.3f} (95 % CI {pf['ci95'][0]:+.3f} .. {pf['ci95'][1]:+.3f}, "
                     f"{pf['episodes']} episodes)\n")
            sd = r["slowdown"]
            L.append("| slowdown (deployed rule) | rate | agreement with privileged | privileged slowdowns kept |\n|---|---:|---:|---:|")
            L.append(f"| privileged | {sd['rate']['privileged']:.3f} | 1 | 1 |")
            for k in ("tinyseg", "colour", "none"):
                L.append(f"| {k} | {sd['rate'][k]:.3f} | {sd['agreement_with_privileged'][k]:.3f} | {sd['privileged_slow_recall'][k]:.3f} |")
            pa = r["paired_slowdown_agreement"]
            L.append(f"\nAgreement, TinySeg - colour: {pa['diff']:+.3f} (95 % CI {pa['ci95'][0]:+.3f} .. {pa['ci95'][1]:+.3f})\n")
    path.write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
