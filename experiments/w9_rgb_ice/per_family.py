"""Descriptive (not part of the decision rule): TinySeg pixel metrics per appearance family and frame kind.

    env -u PYTHONPATH ~/miniforge3/envs/env_isaaclab/bin/python experiments/w9_rgb_ice/per_family.py \
        --run logs/rgb_ice/<run> --splits logs/rgb_data/val logs/rgb_data/test logs/rgb_data/test_appearance
    -> experiments/w9_rgb_ice/per_family.json + a table on stdout
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from models.rgb_ice.data import RgbSplit
from models.rgb_ice.model import load_model
from models.rgb_ice.train import seg_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    model, _ = load_model(Path(args.run) / "model.pt")
    out = {}
    for s in args.splits:
        sp = RgbSplit(s)
        rgb, lab = sp.images()
        groups = defaultdict(list)
        for n, fr in enumerate(sp.frames):
            groups[(fr.get("appearance", "?"), fr["kind"])].append(n)
        for (fam, kind), idx in sorted(groups.items()):
            idx = np.asarray(idx)
            m = seg_metrics(model, rgb[idx], lab[idx], "cpu")
            key = f"{sp.manifest['split']}/{fam}/{kind}"
            out[key] = {"frames": int(len(idx)), "ice_iou": m["ice_iou"], "ice_precision": m["ice_precision"],
                        "ice_recall": m["ice_recall"], "ice_share": float((np.asarray(lab[idx]) == 1).mean())}
            print(f"{key:40s} n {len(idx):5d}  ice share {out[key]['ice_share']:.3f}  IoU {m['ice_iou']:.3f}  "
                  f"P {m['ice_precision']:.3f}  R {m['ice_recall']:.3f}", flush=True)
    (Path(__file__).resolve().parent / "per_family.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
