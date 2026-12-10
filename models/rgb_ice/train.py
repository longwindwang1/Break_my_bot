"""Train TinySeg on RGB-ice splits (CPU by default: ~25 min for 20k frames x 30 epochs on 8 threads).

  ~/miniforge3/envs/env_isaaclab/bin/python -m models.rgb_ice.train --data logs/rgb_data/train --val logs/rgb_data/val \
      --name w9_rgb [--epochs 30 --device cpu --threads 8]
-> logs/rgb_ice/<time>_<name>/{model.pt (best val ice IoU), history.json, run_info.json}

Loss: class-weighted cross-entropy at full image resolution (logits upsampled bilinearly), so thin far-away ice
rows are supervised. Weights: (class pixel frequency)^-1/2, normalized to mean 1. Augmentation: photometric only
(brightness, contrast, saturation, a small hue shift, noise); the scene randomization itself comes from the
generator, and geometry must stay as rendered because the projection uses the true camera model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from isaac.interface import INTERFACE_PATH, REPO_ROOT, load_interface

from .data import RgbSplit
from .model import TinySeg

N_CLASSES = 3


def git_hash() -> str:
    from models.world_model.train import git_hash as gh

    return gh()


def load_arrays(dirs: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    rgbs, labs, fams = [], [], []
    for d in dirs:
        s = RgbSplit(d)
        r, lab = s.images()
        rgbs.append(r)
        labs.append(lab)
        fams += [fr.get("appearance", "") for fr in s.frames]
    if len(rgbs) == 1:
        return rgbs[0], labs[0], fams
    return np.concatenate(rgbs), np.concatenate(labs), fams


def to_tensor(rgb: np.ndarray, idx: np.ndarray, dev: str) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb[np.sort(idx)])).to(dev).permute(0, 3, 1, 2).float() / 255.0


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    B = x.shape[0]
    r = lambda lo, hi: lo + (hi - lo) * torch.rand(B, 1, 1, 1, generator=g, device=x.device)  # noqa: E731
    x = x * r(0.7, 1.3)                                              # brightness
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * r(0.75, 1.25) + m                                   # contrast
    grey = x.mean(dim=1, keepdim=True)
    x = (x - grey) * r(0.7, 1.3) + grey                               # saturation
    shift = r(-0.03, 0.03)                                            # small hue shift: rotate the chroma plane
    c, s = torch.cos(2 * np.pi * shift), torch.sin(2 * np.pi * shift)
    k = 1 / 3
    rr, gg, bb = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    # Rodrigues rotation about the grey axis (1, 1, 1) / sqrt(3)
    a, b_ = c + (1 - c) * k, (1 - c) * k - s * np.sqrt(k)
    d = (1 - c) * k + s * np.sqrt(k)
    x = torch.cat([a * rr + b_ * gg + d * bb, d * rr + a * gg + b_ * bb, b_ * rr + d * gg + a * bb], 1)
    x = x + 0.02 * torch.randn(x.shape, generator=g, device=x.device) * r(0, 1)
    return x.clamp(0, 1)


def class_weights(lab: np.ndarray, sample: int = 2000, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(lab), min(sample, len(lab)), replace=False)
    cnt = np.bincount(np.asarray(lab[np.sort(idx)]).ravel(), minlength=N_CLASSES)[:N_CLASSES].astype(np.float64) + 1
    w = (cnt / cnt.sum()) ** -0.5
    return torch.tensor(w / w.mean(), dtype=torch.float32)


def loss_fn(logits: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    up = F.interpolate(logits, size=y.shape[-2:], mode="bilinear", align_corners=False)
    return F.cross_entropy(up, y, weight=w)


@torch.no_grad()
def predict(model: TinySeg, rgb: np.ndarray, dev: str, batch: int = 64) -> np.ndarray:
    """Class probabilities at the model's output resolution: [N, C, H/4, W/4] float32."""
    model.eval()
    out = []
    for s in range(0, len(rgb), batch):
        out.append(torch.softmax(model(to_tensor(rgb, np.arange(s, min(s + batch, len(rgb))), dev)), 1).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def seg_metrics(model: TinySeg, rgb: np.ndarray, lab: np.ndarray, dev: str, batch: int = 64) -> dict:
    """Pixel confusion at full resolution (probabilities upsampled bilinearly, argmax)."""
    model.eval()
    conf = np.zeros((N_CLASSES, N_CLASSES), np.int64)
    for s in range(0, len(rgb), batch):
        idx = np.arange(s, min(s + batch, len(rgb)))
        logits = model(to_tensor(rgb, idx, dev))
        pred = F.interpolate(logits, size=lab.shape[1:], mode="bilinear", align_corners=False).argmax(1).cpu().numpy()
        y = np.asarray(lab[idx])
        conf += np.bincount(y.ravel().astype(np.int64) * N_CLASSES + pred.ravel(), minlength=N_CLASSES**2).reshape(N_CLASSES, N_CLASSES)
    iou = [float(conf[c, c] / max(1, conf[c].sum() + conf[:, c].sum() - conf[c, c])) for c in range(N_CLASSES)]
    return {"iou": iou, "ice_iou": iou[1], "ice_precision": float(conf[1, 1] / max(1, conf[:, 1].sum())),
            "ice_recall": float(conf[1, 1] / max(1, conf[1].sum())), "pixels": int(conf.sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", nargs="+", required=True, help="training split dirs")
    p.add_argument("--val", nargs="+", required=True, help="validation split dirs (model selection)")
    p.add_argument("--name", default="rgb_ice")
    p.add_argument("--epochs", type=float, default=30.0)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--val_every", type=int, default=0, help="iterations between validations (0: once per epoch)")
    p.add_argument("--val_frames", type=int, default=2000, help="cap on validation frames (evenly spaced)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out_root", default=str(REPO_ROOT / "logs" / "rgb_ice"))
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = args.device
    g = torch.Generator(device=dev).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    rgb, lab, _ = load_arrays(args.data)
    vrgb, vlab, _ = load_arrays(args.val)
    vsel = np.linspace(0, len(vrgb) - 1, min(args.val_frames, len(vrgb))).round().astype(int)
    vrgb, vlab = np.asarray(vrgb[vsel]), np.asarray(vlab[vsel])
    w = class_weights(lab, seed=args.seed).to(dev)
    model = TinySeg(n_classes=N_CLASSES).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    iters = max(1, int(args.epochs * len(rgb) / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=iters, pct_start=0.1)
    val_every = args.val_every or max(1, len(rgb) // args.batch)

    run = Path(args.out_root) / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}_{args.name}"
    run.mkdir(parents=True, exist_ok=True)
    itf_sha = hashlib.sha256(INTERFACE_PATH.read_bytes()).hexdigest()
    info = {"args": vars(args), "git": git_hash(), "train_frames": int(len(rgb)), "val_frames": int(len(vrgb)),
            "class_weights": w.cpu().tolist(), "robot_interface_sha256": itf_sha,
            "rgb_ice_sha256": hashlib.sha256(json.dumps(load_interface()["rgb_ice"], sort_keys=True).encode()).hexdigest()}
    model_config = {"n_classes": N_CLASSES}
    history, best = [], -1.0
    t0 = time.time()
    for it in range(1, iters + 1):
        model.train()
        idx = rng.integers(0, len(rgb), args.batch)
        x = augment(to_tensor(rgb, idx, dev), g)
        y = torch.from_numpy(np.ascontiguousarray(lab[np.sort(idx)])).to(dev).long()
        loss = loss_fn(model(x), y, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it % val_every == 0 or it == iters:
            m = seg_metrics(model, vrgb, vlab, dev)
            history.append({"iter": it, "loss": float(loss), "elapsed_s": round(time.time() - t0, 1), **m})
            print(f"[rgb_ice] it {it}/{iters} loss {float(loss):.4f} val ice IoU {m['ice_iou']:.4f} "
                  f"(P {m['ice_precision']:.3f} R {m['ice_recall']:.3f}) {time.time() - t0:.0f} s", flush=True)
            if m["ice_iou"] > best:
                best = m["ice_iou"]
                torch.save({"state_dict": model.state_dict(), "model_config": model_config, "iter": it, "val": m, **info},
                           run / "model.pt")
            (run / "history.json").write_text(json.dumps(history, indent=1))
    ck = torch.load(run / "model.pt", weights_only=False)
    (run / "run_info.json").write_text(json.dumps({k: v for k, v in ck.items() if k != "state_dict"}, indent=1, default=str))
    print(f"[rgb_ice] best val ice IoU {best:.4f} -> {run / 'model.pt'}")


if __name__ == "__main__":
    main()
