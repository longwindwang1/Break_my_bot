"""TinySeg: a small segmentation net for the front camera (ground / visible ice / other).

Depthwise-separable encoder to 1/16 resolution, a 1/4-resolution skip and a light head; logits at 1/4 resolution.
42k parameters; at 320 x 180, 31 M MACs and 0.6 ms on one CPU thread in onnxruntime (i9-14900HX, measured
2026-12-10). Input: RGB in [0, 1]; the normalization is part of the model, so the ONNX takes raw [0, 1] pixels.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN = (0.5, 0.5, 0.5)
STD = (0.25, 0.25, 0.25)


def dws(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
                         nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class TinySeg(nn.Module):
    def __init__(self, n_classes: int = 3, widths: tuple[int, int, int, int] = (16, 32, 64, 96), head: int = 32):
        super().__init__()
        c = widths
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))
        self.stem = nn.Sequential(nn.Conv2d(3, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True))  # 1/2
        self.e2 = dws(c[0], c[1], 2)                                                    # 1/4
        self.e3 = nn.Sequential(dws(c[1], c[2], 2), dws(c[2], c[2], 1))                 # 1/8
        self.e4 = nn.Sequential(dws(c[2], c[3], 2), dws(c[3], c[3], 1), dws(c[3], c[3], 1))  # 1/16 (context)
        self.lat = nn.Conv2d(c[1], head, 1)
        self.top = nn.Conv2d(c[3], head, 1)
        self.head = nn.Sequential(dws(head, head, 1), nn.Conv2d(head, n_classes, 1))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """rgb [B, 3, H, W] in [0, 1] -> logits [B, n_classes, ceil(H / 4), ceil(W / 4)]."""
        x = (rgb - self.mean) / self.std
        f2 = self.e2(self.stem(x))
        f4 = self.e4(self.e3(f2))
        up = F.interpolate(self.top(f4), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.lat(f2) + up)


def load_model(path, device: str = "cpu") -> tuple[TinySeg, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = TinySeg(**ckpt.get("model_config", {})).to(device)
    m.load_state_dict(ckpt["state_dict"])
    return m.eval(), ckpt
