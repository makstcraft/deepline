"""Tiny reel model: strip image -> bar left/right, fish x, fish-visible, confidence.

Height is collapsed early (4 conv blocks that pool only along height), then 1D
dilated convs run along the width. Three per-column heatmaps (bar left edge,
bar right edge, fish) are read out with a local soft-argmax, so positions are
sub-column accurate and the peak mass doubles as a confidence.

Input:  float32 (N, 3, 48, 256), BGR / 255.
Output: (N, 5) = bar_l, bar_r, fish (0..1 of width), fish_vis prob, confidence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

IN_H, IN_W = 48, 256


def block2d(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
                         nn.ReLU(inplace=True), nn.MaxPool2d((2, 1)))


class Res1d(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d, bias=False)
        self.b1 = nn.BatchNorm1d(c)
        self.c2 = nn.Conv1d(c, c, 1, bias=False)
        self.b2 = nn.BatchNorm1d(c)

    def forward(self, x):
        return F.relu(x + self.b2(self.c2(F.relu(self.b1(self.c1(x))))))


class ReelNet(nn.Module):
    def __init__(self, c: int = 32):
        super().__init__()
        self.enc = nn.Sequential(block2d(3, 16), block2d(16, 32), block2d(32, c), block2d(c, c))
        self.seq = nn.Sequential(*[Res1d(c, d) for d in (1, 2, 4, 8, 16)])
        self.heat = nn.Conv1d(c, 3, 1)
        self.glob = nn.Linear(2 * c, 2)  # fish_vis, reel present

    def features(self, x):
        h = self.enc(x).mean(dim=2)          # (N, C, W)
        return self.seq(h)

    def forward(self, x):
        h = self.features(x)
        logits = self.heat(h)               # (N, 3, W)
        g = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return logits, self.glob(g)


def readout(logits: torch.Tensor, glob: torch.Tensor, win: int = 4) -> torch.Tensor:
    """Heatmaps -> (N, 5): local soft-argmax around each peak, sigmoid globals,
    confidence = smallest peak mass (bar edges, plus fish when visible)."""
    N, K, W = logits.shape
    p = torch.softmax(logits, dim=2)
    pos = torch.arange(W, dtype=p.dtype, device=p.device).view(1, 1, W)
    idx = p.argmax(dim=2, keepdim=True).to(p.dtype)
    m = ((pos - idx).abs() <= win).to(p.dtype)
    pl = p * m
    x = (pl * (pos + 0.5)).sum(2) / (pl.sum(2) + 1e-6) / W   # (N, 3)
    mass = pl.sum(2)                                          # (N, 3)
    vis = torch.sigmoid(glob[:, 0])
    reel = torch.sigmoid(glob[:, 1])
    fish_mass = mass[:, 2] * vis + (1 - vis)
    conf = torch.minimum(torch.minimum(mass[:, 0], mass[:, 1]), fish_mass) * reel
    return torch.stack([x[:, 0], x[:, 1], x[:, 2], vis, conf], dim=1)


class Exported(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        lg, g = self.net(x)
        return readout(lg, g)
