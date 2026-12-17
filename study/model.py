"""Signed edge-biased spatial attention and temporal pooling for ROI graphs."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def node_features(edges):
    pos = edges.clamp_min(0).mean(-1)
    neg = (-edges).clamp_min(0).mean(-1)
    return torch.stack([pos, neg], dim=-1)


class SignedAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q = nn.Linear(width, width)
        self.k = nn.Linear(width, width)
        self.v = nn.Linear(width, width)
        self.positive = nn.Parameter(torch.tensor(1.))
        self.negative = nn.Parameter(torch.tensor(-1.))
        self.norm = nn.LayerNorm(width)

    def forward(self, nodes, edges):
        scores = self.q(nodes) @ self.k(nodes).transpose(-1, -2) / math.sqrt(nodes.shape[-1])
        scores = scores + self.positive * edges.clamp_min(0) + self.negative * (-edges).clamp_min(0)
        weights = scores.softmax(-1)
        h = self.norm(nodes + weights @ self.v(nodes))
        return F.gelu(h)


class SegmentGraphNet(nn.Module):
    """Signed attention with an additive regional decomposition of the logit."""

    def __init__(self, rois=190, width=32):
        super().__init__()
        self.profile = nn.Sequential(nn.Linear(rois, width), nn.LayerNorm(width), nn.GELU())
        self.strength = nn.Linear(2, width)
        self.identity = nn.Parameter(torch.randn(rois, width) * .05)
        self.blocks = nn.ModuleList([SignedAttention(width) for _ in range(2)])
        self.gate = nn.Linear(width, 1)
        self.time = nn.Linear(width, 1)
        self.readout = nn.Linear(width, 1, bias=False)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, edges):
        h = self.profile(edges) + self.strength(node_features(edges)) + self.identity
        for block in self.blocks:
            h = block(h, edges)
        roi = self.gate(h).squeeze(-1).softmax(-1)
        pooled = (roi.unsqueeze(-1) * h).sum(-2)
        time = self.time(pooled).squeeze(-1).softmax(-1)
        evidence = (time.unsqueeze(-1) * roi * self.readout(h).squeeze(-1)).sum(1)
        return evidence.sum(-1) + self.bias, evidence, roi.mean(1)
