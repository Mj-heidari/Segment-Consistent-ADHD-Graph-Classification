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
    def __init__(self, width=32, dropout=.2):
        super().__init__()
        self.embed = nn.Linear(2, width)
        self.spatial1 = SignedAttention(width)
        self.spatial2 = SignedAttention(width)
        self.roi_score = nn.Linear(width, 1)
        self.temporal_score = nn.Linear(width, 1)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 1))

    def forward(self, edges, return_attention=False):
        # edges: [batch, segment, ROI, ROI], symmetric and zero diagonal.
        h = self.embed(node_features(edges))
        h = self.spatial1(h, edges)
        h = self.spatial2(h, edges)
        roi = self.roi_score(h).squeeze(-1).softmax(-1)
        pooled = (roi.unsqueeze(-1) * h).sum(-2)
        temporal = self.temporal_score(pooled).squeeze(-1).softmax(-1)
        summary = (temporal.unsqueeze(-1) * pooled).sum(-2)
        logit = self.head(summary).squeeze(-1)
        if return_attention:
            return logit, roi, temporal
        return logit
