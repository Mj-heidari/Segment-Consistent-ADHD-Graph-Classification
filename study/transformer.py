"""Spatial graph transformers with signed edge biases and temporal context."""
import torch
from torch import nn

from .model import SegmentGraphNet


class EdgeTransformerBlock(nn.Module):
    def __init__(self, width=32, heads=4):
        super().__init__()
        self.heads = heads
        self.dim = width // heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.pos = nn.Parameter(torch.linspace(.25, 1., heads).view(1, heads, 1, 1))
        self.neg = nn.Parameter(-torch.linspace(1., .25, heads).view(1, heads, 1, 1))
        self.project = nn.Sequential(nn.Linear(width, width), nn.Dropout(.1))
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                nn.GELU(), nn.Dropout(.1), nn.Linear(2 * width, width))

    def forward(self, nodes, edges):
        batch, steps, n, width = nodes.shape
        qkv = self.qkv(self.norm(nodes)).reshape(batch * steps, n, 3, self.heads, self.dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        e = edges.reshape(batch * steps, 1, n, n)
        logits = q @ k.transpose(-2, -1) * (self.dim ** -.5)
        logits = logits + self.pos * e.relu() + self.neg * (-e).relu()
        mix = logits.softmax(-1) @ v
        nodes = nodes + self.project(mix.transpose(1, 2).reshape(batch, steps, n, width))
        return nodes + self.ff(nodes)


class TemporalGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.position = nn.Parameter(torch.randn(1, 3, width) * .02)
        self.encoder = nn.TransformerEncoderLayer(
            width, 4, dim_feedforward=2 * width, dropout=.1,
            activation='gelu', batch_first=True, norm_first=True)
        self.score = nn.Linear(width, 1)

    def forward(self, pooled):
        return self.score(self.encoder(pooled + self.position))


class GraphTransformer(SegmentGraphNet):
    """Use the same regional inputs and additive evidence head as the paired model."""

    def __init__(self):
        super().__init__(rois=190, width=32)
        self.blocks = nn.ModuleList([EdgeTransformerBlock() for _ in range(2)])
        self.time = TemporalGate(32)


class BrainPool(nn.Module):
    """Brain-network transformer variant with soft ROI-to-cluster assignments."""

    def __init__(self, width=32, clusters=8):
        super().__init__()
        self.project = nn.Linear(190, width)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(width, 4, 64, .1, activation='gelu',
                                       batch_first=True, norm_first=True)
            for _ in range(2)])
        self.centers = nn.Parameter(torch.empty(clusters, width))
        nn.init.orthogonal_(self.centers)
        self.readout = nn.Linear(clusters * width, 1)

    def forward(self, edges):
        h = self.project(edges.mean(1))
        for layer in self.layers:
            h = layer(h)
        affinity = (1 + (h.unsqueeze(2)-self.centers).square().sum(-1)).reciprocal()
        a = affinity / affinity.sum(-1, keepdim=True)
        a = a / a.sum(1, keepdim=True).clamp_min(1e-8)
        pooled = a.transpose(1, 2) @ h
        weight = self.readout.weight.reshape_as(self.centers)
        evidence = ((a @ weight) * h).sum(-1)
        return self.readout(pooled.flatten(1)).squeeze(-1), evidence, a.mean(-1)
