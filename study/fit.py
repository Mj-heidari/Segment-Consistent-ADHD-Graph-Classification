"""Fixed training protocol. Only development participants enter these functions."""
import numpy as np
import torch
from torch.nn import functional as F
from .model import SegmentGraphNet
from .transformer import GraphTransformer, BrainPool


def weights(site, y):
    groups = site * 2 + y
    counts = np.bincount(groups)
    return len(y) / (np.count_nonzero(counts) * counts[groups])


def pair_loss(a, b, groups, shuffled):
    # Compare regional evidence after removing each map's overall level.
    a = F.normalize(a - a.mean(1, keepdim=True), dim=1, eps=1e-6)
    b = F.normalize(b - b.mean(1, keepdim=True), dim=1, eps=1e-6)
    sim = a @ b.T / .2
    same = groups[:, None] == groups[None, :]
    valid = same.sum(1) > 1
    if not valid.any():
        return sim.new_zeros(())
    target = torch.arange(len(a), device=a.device)
    if shuffled:
        for g in groups.unique():
            ids = torch.where(groups == g)[0]
            target[ids] = ids.roll(1)
    logits = sim.masked_fill(~same, -1e6)
    inv = target.argsort()
    return .5 * (F.cross_entropy(logits[valid], target[valid]) +
                 F.cross_entropy(logits.T[valid], inv[valid]))


ARCH = {'Paired': SegmentGraphNet, 'Zero': SegmentGraphNet, 'Shuffled': SegmentGraphNet,
        'GraphTransformer': GraphTransformer, 'GT-Paired': GraphTransformer,
        'BrainPool': BrainPool}


def alignment(evidence, groups):
    """Match normalized evidence means across training sites within diagnosis."""
    h = F.normalize(evidence - evidence.mean(1, keepdim=True), dim=1)
    codes, inverse, counts = groups.unique(return_inverse=True, return_counts=True)
    means = h.new_zeros((len(codes), h.size(1))).index_add(0, inverse, h) / counts[:, None]
    same = codes[:, None].remainder(2) == codes.remainder(2)
    valid = same & (counts[:, None] >= 2) & (counts >= 2) & (codes[:, None] != codes)
    distance = (means[:, None] - means).square().sum(-1)
    return (distance * valid).sum() / valid.sum().clamp_min(1)


def train(graphs, y, sites, ids, seed, variant, epochs, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = ARCH[variant]().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = torch.tensor(weights(sites[ids], y[ids]), dtype=torch.float32, device=device)
    history = []
    paired = variant in ('Paired', 'Shuffled', 'GT-Paired')
    for epoch in range(epochs):
        model.train()
        losses = []
        order = rng.permutation(len(ids))
        for start in range(0, len(ids), 16):
            local = order[start:start+16]
            batch = ids[local]
            x = torch.as_tensor(graphs[batch], device=device)
            label = torch.tensor(y[batch], dtype=torch.float32, device=device)
            group = torch.tensor(sites[batch]*2 + y[batch], device=device)
            la, a, _ = model(x[:, 0])
            lb, b, _ = model(x[:, 1])
            ce = F.binary_cross_entropy_with_logits(
                torch.stack([la, lb]), label.expand(2, -1), reduction='none')
            supervised = (ce * w[local]).mean()
            pair = pair_loss(a, b, group, variant == 'Shuffled') if paired else la.new_zeros(())
            align = alignment((a+b)*.5, group)
            confidence = (1 - (la.sigmoid()-lb.sigmoid()).abs().mean()).detach()
            scale = min(1., (epoch+1)/6) * confidence
            strength = .02 if variant == 'GT-Paired' else .05
            loss = supervised + strength * scale * pair + .015 * align
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            losses.append(torch.stack([supervised, pair, align, scale]).detach())
        schedule.step()
        history.append([epoch+1, *torch.stack(losses).mean(0).cpu().tolist()])
        if epoch == 0 or (epoch+1) % 5 == 0:
            print(f'  epoch {epoch+1}/{epochs}  BCE {history[-1][1]:.4f}', flush=True)
    return model.eval(), history
