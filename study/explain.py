"""Integrated gradients of the mean logit along a zero-connectivity path."""
import numpy as np
import torch
from scipy.stats import spearmanr


I, J = np.triu_indices(190, 1)
K = round(.1 * len(I))


def forward(model, x):
    logits, _, roi = model(x.flatten(0, 1))
    return logits.reshape(len(x), 2).mean(1), roi.reshape(len(x), 2, -1).mean(1)


def quadrature(model, x, steps):
    total = torch.zeros_like(x)
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    for node, weight in zip(nodes, weights):
        point = (x * float((node + 1)/2)).requires_grad_(True)
        total += float(weight/2) * torch.autograd.grad(forward(model, point)[0].sum(), point)[0]
    ig = total * x
    with torch.no_grad():
        delta = forward(model, x)[0] - forward(model, torch.zeros_like(x))[0]
        error = (delta - ig.flatten(1).sum(1)).abs()
    signed = ig + ig.transpose(-1, -2)
    edges = signed.abs().mean(2).cpu().numpy()[..., I, J]
    return edges, error.cpu().numpy(), delta.abs().cpu().numpy()


def integrated(model, x):
    maps, err, delta = quadrature(model, x, 24)
    used = np.full(len(x), 24)
    for count in (48, 96):
        bad = np.flatnonzero(err > .005 + .02*delta)
        if not len(bad):
            break
        maps[bad], err[bad], _ = quadrature(model, x[bad], count)
        used[bad] = count
    return maps, err, used, err <= .005 + .02*delta


def top_edges(a):
    return np.argpartition(a, -K, axis=-1)[..., -K:]


def similarity(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return np.nan, np.nan
    common = np.intersect1d(top_edges(a), top_edges(b)).size
    return float(spearmanr(a, b).statistic), common / (2*K-common)


def matched_masks(magnitude, chosen, rng):
    masks = []
    for row, top in zip(magnitude, chosen):
        bins = np.array_split(np.argsort(row), 10)
        selected = np.zeros(len(row), bool)
        selected[top] = True
        masks.append(np.concatenate([rng.choice(b, selected[b].sum(), replace=False)
                                     for b in bins]))
    return np.stack(masks)


@torch.no_grad()
def change(model, x, p, mask):
    modified = x.clone()
    row = torch.arange(len(x), device=x.device)[:, None]
    i = torch.as_tensor(I[mask], device=x.device)
    j = torch.as_tensor(J[mask], device=x.device)
    modified[row, :, :, i, j] = 0
    modified[row, :, :, j, i] = 0
    return (forward(model, modified)[0].sigmoid() - p).abs().cpu().numpy()


def evaluate(model, graphs, ids, device, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed + 50000)
    random_model = type(model)().to(device).eval()
    records, scores = [], []
    for start in range(0, len(ids), 6):
        x = torch.as_tensor(graphs[ids[start:start+6]], device=device)
        with torch.no_grad():
            logit, roi = forward(model, x)
            p = logit.sigmoid()
            entropy = -(roi * roi.clamp_min(1e-9).log()).sum(1) / np.log(190)
        halves, error, steps, passed = integrated(model, x)
        a = halves.mean(1)
        null, null_error, _, null_ok = integrated(random_model, x)
        null = null.mean(1)
        scores.append(a)
        top = top_edges(a)
        magnitude = x.abs().mean((1, 2)).cpu().numpy()[:, I, J]
        targeted = change(model, x, p, top)
        reference = np.mean([change(model, x, p, matched_masks(magnitude, top, rng))
                             for _ in range(10)], axis=0)
        for k in range(len(x)):
            half_rho, half_j = similarity(*halves[k])
            records.append(dict(half_rho=half_rho, half_jaccard=half_j,
                                ig_steps=steps[k], ig_pass=float(passed[k]),
                                null_error=null_error[k], null_pass=float(null_ok[k]),
                                score=p[k].item(), entropy=entropy[k].item(),
                                ig_abs_error=error[k], top_shift=targeted[k],
                                matched_shift=reference[k], shift_gap=targeted[k]-reference[k],
                                random_model_rho=similarity(a[k], null[k])[0]))
    return records, np.concatenate(scores)
