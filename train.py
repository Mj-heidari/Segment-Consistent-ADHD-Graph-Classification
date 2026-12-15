"""Leave-one-site-out ADHD classification with paired-segment consistency.

Runs one validation site from development sites; all transforms are local to
subjects and no test-site labels influence training or early stopping.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, accuracy_score, confusion_matrix
from torch.nn import functional as F

from model import SegmentGraphNet


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def subject_probability(model, edges):
    # Average two independent half-scan probabilities per participant.
    return torch.sigmoid(model(edges[:, 0])) * .5 + torch.sigmoid(model(edges[:, 1])) * .5


def train_one(graphs, labels, train_ids, valid_ids, *, weight, seed, epochs, device,
              pairing="self"):
    seed_all(seed)
    model = SegmentGraphNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    positives = int(labels[train_ids].sum())
    negatives = len(train_ids) - positives
    if min(positives, negatives) == 0:
        raise ValueError("Training site(s) lack both diagnostic classes")
    class_weight = torch.tensor(negatives / positives, device=device)
    rng = np.random.default_rng(seed)
    best, patience, snapshot = float("inf"), 0, None
    for epoch in range(epochs):
        model.train()
        for indices in np.array_split(rng.permutation(train_ids), max(1, int(np.ceil(len(train_ids)/16)))):
            x = torch.as_tensor(graphs[indices], device=device)
            y = torch.as_tensor(labels[indices], dtype=torch.float32, device=device)
            logit_a, roi_a, _ = model(x[:, 0], return_attention=True)
            logit_b, roi_b, _ = model(x[:, 1], return_attention=True)
            roi_a, roi_b = roi_a.mean(1), roi_b.mean(1)
            if pairing == "shuffled":
                # Match diagnosis but deliberately break the within-subject pair.
                shuffled = torch.arange(len(y), device=device)
                for diagnosis in (0, 1):
                    same = torch.where(y == diagnosis)[0]
                    if len(same) > 1:
                        shuffled[same] = same.roll(1)
                pairable = shuffled != torch.arange(len(y), device=device)
                if pairable.any():
                    roi_a, roi_b = roi_a[pairable], roi_b[shuffled[pairable]]
                else:
                    roi_a, roi_b = roi_a[:0], roi_b[:0]
            ce = .5 * (F.binary_cross_entropy_with_logits(logit_a, y, pos_weight=class_weight)
                       + F.binary_cross_entropy_with_logits(logit_b, y, pos_weight=class_weight))
            # Paired halves of the same subject should select similar ROIs.
            kl = .5 * (F.kl_div(roi_a.clamp_min(1e-8).log(), roi_b.detach(), reduction="batchmean")
                        + F.kl_div(roi_b.clamp_min(1e-8).log(), roi_a.detach(), reduction="batchmean")) if len(roi_a) else ce.new_zeros(())
            loss = ce + weight * kl
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            p = subject_probability(model, torch.as_tensor(graphs[valid_ids], device=device))
            y = torch.as_tensor(labels[valid_ids], dtype=torch.float32, device=device)
            score = F.binary_cross_entropy(p.clamp(1e-6, 1-1e-6), y).item()
        if score < best - 1e-4:
            best, patience = score, 0
            snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 20:
                break
    model.load_state_dict(snapshot)
    return model, best


def attribution(model, x, device):
    model.eval()
    e = torch.tensor(x, device=device, requires_grad=True)
    p = subject_probability(model, e[None])[0]
    grad = torch.autograd.grad(p, e)[0]
    # Symmetric absolute gradient-times-edge; average across two halves and segments.
    score = (grad * e).abs().mean((0, 1)).detach().cpu().numpy()
    score = .5 * (score + score.T)
    np.fill_diagonal(score, 0.)
    return score


def sensitivity(model, x, score, device, fraction=.1, seed=0):
    n = score.shape[0]
    tri = np.triu_indices(n, 1)
    count = max(1, int(round(len(tri[0]) * fraction)))
    order = np.argsort(score[tri])
    chosen = order[-count:]
    random = np.random.default_rng(seed).choice(len(order), count, replace=False)
    with torch.no_grad():
        original = subject_probability(model, torch.as_tensor(x[None], device=device)).item()
        drop = []
        for selection in (chosen, random):
            modified = x.copy()
            i, j = tri[0][selection], tri[1][selection]
            modified[..., i, j] = 0.
            modified[..., j, i] = 0.
            prob = subject_probability(model, torch.as_tensor(modified[None], device=device)).item()
            drop.append(abs(original - prob))
    return drop


def experiment(data, output, seeds=(2026, 2027, 2028), weight=.1, epochs=120,
               pairing="self"):
    meta = pd.read_csv(data / "subjects.csv", dtype={"subject": str})
    graphs = np.load(data / "graphs.npy", allow_pickle=False)
    if len(meta) != len(graphs) or graphs.ndim != 5 or graphs.shape[1] != 2:
        raise ValueError("Expected aligned paired signed graphs [subject,2,segment,ROI,ROI]")
    if meta.subject.duplicated().any():
        raise ValueError("Subject duplication across sites")
    sites = np.sort(meta.site.unique())
    if len(sites) < 3:
        raise ValueError("At least three sites required for train/validation/test separation")
    if pairing not in ("self", "shuffled"):
        raise ValueError("Pairing must be self or shuffled")
    labels = meta.label.to_numpy(dtype=int)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output.mkdir(parents=True, exist_ok=True)
    predictions, attributions, summary = [], [], []
    for heldout in sites:
        remaining = [s for s in sites if s != heldout]
        validation = remaining[-1]
        train_ids = np.flatnonzero(~meta.site.isin([heldout, validation]))
        val_ids = np.flatnonzero(meta.site.eq(validation))
        test_ids = np.flatnonzero(meta.site.eq(heldout))
        if len(set(labels[val_ids])) < 2 or len(set(labels[test_ids])) < 2:
            summary.append({"site": int(heldout), "status": "insufficient two-class validation or test"})
            continue
        for seed in seeds:
            model, validation_loss = train_one(graphs, labels, train_ids, val_ids,
                weight=weight, seed=seed, epochs=epochs, device=device, pairing=pairing)
            model.eval()
            with torch.no_grad():
                p = subject_probability(model, torch.as_tensor(graphs[test_ids], device=device)).cpu().numpy()
            for idx, prob in zip(test_ids, p):
                predictions.append({"subject": meta.subject.iloc[idx], "site": int(heldout),
                    "seed": seed, "label": int(labels[idx]), "probability": float(prob)})
                importance = attribution(model, graphs[idx], device)
                top, random = sensitivity(model, graphs[idx], importance, device, seed=seed+int(idx))
                with torch.no_grad():
                    _, roi_a, _ = model(torch.as_tensor(graphs[idx, 0][None], device=device), return_attention=True)
                    _, roi_b, _ = model(torch.as_tensor(graphs[idx, 1][None], device=device), return_attention=True)
                    roi = .5 * (roi_a.mean(1) + roi_b.mean(1))
                    normalized_entropy = (-(roi * roi.clamp_min(1e-8).log()).sum(-1)
                                          / np.log(roi.shape[-1])).item()
                attributions.append(importance)
                summary.append({"subject": meta.subject.iloc[idx], "site": int(heldout), "seed": seed,
                    "validation_loss": validation_loss, "top_edge_delta": top,
                    "random_edge_delta": random, "roi_entropy_fraction": normalized_entropy,
                    "pairing": pairing, "consistency_weight": weight})
    pred = pd.DataFrame(predictions)
    if pred.empty:
        raise ValueError("No valid two-class held-out site folds")
    pred.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(summary).to_csv(output / "attribution_sensitivity.csv", index=False)
    np.save(output / "attributions.npy", np.stack(attributions))
    metrics = []
    for (site, seed), frame in pred.groupby(["site", "seed"]):
        truth, prob = frame.label.to_numpy(), frame.probability.to_numpy()
        tn, fp, fn, tp = confusion_matrix(truth, prob >= .5, labels=[0, 1]).ravel()
        metrics.append({"site": int(site), "seed": int(seed), "n": len(frame),
            "balanced_accuracy": balanced_accuracy_score(truth, prob >= .5),
            "accuracy": accuracy_score(truth, prob >= .5), "roc_auc": roc_auc_score(truth, prob),
            "sensitivity": float(tp/(tp+fn)), "specificity": float(tn/(tn+fp))})
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--consistency", type=float, default=.1)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--pairing", choices=["self", "shuffled"], default="self")
    args = p.parse_args()
    experiment(args.data, args.output, weight=args.consistency, epochs=args.epochs,
               pairing=args.pairing)
