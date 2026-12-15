"""Static connectivity baseline on the same retained subjects and site folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare import load_timeseries


def features(ts):
    halves = np.array_split(ts, 2, axis=0)
    matrices = []
    for half in halves:
        if not np.isfinite(half).all() or np.any(half.std(0) < 1e-8):
            raise ValueError("Invalid half-scan for static connectivity")
        fc = np.arctanh(np.clip(np.corrcoef(half, rowvar=False), -.999, .999))
        matrices.append(fc)
    upper = np.triu_indices(len(matrices[0]), 1)
    return np.mean(matrices, axis=0)[upper]


def run(data, output):
    m = pd.read_csv(data / "subjects.csv", dtype={"subject": str})
    x = np.stack([features(load_timeseries(Path(path))) for path in m.timeseries])
    y = m.label.to_numpy(int)
    sites = np.sort(m.site.unique())
    if len(sites) < 3:
        raise ValueError("At least three sites required")
    preds, metrics = [], []
    for heldout in sites:
        validation = [s for s in sites if s != heldout][-1]
        fit = np.flatnonzero(~m.site.isin([heldout, validation]))
        valid = np.flatnonzero(m.site.eq(validation))
        test = np.flatnonzero(m.site.eq(heldout))
        if len(set(y[fit])) < 2 or len(set(y[valid])) < 2 or len(set(y[test])) < 2:
            continue
        best, best_c = -np.inf, None
        for c in (.01, .1, 1., 10.):
            model = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=2000))
            model.fit(x[fit], y[fit])
            score = roc_auc_score(y[valid], model.predict_proba(x[valid])[:, 1])
            if score > best:
                best, best_c = score, c
        model = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000))
        model.fit(x[fit], y[fit])
        p = model.predict_proba(x[test])[:, 1]
        metrics.append({"site": int(heldout), "validation_site": int(validation),
                        "C": best_c, "n": len(test), "balanced_accuracy": balanced_accuracy_score(y[test], p >= .5),
                        "roc_auc": roc_auc_score(y[test], p)})
        preds.extend({"subject": str(m.subject.iloc[i]), "site": int(heldout),
                      "label": int(y[i]), "probability": float(prob)} for i, prob in zip(test, p))
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(preds).to_csv(output / "static_predictions.csv", index=False)
    (output / "static_metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    run(a.data, a.output)
