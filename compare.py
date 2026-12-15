"""Paired comparison of the consistency model against its weight-zero ablation."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def compare(full: Path, ablated: Path, output: Path):
    keys = ["subject", "site", "seed", "label"]
    a = pd.read_csv(full / "predictions.csv", dtype={"subject": str})
    b = pd.read_csv(ablated / "predictions.csv", dtype={"subject": str})
    joint = a.merge(b, on=keys, suffixes=("_full", "_zero"), validate="one_to_one")
    if len(joint) != len(a) or len(joint) != len(b):
        raise ValueError("Full and zero-consistency runs must contain matching subjects/sites/seeds")
    rows = []
    for (site, seed), g in joint.groupby(["site", "seed"]):
        if g.label.nunique() != 2:
            continue
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        y = g.label.to_numpy()
        f, z = g.probability_full.to_numpy(), g.probability_zero.to_numpy()
        rows.append({"site": site, "seed": seed, "n": len(g),
            "delta_balanced_accuracy": balanced_accuracy_score(y, f >= .5)-balanced_accuracy_score(y, z >= .5),
            "delta_auc": roc_auc_score(y, f)-roc_auc_score(y, z)})
    output.parent.mkdir(parents=True, exist_ok=True)
    site_seed = pd.DataFrame(rows)
    site_seed.to_csv(output, index=False)
    if site_seed.empty:
        raise ValueError("No paired two-class site folds")
    site_mean = site_seed.groupby("site", as_index=False)[["delta_balanced_accuracy", "delta_auc"]].mean()
    d = site_mean.delta_balanced_accuracy.to_numpy()
    # Each acquisition site is one statistical unit; seeds are repeated fits.
    p = float(wilcoxon(d).pvalue) if np.any(d) and len(d) >= 2 else None
    rng = np.random.default_rng(2026)
    boots = []
    if len(site_mean) >= 2:
        for _ in range(2000):
            boots.append(float(rng.choice(d, size=len(d), replace=True).mean()))
    summary = {"n_evaluable_sites": len(d), "primary_delta_balanced_accuracy": float(d.mean()),
        "site_bootstrap_95pct": list(map(float, np.percentile(boots, [2.5, 97.5]))) if boots else None,
        "site_wilcoxon_p_exploratory": p,
        "secondary_delta_auc": float(site_mean.delta_auc.mean()),
        "unit_of_inference": "held-out acquisition site; seed-mean per site"}
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--zero", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    compare(args.full, args.zero, args.output)
