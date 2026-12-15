"""Paired comparison of the consistency model against its weight-zero ablation."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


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
    pd.DataFrame(rows).to_csv(output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--full", type=Path, required=True)
    p.add_argument("--zero", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    compare(args.full, args.zero, args.output)
