"""Summarize independent attribution stability and input perturbation."""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon


def analyze(results: Path) -> None:
    pred = pd.read_csv(results / "predictions.csv", dtype={"subject": str})
    scores = np.load(results / "attributions.npy")
    sens = pd.read_csv(results / "attribution_sensitivity.csv", dtype={"subject": str})
    sens = sens[sens.subject.notna()].reset_index(drop=True)
    if len(pred) != len(scores) or len(pred) != len(sens):
        raise ValueError("Predictions/attributions/sensitivity rows are misaligned")
    if not pred[["subject", "site", "seed"]].equals(sens[["subject", "site", "seed"]]):
        raise ValueError("Attribution metadata do not align with predictions")
    tri = np.triu_indices(scores.shape[-1], 1)
    records = []
    for (site, subject), frame in pred.groupby(["site", "subject"], sort=False):
        for i, j in combinations(frame.index, 2):
            a, b = scores[i][tri], scores[j][tri]
            count = max(1, int(round(.1 * len(a))))
            topa, topb = set(np.argsort(a)[-count:]), set(np.argsort(b)[-count:])
            rho = spearmanr(a, b).statistic
            records.append({"site": site, "subject": subject, "seed_a": pred.seed[i],
                "seed_b": pred.seed[j], "spearman": float(rho),
                "top10_jaccard": len(topa & topb) / len(topa | topb)})
    pd.DataFrame(records).to_csv(results / "attribution_repeatability.csv", index=False)
    difference = sens.top_edge_delta.to_numpy() - sens.random_edge_delta.to_numpy()
    summary = {"n_independent_pairs": len(records),
               "mean_attribution_spearman": float(np.nanmean([r["spearman"] for r in records])) if records else None,
               "mean_top10_jaccard": float(np.mean([r["top10_jaccard"] for r in records])) if records else None,
               "mean_top_minus_random_probability_shift": float(np.mean(difference)),
               "paired_wilcoxon_p_exploratory": float(wilcoxon(difference).pvalue) if np.any(difference) else None}
    (results / "attribution_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    analyze(p.parse_args().results)
