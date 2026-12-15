"""Validate ADHD-200 phenotypes and construct signed dynamic ROI graphs.

Each manifest row identifies one subject's preprocessed ROI time-series .npy.
Only one audited PCP pipeline, strategy, and atlas may be used per experiment.
No phenotypic covariates are used as model inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


SITE_CODES = {1: "Peking", 2: "Brown", 3: "KKI", 4: "NeuroIMAGE",
              5: "NYU", 6: "OHSU", 7: "Pittsburgh", 8: "WashU"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_timeseries(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".1d":
        return np.loadtxt(path, comments="#")
    if path.suffix.lower() in (".csv", ".tsv"):
        separator = "," if path.suffix.lower() == ".csv" else "\t"
        return pd.read_csv(path, sep=separator).to_numpy(dtype=float)
    raise ValueError(f"Unsupported ROI time-series format: {path}")


def windows_to_graphs(ts: np.ndarray, length: int, step: int, segments: int) -> np.ndarray:
    """Split the scan into independent chronological halves and segment each half."""
    if ts.ndim != 2 or ts.shape[1] < 2 or not np.isfinite(ts).all():
        raise ValueError("ROI time series must be finite [time, ROI] with >=2 ROIs")
    if min(length, step, segments) < 1:
        raise ValueError("Window length, stride, and segment count must be positive")
    halves = np.array_split(ts, 2, axis=0)
    output = []
    for half in halves:
        starts = list(range(0, len(half)-length+1, step))
        if len(starts) < segments:
            raise ValueError("Not enough windows in each independent half")
        selected = np.linspace(0, len(starts)-1, segments, dtype=int)
        matrices = []
        for k in selected:
            chunk = half[starts[k]:starts[k]+length]
            sd = chunk.std(axis=0)
            if np.any(sd < 1e-8):
                raise ValueError("Constant ROI in a selected window")
            edge = np.corrcoef(chunk, rowvar=False)
            edge = np.arctanh(np.clip(edge, -.999, .999))
            np.fill_diagonal(edge, 0.)
            matrices.append(np.clip(edge, -3., 3.))
        output.append(matrices)
    return np.asarray(output, dtype=np.float32)  # [2, S, R, R]


def prepare(manifest: Path, output: Path, *, length: int = 40, step: int = 20,
            segments: int = 3) -> None:
    data = pd.read_csv(manifest, dtype={"subject": str})
    fields = {"subject", "site", "diagnosis", "qc", "pipeline", "strategy", "atlas", "timeseries"}
    if missing := fields - set(data):
        raise ValueError(f"Manifest missing fields: {sorted(missing)}")
    for field in ("pipeline", "strategy", "atlas"):
        if data[field].nunique(dropna=False) != 1 or data[field].isna().any():
            raise ValueError(f"Use exactly one named {field}")
    for field in ("site", "diagnosis", "qc"):
        data[field] = pd.to_numeric(data[field], errors="coerce")
    if data.subject.duplicated().any():
        raise ValueError("Repeated subject ID: choose one scan/derivative before splitting")
    output.mkdir(parents=True, exist_ok=True)
    eligible = data.site.isin(SITE_CODES) & data.diagnosis.isin([0,1,2,3]) & data.qc.eq(1)
    exclusions = [{"subject": row.subject, "site": row.site, "reason": "invalid site/diagnosis or QC not pass"}
                  for row in data.loc[~eligible].itertuples(index=False)]
    data = data.loc[eligible].copy()
    if data.empty:
        raise ValueError("No subjects with decoded site, diagnosis and passing QC")
    data["label"] = (data.diagnosis > 0).astype(int)
    graphs, retained, hashes = [], [], {}
    nroi = None
    for row in data.itertuples(index=False):
        path = Path(row.timeseries)
        arr = load_timeseries(path)
        if nroi is None:
            nroi = arr.shape[1] if arr.ndim == 2 else None
        if arr.ndim != 2 or arr.shape[1] != nroi:
            raise ValueError(f"Inconsistent atlas dimension in {path}")
        try:
            graph = windows_to_graphs(arr, length, step, segments)
        except ValueError as exc:
            exclusions.append({"subject": row.subject, "site": row.site, "reason": str(exc)})
            continue
        graphs.append(graph)
        retained.append(row)
        hashes[str(path)] = sha256(path)
    if not retained:
        raise ValueError("No scans with sufficient clean time-series windows")
    pd.DataFrame(retained).to_csv(output / "subjects.csv", index=False)
    np.save(output / "graphs.npy", np.stack(graphs))
    pd.DataFrame(exclusions, columns=["subject", "site", "reason"]).to_csv(output / "exclusions.csv", index=False)
    pd.DataFrame(retained).groupby(["site", "label"]).size().rename("retained").reset_index().to_csv(
        output / "site_counts.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({
        "pipeline": data.pipeline.iloc[0], "strategy": data.strategy.iloc[0],
        "atlas": data.atlas.iloc[0], "length_TR": length, "stride_TR": step,
        "segments_per_half": segments, "manifest_sha256": sha256(manifest),
        "source_sha256": hashes, "roi_count": nroi,
        "phenotype_codes": "original ADHD-200 PhenotypicKey: 0 control, 1-3 ADHD; QC=1 pass"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--length", type=int, default=40)
    p.add_argument("--step", type=int, default=20)
    p.add_argument("--segments", type=int, default=3)
    args = p.parse_args()
    prepare(args.manifest, args.output, length=args.length, step=args.step, segments=args.segments)
