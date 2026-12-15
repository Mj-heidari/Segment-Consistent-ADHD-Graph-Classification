"""Join PCP ROI files to audited ADHD-200 phenotypes by exact subject ID.

Phenotype headers and filenames differ between distributions. Map columns and
the subject-ID filename pattern explicitly after inspecting downloaded files.
"""
import argparse
import re
from pathlib import Path

import pandas as pd


def build(phenotypes, roi_root, output, *, id_col, site_col, diagnosis_col,
          qc_col, file_pattern, id_regex, pipeline, strategy, atlas):
    frame = pd.read_csv(phenotypes, sep="\t" if phenotypes.suffix.lower() == ".tsv" else ",",
                        dtype={id_col: str})
    fields = [id_col, site_col, diagnosis_col, qc_col]
    if missing := set(fields) - set(frame):
        raise ValueError(f"Missing phenotype columns: {sorted(missing)}; found {list(frame)}")
    frame = frame[fields].rename(columns={id_col: "subject", site_col: "site",
                                         diagnosis_col: "diagnosis", qc_col: "qc"})
    frame.subject = frame.subject.astype(str).str.strip()
    if frame.subject.duplicated().any():
        raise ValueError("Duplicate phenotype subject ID: choose one official row before matching")
    expression = re.compile(id_regex)
    if "id" not in expression.groupindex:
        raise ValueError("ID regex needs named group (?P<id>...)")
    mapping = {}
    for path in sorted(roi_root.rglob(file_pattern)):
        found = expression.search(path.name)
        if found is None:
            raise ValueError(f"Could not extract ID from {path.name}")
        identifier = found.group("id")
        if identifier in mapping:
            raise ValueError(f"Multiple ROI files for {identifier}: choose one derivative and scan")
        mapping[identifier] = str(path.resolve())
    if not mapping:
        raise ValueError("No ROI files matched the glob; check the extracted archive and pattern")
    joined = frame.assign(timeseries=frame.subject.map(mapping))
    missing_rows = joined[joined.timeseries.isna()][["subject", "site", "diagnosis", "qc"]]
    unmatched_files = sorted(set(mapping) - set(frame.subject))
    output.parent.mkdir(parents=True, exist_ok=True)
    missing_rows.to_csv(output.parent / "unmatched_phenotypes.csv", index=False)
    pd.Series(unmatched_files, name="subject").to_csv(output.parent / "unmatched_roi_files.csv", index=False)
    joined = joined.dropna(subset=["timeseries"]).copy()
    if joined.empty:
        raise ValueError("No exact subject-ID matches; inspect both mismatch lists")
    for key, value in (("pipeline", pipeline), ("strategy", strategy), ("atlas", atlas)):
        joined[key] = value
    joined.to_csv(output, index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phenotypes", type=Path, required=True)
    p.add_argument("--roi-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--id-col", required=True)
    p.add_argument("--site-col", required=True)
    p.add_argument("--diagnosis-col", required=True)
    p.add_argument("--qc-col", required=True)
    p.add_argument("--file-pattern", default="*.1D")
    p.add_argument("--id-regex", required=True)
    p.add_argument("--pipeline", required=True)
    p.add_argument("--strategy", required=True)
    p.add_argument("--atlas", required=True)
    a = p.parse_args()
    build(a.phenotypes, a.roi_root, a.output, id_col=a.id_col,
          site_col=a.site_col, diagnosis_col=a.diagnosis_col, qc_col=a.qc_col,
          file_pattern=a.file_pattern, id_regex=a.id_regex, pipeline=a.pipeline,
          strategy=a.strategy, atlas=a.atlas)
