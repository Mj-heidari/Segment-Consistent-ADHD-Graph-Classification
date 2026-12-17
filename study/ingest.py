"""Inventory extracted CC200 derivatives and join them to phenotypes by ID."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .roi_io import load_athena_1d


ALIASES = {
    "subject": ("ScanDir ID", "ScanDirID", "scan_id", "subject_id", "SUB_ID", "subject"),
    "site": ("Site", "Site ID", "SITE_ID"),
    "diagnosis": ("DX", "DX Group", "DX_GROUP", "Diagnosis"),
    "qc": ("QC_Athena", "QC Athena", "QC_ATHENA", "QC"),
}
SUBJECT_PATTERN = re.compile(r"(?<!\d)(\d{7})(?!\d)")


def _norm(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _column(frame: pd.DataFrame, field: str, override: str | None) -> str:
    if override:
        if override not in frame:
            raise ValueError(f"{field} column {override!r} absent; available: {frame.columns.tolist()}")
        return override
    for alias in ALIASES[field]:
        matches = [name for name in frame if _norm(name) == _norm(alias)]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError(f"Ambiguous {field} columns {matches}")
    raise ValueError(f"Cannot identify {field} column. Available: {frame.columns.tolist()}")


def inventory(folder: Path, release: str, expected_roi: int = 190):
    rows, ignored = [], []
    candidates = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".1d")
    if not candidates:
        examples = [str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()][:10]
        ignored.append((str(folder), f"no .1D files found; first extracted files: {examples}"))
    for path in candidates:
        if not path.name.lower().startswith("sfnwmrda"):
            ignored.append((str(path), "not the filtered sfnwmrda derivative"))
            continue
        match = SUBJECT_PATTERN.search(str(path.relative_to(folder)))
        if match is None:
            ignored.append((str(path), "no seven-digit subject ID"))
            continue
        try:
            sample = load_athena_1d(path, max_rows=2)
            if sample.ndim != 2 or sample.shape[1] != expected_roi:
                ignored.append((str(path), f"expected {expected_roi} ROI columns; found {sample.shape}"))
                continue
        except (ValueError, OSError) as exc:
            ignored.append((str(path), f"unreadable numeric ROI data: {exc}"))
            continue
        rows.append({"subject": match.group(1), "timeseries": str(path.resolve()), "release": release})
    return rows, ignored


def build_manifest(data: Path, output: Path, *, include_test: bool = False,
                   strategy_verified: bool = False, columns: dict | None = None):
    """Keep the test archive isolated until its processing is verified."""
    train = data / "ADHD200_CC200_TCs_filtfix"
    test = data / "ADHD200_CC200_TCs_TestRelease"
    phenotype = data / "adhd200_preprocessed_phenotypics.tsv"
    if not train.is_dir() or not phenotype.is_file():
        raise FileNotFoundError(f"Expected {train} and {phenotype}")
    if include_test and (not strategy_verified or not test.is_dir()):
        raise ValueError("Test release needs a present folder and verified matching preprocessing strategy")
    output.mkdir(parents=True, exist_ok=True)
    train_rows, ignored_train = inventory(train, "training")
    test_rows, ignored_test = inventory(test, "test") if include_test and test.is_dir() else ([], [])
    pd.DataFrame(ignored_train + ignored_test, columns=["path", "reason"]).to_csv(
        output / "ignored_files.csv", index=False)
    print(f"CC200 files: training={len(train_rows)}, test={len(test_rows)}")
    if not train_rows:
        reasons = ignored_train[:3]
        raise ValueError(f"No usable training time courses. First rejection reasons: {reasons}. "
                         "See ignored_files.csv for details")
    files = pd.DataFrame(train_rows + (test_rows if include_test else []))
    duplicates = files.loc[files.duplicated("subject", keep=False)]
    duplicates.to_csv(output / "duplicate_roi_files.csv", index=False)
    # Select one scan per participant before any labels or model results are used.
    def scan_order(path):
        match = re.search(r"session_(\d+)_rest_(\d+)", Path(path).name)
        return tuple(map(int, match.groups())) if match else (9999, 9999)
    files["session"] = files.timeseries.map(lambda p: scan_order(p)[0])
    files["run"] = files.timeseries.map(lambda p: scan_order(p)[1])
    files["release_order"] = files.release.map({"training": 0, "test": 1})
    files = files.sort_values(["subject", "release_order", "session", "run", "timeseries"])
    files["selected"] = ~files.subject.duplicated(keep="first")
    files.to_csv(output / "scan_selection.csv", index=False)
    files = files.loc[files.selected].drop(columns=["session", "run", "release_order", "selected"])

    raw = pd.read_csv(phenotype, sep="\t", dtype=str, low_memory=False)
    raw.columns = [str(c).strip() for c in raw.columns]
    print("Phenotype columns:", raw.columns.tolist())
    mapping = {field: _column(raw, field, (columns or {}).get(field)) for field in ALIASES}
    print("Matched phenotype columns:", mapping)
    all_phenotypes = raw[[mapping[field] for field in ALIASES]].copy()
    all_phenotypes.columns = list(ALIASES)
    all_phenotypes.subject = all_phenotypes.subject.astype(str).str.strip().str.replace(
        r"\.0$", "", regex=True)
    all_phenotypes.subject = all_phenotypes.subject.map(
        lambda value: value.zfill(7) if value.isdigit() else value)
    all_phenotypes = all_phenotypes.drop_duplicates()
    for field in ("site", "diagnosis", "qc"):
        all_phenotypes[field] = pd.to_numeric(all_phenotypes[field], errors="coerce")
    phenotypes = all_phenotypes.loc[all_phenotypes.subject.isin(files.subject)].copy()
    duplicate_pheno = phenotypes.loc[phenotypes.duplicated("subject", keep=False)]
    duplicate_pheno.to_csv(output / "duplicate_phenotypes.csv", index=False)
    if not duplicate_pheno.empty:
        raise ValueError("Duplicate phenotype subject IDs (duplicate_phenotypes.csv)")
    joined = files.merge(phenotypes, on="subject", how="left", validate="one_to_one", indicator=True)
    joined.loc[joined._merge.ne("both")].to_csv(output / "unmatched_roi_files.csv", index=False)
    all_phenotypes.loc[~all_phenotypes.subject.isin(files.subject)].to_csv(
        output / "unmatched_phenotypes.csv", index=False)
    joined = joined.loc[joined._merge.eq("both")].drop(columns="_merge").copy()
    if len(joined) < 20:
        raise ValueError("Fewer than 20 matched subjects; check ID filenames and phenotype subject column")
    joined["pipeline"] = "Athena"
    joined["strategy"] = "corrected_filtering"
    joined["atlas"] = "CC200"
    manifest = output / "manifest.csv"
    joined.to_csv(manifest, index=False)
    joined.groupby(["release", "site", "diagnosis", "qc"], dropna=False).size().rename(
        "n").reset_index().to_csv(output / "cohort_audit.csv", index=False)
    original_test = data / "allSubs_testSet_phenotypic_dx.csv"
    if include_test and original_test.is_file():
        reference = pd.read_csv(original_test, dtype=str, low_memory=False)
        reference.columns = [str(c).strip() for c in reference.columns]
        try:
            id_col = _column(reference, "subject", None)
            dx_col = _column(reference, "diagnosis", None)
            reference = reference[[id_col, dx_col]].copy()
            reference.columns = ["subject", "original_diagnosis"]
            reference.subject = reference.subject.astype(str).str.strip().str.replace(
                r"\.0$", "", regex=True)
            reference.original_diagnosis = pd.to_numeric(reference.original_diagnosis, errors="coerce")
            checked = joined.loc[joined.release.eq("test"), ["subject", "diagnosis"]].merge(
                reference, on="subject", how="left", validate="one_to_one")
            checked["diagnosis_agrees"] = checked.diagnosis.eq(checked.original_diagnosis)
            checked.to_csv(output / "original_test_diagnosis_audit.csv", index=False)
            if include_test and (checked.empty or not checked.diagnosis_agrees.all()):
                raise ValueError("Original test diagnoses disagree or are missing (original_test_diagnosis_audit.csv)")
        except ValueError:
            if include_test:
                raise
            print("Original test CSV schema needs manual review before including test release")
    print(f"Matched {len(joined)} subjects; manifest: {manifest}")
    return manifest
