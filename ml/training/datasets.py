"""Partition datasets without sharing normalized queries across roles."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import pandas as pd

from config import DATA_DIR, EVAL_DATASET, RUNTIME_DIR, TRAIN_DATASET
from ml.runtime.bundle import file_digest
from ml.runtime.text import normalize_queries

SELECTION_DATASET = DATA_DIR / "validation.csv"
_OPERATOR_SPACING = r"\s*(--|/\*|\*/|!=|<>|<=|>=|[=<>(),;+\-*/])\s*"


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a {Query,Label} CSV robustly (datasets contain non-UTF-8 bytes)."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace",
                     dtype="string", keep_default_na=False)
    cols = {column.lower().strip(): column for column in df.columns}
    if not {"query", "label"} <= cols.keys():
        raise ValueError(f"{path}: expected columns Query and Label")
    df = df[[cols["query"], cols["label"]]].set_axis(["Query", "Label"], axis=1)
    blank = df["Query"].isna() | df["Query"].str.strip().eq("")
    if blank.any():
        warnings.warn(f"{path}: excluded {int(blank.sum())} blank queries", stacklevel=2)
    df = df.loc[~blank].copy()
    labels = pd.to_numeric(df["Label"], errors="coerce")
    invalid = ~labels.isin([0, 1])
    if invalid.any():
        raise ValueError(f"{path}: {int(invalid.sum())} labels are not 0 or 1")
    df["Label"] = labels.astype(int)
    replacements = df["Query"].str.contains("\ufffd", regex=False).sum()
    if replacements:
        warnings.warn(f"{path}: {int(replacements)} queries contain a replacement character", stacklevel=2)
    if df.empty:
        raise ValueError(f"{path}: dataset has no queries")
    return df.reset_index(drop=True)


def query_groups(queries, *, normalization_version: int | None = None):
    if normalization_version is not None:
        queries = pd.Series(normalize_queries(queries, version=normalization_version), index=queries.index, dtype="string")
    return (
        queries.str.lower().str.strip()
        .str.replace(_OPERATOR_SPACING, r" \1 ", regex=True)
        .str.replace(r"\s+", " ", regex=True).str.strip()
    )


def dataset_reference(path: Path, rows: int) -> dict:
    return {"file": path.name, "rows": rows, "sha256": file_digest(path), "path": str(path)}


def grouped_rows(frame: pd.DataFrame, *, normalization_version: int) -> tuple[pd.DataFrame, dict]:
    groups = query_groups(frame["Query"], normalization_version=normalization_version)
    conflicts = frame.assign(group=groups).groupby("group")["Label"].nunique()
    conflict_groups = conflicts[conflicts > 1].index
    usable = ~groups.isin(conflict_groups) & groups.ne("")
    representative = usable & ~groups.where(usable).duplicated()
    return frame.loc[representative], {
        "input_rows": len(frame), "rows": int(representative.sum()),
        "conflicting_groups": len(conflict_groups),
        "conflicting_rows": int(groups.isin(conflict_groups).sum()),
    }


def exclude_seen(frame: pd.DataFrame, references: list[pd.DataFrame], *, normalization_version: int):
    excluded = pd.Series(False, index=frame.index)
    for version in (None, 1, normalization_version):
        seen = set().union(*(
            set(query_groups(reference["Query"], normalization_version=version)) for reference in references
        ))
        excluded |= query_groups(frame["Query"], normalization_version=version).isin(seen)
    return frame.loc[~excluded]


def prepare_splits(train, selection, test, *, normalization_version=2):
    train_grouped, train_report = grouped_rows(train, normalization_version=normalization_version)
    selection_new = exclude_seen(selection, [train], normalization_version=normalization_version)
    selection_grouped, selection_report = grouped_rows(selection_new, normalization_version=normalization_version)
    test_new = exclude_seen(test, [train, selection], normalization_version=normalization_version)
    test_grouped, test_report = grouped_rows(test_new, normalization_version=normalization_version)
    return (train_grouped, selection_grouped, test_grouped), {
        "normalization_version": normalization_version,
        "train": train_report,
        "validation": {**selection_report, "removed_overlap": len(selection) - len(selection_new)},
        "test": {**test_report, "removed_overlap": len(test) - len(test_new)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=TRAIN_DATASET)
    parser.add_argument("--selection", type=Path, default=SELECTION_DATASET)
    parser.add_argument("--test", type=Path, default=EVAL_DATASET)
    parser.add_argument("--output", type=Path, default=RUNTIME_DIR / "partitions")
    args = parser.parse_args()
    paths = (args.train, args.selection, args.test)
    frames = [load_dataset(path) for path in paths]
    splits, reports = prepare_splits(*frames)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(("train", "validation", "test"), splits):
        frame.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n")
    reports["inputs"] = [dataset_reference(path, len(frame)) for path, frame in zip(paths, frames)]
    (args.output / "manifest.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
