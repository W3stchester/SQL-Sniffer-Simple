"""Train and evaluate the SQL-Sniffer logistic-regression detector.

Experiment 1 (within-distribution): grouped train/test split (~80/20) of
    data/Modified_SQL_Dataset.csv          (~30.9k rows)
Experiment 2 (generalisation): evaluate on
    data/clean_sql_dataset.csv             (~148.3k rows)
  reported two ways:
    - full        : the whole clean dataset (thesis style)
    - unseen-only : clean rows whose normalized Query never appears in training
                    (~79% of clean) -> the honest generalisation number.

Artifacts written to ml/artifacts/:
    ML_model.pkl       fitted LogisticRegression (deployed on 100% of train)
    vectorizer.joblib  fitted feature pipeline
    metrics.json       all metrics + metadata (consumed by the dashboard)

Run:  python ml/train_model.py [--eval-dataset PATH]
      python ml/train_model.py --holdout-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    EVAL_DATASET,
    METRICS_PATH,
    MODEL_PATH,
    TRAIN_DATASET,
    VECTORIZER_PATH,
)
from ml.preprocess import build_vectorizer, load_dataset  # noqa: E402

RANDOM_STATE = 42
CLASSIFIER_PARAMS = dict(C=4.0, solver="liblinear", max_iter=1000, class_weight="balanced")


def _scores(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "samples": int(len(y_true)),
    }


def _print_block(title: str, m: dict) -> None:
    cm = m["confusion_matrix"]
    print(f"\n=== {title} ({m['samples']:,} samples) ===")
    print(f"  Accuracy : {m['accuracy']:.2f}%   Precision: {m['precision']:.2f}%")
    print(f"  Recall   : {m['recall']:.2f}%   F1-score : {m['f1']:.2f}%")
    print(f"  Confusion: TP={cm['tp']:,}  TN={cm['tn']:,}  FP={cm['fp']:,}  FN={cm['fn']:,}")


def query_groups(queries):
    return queries.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def evaluate_holdout(train_df) -> dict:
    queries, labels = train_df["Query"], train_df["Label"]
    groups = query_groups(queries)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_indices, test_indices = next(splitter.split(queries, labels, groups))

    vectorizer = build_vectorizer()
    train_features = vectorizer.fit_transform(queries.iloc[train_indices])
    test_features = vectorizer.transform(queries.iloc[test_indices])
    classifier = LogisticRegression(**CLASSIFIER_PARAMS)
    classifier.fit(train_features, labels.iloc[train_indices])
    results = _scores(labels.iloc[test_indices], classifier.predict(test_features))
    results.update(train_size=len(train_indices), test_size=len(test_indices))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--eval-dataset", type=Path, help="Path to the independent evaluation CSV")
    modes.add_argument("--holdout-only", action="store_true", help="Evaluate the bundled dataset without writing artifacts")
    args = parser.parse_args()
    eval_path = args.eval_dataset or EVAL_DATASET
    if not args.holdout_only and not eval_path.is_file():
        parser.error(
            f"Evaluation CSV not found: {eval_path}. "
            "Supply it with --eval-dataset or use --holdout-only to evaluate the bundled data."
        )

    t0 = time.time()
    print("Loading datasets...")
    train_df = load_dataset(TRAIN_DATASET)
    print(f"  train (exp1): {len(train_df):,} rows  {train_df['Label'].value_counts().to_dict()}")
    exp1 = evaluate_holdout(train_df)
    _print_block("Experiment 1: within-distribution (grouped holdout)", exp1)
    if args.holdout_only:
        return

    eval_df = load_dataset(eval_path)
    print(f"  eval  (exp2): {len(eval_df):,} rows  {eval_df['Label'].value_counts().to_dict()}")

    # ---- Fit feature pipeline on the full training corpus ----
    print("\nFitting feature pipeline (word + char n-grams)...")
    vectorizer = build_vectorizer()
    X_all = vectorizer.fit_transform(train_df["Query"])
    y_all = train_df["Label"].to_numpy()
    print(f"  feature matrix: {X_all.shape[0]:,} x {X_all.shape[1]:,}")

    # ---- Final deployed model: train on 100% of the training data ----
    print("\nTraining final model on 100% of training data (for deployment)...")
    model = LogisticRegression(**CLASSIFIER_PARAMS).fit(X_all, y_all)

    # ---- Experiment 2: generalisation to clean_sql_dataset.csv ----
    print("\nExperiment 2 -- generalisation to clean_sql_dataset.csv")
    Xe = vectorizer.transform(eval_df["Query"])
    ye = eval_df["Label"].to_numpy()
    pred_full = model.predict(Xe)
    exp2_full = _scores(ye, pred_full)
    _print_block("Experiment 2: full clean dataset (thesis style)", exp2_full)

    train_queries = set(query_groups(train_df["Query"]))
    unseen_mask = ~query_groups(eval_df["Query"]).isin(train_queries)
    exp2_unseen = _scores(ye[unseen_mask.to_numpy()], pred_full[unseen_mask.to_numpy()])
    _print_block("Experiment 2: UNSEEN-only (honest generalisation)", exp2_unseen)

    # ---- Persist artifacts ----
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    metrics = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sklearn_version": sklearn.__version__,
        "model": "LogisticRegression",
        "model_params": CLASSIFIER_PARAMS,
        "features": {
            "n_features": int(X_all.shape[1]),
            "vectorizer": "FeatureUnion(word 1-2 gram + char_wb 3-5 gram) -> VarianceThreshold",
        },
        "datasets": {
            "train": {"file": TRAIN_DATASET.name, "rows": int(len(train_df))},
            "eval": {"file": eval_path.name, "rows": int(len(eval_df))},
            "overlap_note": "unseen-only excludes queries that match training after lowercasing and normalizing whitespace",
        },
        "experiment_1": exp1,
        "experiment_2_full": exp2_full,
        "experiment_2_unseen": exp2_unseen,
        "headline": {key: exp2_unseen[key] for key in ("accuracy", "precision", "recall", "f1")},
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model      -> {MODEL_PATH}")
    print(f"Saved vectorizer -> {VECTORIZER_PATH}")
    print(f"Saved metrics    -> {METRICS_PATH}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
