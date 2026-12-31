"""
Train, quick-test, and evaluate the SQL-Sniffer logistic-regression detector.

Modes:
  Default (train):
    python ml/train_model.py [--eval-dataset PATH]
    python ml/train_model.py --train-dataset PATH [--eval-dataset PATH]
      - With default train dataset: writes ML_model.pkl, vectorizer.joblib,
        and metrics.json to ml/artifacts/.
      - With --train-dataset: writes artifacts to ml/results/trainYYYYMMDD_HHMMSS/
        without overwriting ml/artifacts/.

  Holdout only:
    python ml/train_model.py --holdout-only [--train-dataset PATH]
      - Evaluates Experiment 1 (grouped holdout) without writing artifacts.

  Quick test (single-fold grid search):
    python ml/train_model.py --quick-test [--config PATH]
      - Runs Cartesian product of configured parameters on one grouped fold.
      - Never overwrites ml/artifacts/ and never saves experimental models.
      - Writes config.json, results.csv, and metrics.json to
        ml/results/qtYYYYMMDD_HHMMSS/.

  Evaluate only (no retraining):
    python ml/train_model.py --evaluate-only [--eval-dataset PATH] [--eval-output PATH]
      - Loads saved ML_model.pkl and vectorizer.joblib (zero fit/fit_transform).
      - Writes compatible metrics.json to ml/results/testYYYYMMDD_HHMMSS/metrics.json
        (or --eval-output).
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (  # noqa: E402
    BASE_DIR,
    DATA_DIR,
    EVAL_DATASET,
    METRICS_PATH,
    MODEL_PATH,
    RESULTS_DIR,
    TRAIN_DATASET,
    VECTORIZER_PATH,
)
from ml.preprocess import (  # noqa: E402
    DEFAULT_CHAR_CONFIG,
    DEFAULT_COMBINATION_CONFIG,
    DEFAULT_FEATURE_SELECTION_CONFIG,
    DEFAULT_WORD_CONFIG,
    build_vectorizer,
    describe_vectorizer,
    load_dataset,
)

RANDOM_STATE = 42
CLASSIFIER_PARAMS: dict[str, Any] = dict(
    C=4.0, solver="liblinear", max_iter=1000, class_weight="balanced"
)

SUPPORTED_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
SUPPORTED_ALGORITHMS = {"logistic_regression": LogisticRegression}
SUPPORTED_ANALYZERS = {"char", "char_wb"}
SUPPORTED_FS_METHODS = {"variance_threshold"}
SOLVER_PENALTIES: dict[str, set[Any]] = {
    "liblinear": {"l1", "l2"},
    "lbfgs": {"l2", None, "none"},
    "newton-cg": {"l2", None, "none"},
    "newton-cholesky": {"l2", None, "none"},
    "sag": {"l2", None, "none"},
    "saga": {"l1", "l2", "elasticnet", None, "none"},
}

ALLOWED_LR_PARAMS = {
    "C",
    "solver",
    "penalty",
    "l1_ratio",
    "max_iter",
    "class_weight",
    "tol",
    "fit_intercept",
    "dual",
    "random_state",
}


def build_default_quick_test_config() -> dict[str, Any]:
    """Build a fresh default config matching the current project defaults."""
    return {
        "dataset": {
            "train_path": str(TRAIN_DATASET),
        },
        "split": {
            "n_splits": 5,
            "fold": 0,
            "shuffle": True,
            "random_state": RANDOM_STATE,
        },
        "classifier": {
            "algorithm": "logistic_regression",
            "params": {k: [v] for k, v in CLASSIFIER_PARAMS.items()},
        },
        "features": {
            "word": {
                "enabled": [DEFAULT_WORD_CONFIG["enabled"]],
                "ngram_range": [list(DEFAULT_WORD_CONFIG["ngram_range"])],
                "min_df": [DEFAULT_WORD_CONFIG["min_df"]],
                "max_df": [DEFAULT_WORD_CONFIG["max_df"]],
                "max_features": [DEFAULT_WORD_CONFIG["max_features"]],
                "binary": [DEFAULT_WORD_CONFIG["binary"]],
                "sublinear_tf": [DEFAULT_WORD_CONFIG["sublinear_tf"]],
            },
            "char": {
                "enabled": [DEFAULT_CHAR_CONFIG["enabled"]],
                "analyzer": [DEFAULT_CHAR_CONFIG["analyzer"]],
                "ngram_range": [list(DEFAULT_CHAR_CONFIG["ngram_range"])],
                "min_df": [DEFAULT_CHAR_CONFIG["min_df"]],
                "max_df": [DEFAULT_CHAR_CONFIG["max_df"]],
                "max_features": [DEFAULT_CHAR_CONFIG["max_features"]],
                "binary": [DEFAULT_CHAR_CONFIG["binary"]],
            },
            "combination": {
                "word_weight": [DEFAULT_COMBINATION_CONFIG["word_weight"]],
                "char_weight": [DEFAULT_COMBINATION_CONFIG["char_weight"]],
            },
        },
        "feature_selection": {
            "enabled": [DEFAULT_FEATURE_SELECTION_CONFIG["enabled"]],
            "method": [DEFAULT_FEATURE_SELECTION_CONFIG["method"]],
            "threshold": [DEFAULT_FEATURE_SELECTION_CONFIG["threshold"]],
        },
        "evaluation": {
            "metrics": list(SUPPORTED_METRICS),
            "primary_metric": "f1",
        },
    }


def _timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path
    candidate = BASE_DIR / path
    return candidate if candidate.exists() else path


def _scores(
    y_true,
    y_pred,
    y_score=None,
    metrics_list: list[str] | None = None,
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    requested = set(metrics_list) if metrics_list is not None else {
        "accuracy", "precision", "recall", "f1"
    }
    result: dict[str, Any] = {}
    if "accuracy" in requested:
        result["accuracy"] = round(float(accuracy_score(y_true, y_pred)) * 100, 2)
    if "precision" in requested:
        result["precision"] = round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2)
    if "recall" in requested:
        result["recall"] = round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2)
    if "f1" in requested:
        result["f1"] = round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2)

    if "roc_auc" in requested or "pr_auc" in requested:
        has_both_classes = len(set(int(v) for v in y_true)) == 2
        if "roc_auc" in requested:
            result["roc_auc"] = (
                round(float(roc_auc_score(y_true, y_score)) * 100, 2)
                if (y_score is not None and has_both_classes)
                else None
            )
        if "pr_auc" in requested:
            result["pr_auc"] = (
                round(float(average_precision_score(y_true, y_score)) * 100, 2)
                if (y_score is not None and has_both_classes)
                else None
            )

    result["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    result["samples"] = int(len(y_true))
    return result


def _positive_scores(classifier, features):
    if not hasattr(classifier, "predict_proba"):
        return None
    classes = list(classifier.classes_)
    if 1 not in classes:
        return None
    return classifier.predict_proba(features)[:, classes.index(1)]


def _print_block(title: str, m: dict[str, Any]) -> None:
    if m.get("status") == "unavailable":
        print(f"\n=== {title} ===\n  Unavailable: {m.get('reason', 'missing data')}")
        return
    cm = m["confusion_matrix"]
    print(f"\n=== {title} ({m['samples']:,} samples) ===")
    print(f"  Accuracy : {m['accuracy']:.2f}%   Precision: {m['precision']:.2f}%")
    print(f"  Recall   : {m['recall']:.2f}%   F1-score : {m['f1']:.2f}%")
    print(f"  Confusion: TP={cm['tp']:,}  TN={cm['tn']:,}  FP={cm['fp']:,}  FN={cm['fn']:,}")


def query_groups(queries):
    return queries.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def _split_grouped_fold(
    queries,
    labels,
    n_splits: int = 5,
    fold: int = 0,
    shuffle: bool = True,
    random_state: int | None = RANDOM_STATE,
):
    groups = query_groups(queries)
    splitter_kwargs: dict[str, Any] = {"n_splits": n_splits, "shuffle": shuffle}
    if shuffle:
        splitter_kwargs["random_state"] = random_state
    splitter = StratifiedGroupKFold(**splitter_kwargs)
    for idx, (train_indices, test_indices) in enumerate(splitter.split(queries, labels, groups)):
        if idx == fold:
            return train_indices, test_indices
    raise ValueError(f"Fold index {fold} out of range for n_splits={n_splits}.")


def evaluate_holdout(train_df) -> dict[str, Any]:
    queries, labels = train_df["Query"], train_df["Label"]
    train_indices, test_indices = _split_grouped_fold(
        queries, labels, n_splits=5, fold=0, shuffle=True, random_state=RANDOM_STATE
    )

    vectorizer = build_vectorizer()
    train_features = vectorizer.fit_transform(queries.iloc[train_indices])
    test_features = vectorizer.transform(queries.iloc[test_indices])
    classifier = LogisticRegression(**CLASSIFIER_PARAMS)
    classifier.fit(train_features, labels.iloc[train_indices])
    results = _scores(labels.iloc[test_indices], classifier.predict(test_features))
    results.update(train_size=int(len(train_indices)), test_size=int(len(test_indices)))
    return results


def _compute_unseen_scores(eval_df, ye, pred_full, train_path: Path | None) -> tuple[dict[str, Any], str]:
    if train_path is None or not train_path.is_file():
        reason = (
            f"training dataset not found for overlap check: {train_path}"
            if train_path is not None
            else "training dataset path is unavailable in saved metrics"
        )
        return (
            {"status": "unavailable", "reason": reason},
            f"unseen-only unavailable ({reason})",
        )

    train_df = load_dataset(train_path)
    train_queries = set(query_groups(train_df["Query"]))
    unseen_mask = ~query_groups(eval_df["Query"]).isin(train_queries)
    unseen_indices = unseen_mask.to_numpy()
    unseen_count = int(unseen_indices.sum())
    if unseen_count == 0:
        reason = "no unseen queries found relative to training dataset"
        return (
            {"status": "unavailable", "reason": reason, "samples": 0},
            f"unseen-only unavailable ({reason})",
        )
    scores = _scores(ye[unseen_indices], pred_full[unseen_indices])
    note = "unseen-only excludes queries that match training after lowercasing and normalizing whitespace"
    return scores, note


def _headline_from_scores(exp2_unseen: dict[str, Any], exp2_full: dict[str, Any]) -> dict[str, float]:
    source = exp2_unseen if "accuracy" in exp2_unseen else exp2_full
    return {key: source[key] for key in ("accuracy", "precision", "recall", "f1")}


# ---------------------------------------------------------------------------
# Mode 1: Default training / Holdout-only / Custom --train-dataset
# ---------------------------------------------------------------------------
def run_training(
    train_path: Path,
    eval_path: Path,
    *,
    holdout_only: bool = False,
    custom_train: bool = False,
) -> None:
    if not train_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")
    if not holdout_only and not eval_path.is_file():
        raise FileNotFoundError(
            f"Evaluation CSV not found: {eval_path}. "
            "Supply it with --eval-dataset or use --holdout-only to evaluate the training data."
        )

    t0 = time.time()
    print("Loading datasets...")
    train_df = load_dataset(train_path)
    print(f"  train (exp1): {len(train_df):,} rows  {train_df['Label'].value_counts().to_dict()}")
    exp1 = evaluate_holdout(train_df)
    _print_block("Experiment 1: within-distribution (grouped holdout)", exp1)
    if holdout_only:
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
    print("\nTraining final model on 100% of training data...")
    model = LogisticRegression(**CLASSIFIER_PARAMS).fit(X_all, y_all)

    # ---- Experiment 2: generalisation to independent evaluation dataset ----
    print(f"\nExperiment 2 -- generalisation to {eval_path.name}")
    Xe = vectorizer.transform(eval_df["Query"])
    ye = eval_df["Label"].to_numpy()
    pred_full = model.predict(Xe)
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Experiment 2: full {eval_path.name}", exp2_full)

    train_queries = set(query_groups(train_df["Query"]))
    unseen_mask = ~query_groups(eval_df["Query"]).isin(train_queries)
    unseen_arr = unseen_mask.to_numpy()
    if int(unseen_arr.sum()) > 0:
        exp2_unseen = _scores(ye[unseen_arr], pred_full[unseen_arr])
        overlap_note = (
            "unseen-only excludes queries that match training after lowercasing and normalizing whitespace"
        )
    else:
        exp2_unseen = {
            "status": "unavailable",
            "reason": "no unseen queries found relative to training dataset",
            "samples": 0,
        }
        overlap_note = "unseen-only unavailable (no unseen queries found relative to training dataset)"
    _print_block("Experiment 2: UNSEEN-only (honest generalisation)", exp2_unseen)

    if custom_train:
        out_dir = RESULTS_DIR / f"train{_timestamp_tag()}"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_out = out_dir / MODEL_PATH.name
        vec_out = out_dir / VECTORIZER_PATH.name
        metrics_out = out_dir / METRICS_PATH.name
    else:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        model_out = MODEL_PATH
        vec_out = VECTORIZER_PATH
        metrics_out = METRICS_PATH

    joblib.dump(model, model_out)
    joblib.dump(vectorizer, vec_out)

    train_meta: dict[str, Any] = {"file": train_path.name, "rows": int(len(train_df))}
    eval_meta: dict[str, Any] = {"file": eval_path.name, "rows": int(len(eval_df))}
    if custom_train:
        train_meta["path"] = str(train_path)
        eval_meta["path"] = str(eval_path)

    metrics = {
        "generated_at": _utc_now_iso(),
        "sklearn_version": sklearn.__version__,
        "model": "LogisticRegression",
        "model_params": CLASSIFIER_PARAMS,
        "features": {
            "n_features": int(X_all.shape[1]),
            "vectorizer": describe_vectorizer(),
        },
        "datasets": {
            "train": train_meta,
            "eval": eval_meta,
            "overlap_note": overlap_note,
        },
        "experiment_1": exp1,
        "experiment_2_full": exp2_full,
        "experiment_2_unseen": exp2_unseen,
        "headline": _headline_from_scores(exp2_unseen, exp2_full),
    }
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved model      -> {model_out}")
    print(f"Saved vectorizer -> {vec_out}")
    print(f"Saved metrics    -> {metrics_out}")
    print(f"Done in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Mode 2: Evaluate-only (zero retraining / zero fit)
# ---------------------------------------------------------------------------
def _locate_reference_train_dataset(base_metrics: dict[str, Any] | None) -> Path | None:
    if base_metrics:
        train_info = (base_metrics.get("datasets") or {}).get("train") or {}
        if train_info.get("path"):
            p = _resolve_path(train_info["path"])
            if p.is_file():
                return p
            return p
        if train_info.get("file"):
            candidate = DATA_DIR / train_info["file"]
            if candidate.is_file():
                return candidate
            return candidate
    if TRAIN_DATASET.is_file():
        return TRAIN_DATASET
    return None


def run_evaluate_only(eval_path: Path, eval_output: Path | None = None) -> None:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Saved model not found: {MODEL_PATH}. Train a model first with `python ml/train_model.py`."
        )
    if not VECTORIZER_PATH.is_file():
        raise FileNotFoundError(
            f"Saved vectorizer not found: {VECTORIZER_PATH}. Train a model first with `python ml/train_model.py`."
        )
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation CSV not found: {eval_path}")

    t0 = time.time()
    print("Loading saved artifacts (evaluate-only mode, no training)...")
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    base_metrics: dict[str, Any] | None = None
    if METRICS_PATH.is_file():
        try:
            base_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Could not parse existing metrics file {METRICS_PATH}: {exc}") from exc

    eval_df = load_dataset(eval_path)
    print(f"  eval: {len(eval_df):,} rows  {eval_df['Label'].value_counts().to_dict()}")

    # Strictly transform + predict only (no fit / fit_transform).
    Xe = vectorizer.transform(eval_df["Query"])
    ye = eval_df["Label"].to_numpy()
    pred_full = model.predict(Xe)
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Evaluate-only: full {eval_path.name}", exp2_full)

    ref_train_path = _locate_reference_train_dataset(base_metrics)
    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, ref_train_path)
    _print_block("Evaluate-only: UNSEEN-only", exp2_unseen)

    metrics = copy.deepcopy(base_metrics) if base_metrics is not None else {
        "sklearn_version": sklearn.__version__,
        "model": type(model).__name__,
        "model_params": model.get_params() if hasattr(model, "get_params") else {},
        "features": {
            "n_features": int(Xe.shape[1]),
            "vectorizer": "loaded from saved vectorizer artifact",
        },
        "datasets": {
            "train": {"status": "unavailable", "reason": "base metrics.json not found"},
        },
        "experiment_1": {
            "status": "unavailable",
            "reason": "base metrics.json not found in saved artifacts",
        },
    }

    metrics["generated_at"] = _utc_now_iso()
    metrics.setdefault("datasets", {})
    metrics["datasets"]["eval"] = {
        "file": eval_path.name,
        "path": str(eval_path),
        "rows": int(len(eval_df)),
    }
    metrics["datasets"]["overlap_note"] = overlap_note
    metrics["experiment_2_full"] = exp2_full
    metrics["experiment_2_unseen"] = exp2_unseen
    metrics["headline"] = _headline_from_scores(exp2_unseen, exp2_full)

    if eval_output is not None:
        out_path = eval_output
    else:
        out_dir = RESULTS_DIR / f"test{_timestamp_tag()}"
        out_path = out_dir / "metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"\nSaved evaluation metrics -> {out_path}")
    print(f"Done in {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Mode 3: Quick Test (config-driven, single grouped fold, no artifact writes)
# ---------------------------------------------------------------------------
def _as_list(value: Any, *, allow_tuple: bool = False) -> list[Any]:
    if isinstance(value, list):
        return value
    if allow_tuple and isinstance(value, tuple):
        return list(value)
    return [value]


def _check_unknown_keys(mapping: dict[str, Any], allowed: set[str], prefix: str) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unknown config key(s) in {prefix}: {', '.join(unknown)}")


def _is_bool(v: Any) -> bool:
    return isinstance(v, bool)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_ngram_range(val: Any, name: str) -> list[int]:
    if not isinstance(val, (list, tuple)) or len(val) != 2:
        raise ValueError(f"{name} must be a 2-element list [min_n, max_n], got {val!r}.")
    lo, hi = val
    if not (_is_int(lo) and _is_int(hi)) or lo < 1 or hi < lo:
        raise ValueError(f"{name} must contain positive ints with min_n <= max_n, got {val!r}.")
    return [int(lo), int(hi)]


def _validate_df_value(val: Any, name: str) -> int | float:
    if _is_int(val):
        if val < 1:
            raise ValueError(f"{name} integer value must be >= 1, got {val!r}.")
        return int(val)
    if _is_number(val):
        f = float(val)
        if not (0.0 < f <= 1.0):
            raise ValueError(f"{name} float value must be in (0, 1], got {val!r}.")
        return f
    raise ValueError(f"{name} must be an int >= 1 or float in (0, 1], got {val!r}.")


def load_and_validate_quick_test_config(config_path: Path | None) -> dict[str, Any]:
    """Merge user JSON config (if any) over defaults and validate schema & types."""
    cfg = build_default_quick_test_config()
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        try:
            user_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON in config file {config_path}: {exc}") from exc
        if not isinstance(user_cfg, dict):
            raise ValueError("Top-level config JSON must be an object.")

        _check_unknown_keys(user_cfg, set(cfg.keys()), "root")

        if "dataset" in user_cfg:
            if not isinstance(user_cfg["dataset"], dict):
                raise ValueError("config.dataset must be an object.")
            _check_unknown_keys(user_cfg["dataset"], {"train_path"}, "dataset")
            cfg["dataset"].update(user_cfg["dataset"])

        if "split" in user_cfg:
            if not isinstance(user_cfg["split"], dict):
                raise ValueError("config.split must be an object.")
            _check_unknown_keys(
                user_cfg["split"], {"n_splits", "fold", "shuffle", "random_state"}, "split"
            )
            cfg["split"].update(user_cfg["split"])

        if "classifier" in user_cfg:
            clf_user = user_cfg["classifier"]
            if not isinstance(clf_user, dict):
                raise ValueError("config.classifier must be an object.")
            _check_unknown_keys(clf_user, {"algorithm", "params"}, "classifier")
            if "algorithm" in clf_user:
                cfg["classifier"]["algorithm"] = clf_user["algorithm"]
            if "params" in clf_user:
                if not isinstance(clf_user["params"], dict):
                    raise ValueError("config.classifier.params must be an object.")
                # Replace params with normalized user params overlaid on defaults only when omitted?
                # Keep defaults for omitted keys, validate unknown LR params clearly.
                _check_unknown_keys(clf_user["params"], ALLOWED_LR_PARAMS, "classifier.params")
                for k, v in clf_user["params"].items():
                    cfg["classifier"]["params"][k] = _as_list(v)

        if "features" in user_cfg:
            feat_user = user_cfg["features"]
            if not isinstance(feat_user, dict):
                raise ValueError("config.features must be an object.")
            _check_unknown_keys(feat_user, {"word", "char", "combination"}, "features")
            for sub in ("word", "char", "combination"):
                if sub in feat_user:
                    if not isinstance(feat_user[sub], dict):
                        raise ValueError(f"config.features.{sub} must be an object.")
                    _check_unknown_keys(
                        feat_user[sub], set(cfg["features"][sub].keys()), f"features.{sub}"
                    )
                    for k, v in feat_user[sub].items():
                        if k == "ngram_range":
                            # Allow either [1, 2] or [[1, 2], [1, 3]].
                            if isinstance(v, list) and len(v) == 2 and all(_is_int(x) for x in v):
                                cfg["features"][sub][k] = [v]
                            elif isinstance(v, list):
                                cfg["features"][sub][k] = v
                            else:
                                raise ValueError(
                                    f"features.{sub}.ngram_range must be [min, max] or a list of ranges."
                                )
                        else:
                            cfg["features"][sub][k] = _as_list(v)

        if "feature_selection" in user_cfg:
            fs_user = user_cfg["feature_selection"]
            if not isinstance(fs_user, dict):
                raise ValueError("config.feature_selection must be an object.")
            _check_unknown_keys(
                fs_user, set(cfg["feature_selection"].keys()), "feature_selection"
            )
            for k, v in fs_user.items():
                cfg["feature_selection"][k] = _as_list(v)

        if "evaluation" in user_cfg:
            ev_user = user_cfg["evaluation"]
            if not isinstance(ev_user, dict):
                raise ValueError("config.evaluation must be an object.")
            _check_unknown_keys(ev_user, {"metrics", "primary_metric"}, "evaluation")
            cfg["evaluation"].update(ev_user)

    # ---- Validate normalized config ----
    if not isinstance(cfg["dataset"]["train_path"], str) or not cfg["dataset"]["train_path"].strip():
        raise ValueError("dataset.train_path must be a non-empty string.")

    split = cfg["split"]
    if not _is_int(split["n_splits"]) or split["n_splits"] < 2:
        raise ValueError(f"split.n_splits must be an integer >= 2, got {split['n_splits']!r}.")
    if not _is_int(split["fold"]) or not (0 <= split["fold"] < split["n_splits"]):
        raise ValueError(
            f"split.fold must be an integer in [0, {split['n_splits'] - 1}], got {split['fold']!r}."
        )
    if not _is_bool(split["shuffle"]):
        raise ValueError(f"split.shuffle must be a boolean, got {split['shuffle']!r}.")
    if split["random_state"] is not None and not _is_int(split["random_state"]):
        raise ValueError(
            f"split.random_state must be an integer or null, got {split['random_state']!r}."
        )

    algo = cfg["classifier"]["algorithm"]
    if algo not in SUPPORTED_ALGORITHMS:
        supported = ", ".join(sorted(SUPPORTED_ALGORITHMS))
        raise ValueError(
            f"Unsupported classifier.algorithm: {algo!r}. Supported: {supported}"
        )
    for k, vals in cfg["classifier"]["params"].items():
        if not vals:
            raise ValueError(f"classifier.params.{k} must not be an empty list.")

    # Validate feature arrays (element-level checks).
    word = cfg["features"]["word"]
    char = cfg["features"]["char"]
    combo = cfg["features"]["combination"]
    fs = cfg["feature_selection"]

    for section_name, section in (
        ("features.word", word),
        ("features.char", char),
        ("features.combination", combo),
        ("feature_selection", fs),
    ):
        for k, vals in section.items():
            if not vals:
                raise ValueError(f"{section_name}.{k} must not be an empty list.")

    for v in word["enabled"]:
        if not _is_bool(v):
            raise ValueError(f"features.word.enabled values must be booleans, got {v!r}.")
    word["ngram_range"] = [_validate_ngram_range(v, "features.word.ngram_range") for v in word["ngram_range"]]
    word["min_df"] = [_validate_df_value(v, "features.word.min_df") for v in word["min_df"]]
    word["max_df"] = [_validate_df_value(v, "features.word.max_df") for v in word["max_df"]]
    for v in word["max_features"]:
        if v is not None and (not _is_int(v) or v < 1):
            raise ValueError(f"features.word.max_features must be int >= 1 or null, got {v!r}.")
    for k in ("binary", "sublinear_tf"):
        for v in word[k]:
            if not _is_bool(v):
                raise ValueError(f"features.word.{k} values must be booleans, got {v!r}.")

    for v in char["enabled"]:
        if not _is_bool(v):
            raise ValueError(f"features.char.enabled values must be booleans, got {v!r}.")
    for v in char["analyzer"]:
        if v not in SUPPORTED_ANALYZERS:
            raise ValueError(
                f"features.char.analyzer must be one of {sorted(SUPPORTED_ANALYZERS)}, got {v!r}."
            )
    char["ngram_range"] = [_validate_ngram_range(v, "features.char.ngram_range") for v in char["ngram_range"]]
    char["min_df"] = [_validate_df_value(v, "features.char.min_df") for v in char["min_df"]]
    char["max_df"] = [_validate_df_value(v, "features.char.max_df") for v in char["max_df"]]
    for v in char["max_features"]:
        if v is not None and (not _is_int(v) or v < 1):
            raise ValueError(f"features.char.max_features must be int >= 1 or null, got {v!r}.")
    for v in char["binary"]:
        if not _is_bool(v):
            raise ValueError(f"features.char.binary values must be booleans, got {v!r}.")

    for k in ("word_weight", "char_weight"):
        for v in combo[k]:
            if not _is_number(v) or float(v) <= 0:
                raise ValueError(f"features.combination.{k} values must be positive numbers, got {v!r}.")

    for v in fs["enabled"]:
        if not _is_bool(v):
            raise ValueError(f"feature_selection.enabled values must be booleans, got {v!r}.")
    for v in fs["method"]:
        if v not in SUPPORTED_FS_METHODS:
            raise ValueError(
                f"feature_selection.method must be one of {sorted(SUPPORTED_FS_METHODS)}, got {v!r}."
            )
    for v in fs["threshold"]:
        if not _is_number(v) or float(v) < 0:
            raise ValueError(f"feature_selection.threshold values must be >= 0, got {v!r}.")

    ev = cfg["evaluation"]
    metrics_list = ev["metrics"]
    if not isinstance(metrics_list, list) or not metrics_list:
        raise ValueError("evaluation.metrics must be a non-empty list.")
    invalid_metrics = [m for m in metrics_list if m not in SUPPORTED_METRICS]
    if invalid_metrics:
        raise ValueError(
            f"Unsupported evaluation.metrics: {invalid_metrics}. Supported: {list(SUPPORTED_METRICS)}"
        )
    if ev["primary_metric"] not in metrics_list:
        raise ValueError(
            f"evaluation.primary_metric {ev['primary_metric']!r} must be included in evaluation.metrics {metrics_list}."
        )

    return cfg


def _expand_section(section: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(section.keys())
    return [dict(zip(keys, values)) for values in itertools.product(*(section[k] for k in keys))]


def expand_quick_test_trials(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the Cartesian product of all tunable parameters into independent trials."""
    clf_combos = _expand_section(cfg["classifier"]["params"])
    word_combos = _expand_section(cfg["features"]["word"])
    char_combos = _expand_section(cfg["features"]["char"])
    combo_combos = _expand_section(cfg["features"]["combination"])
    fs_combos = _expand_section(cfg["feature_selection"])

    trials: list[dict[str, Any]] = []
    for idx, (clf_p, word_p, char_p, comb_p, fs_p) in enumerate(
        itertools.product(clf_combos, word_combos, char_combos, combo_combos, fs_combos),
        start=1,
    ):
        trials.append(
            {
                "trial_id": idx,
                "classifier_params": dict(clf_p),
                "word": dict(word_p),
                "char": dict(char_p),
                "combination": dict(comb_p),
                "feature_selection": dict(fs_p),
            }
        )
    return trials


def validate_trial(trial: dict[str, Any]) -> str | None:
    """Return an error message if the trial combination is invalid, else None."""
    word = trial["word"]
    char = trial["char"]
    if not word["enabled"] and not char["enabled"]:
        return "Both features.word and features.char are disabled."

    for name, sec in (("word", word), ("char", char)):
        if sec["enabled"]:
            min_df, max_df = sec["min_df"], sec["max_df"]
            if type(min_df) is type(max_df) and min_df > max_df:
                return f"{name}.min_df ({min_df}) cannot exceed {name}.max_df ({max_df})."

    params = trial["classifier_params"]
    solver = params.get("solver", "lbfgs")
    if solver not in SOLVER_PENALTIES:
        return f"Unsupported LogisticRegression solver: {solver!r}."

    penalty = params.get("penalty", "l2")
    if penalty not in SOLVER_PENALTIES[solver]:
        return f"Solver {solver!r} does not support penalty={penalty!r}."

    l1_ratio = params.get("l1_ratio")
    if penalty == "elasticnet":
        if not _is_number(l1_ratio) or not (0.0 <= float(l1_ratio) <= 1.0):
            return f"penalty='elasticnet' requires l1_ratio in [0, 1], got {l1_ratio!r}."
    elif l1_ratio is not None:
        return f"l1_ratio is only valid when penalty='elasticnet' (got penalty={penalty!r})."

    if "C" in params and (not _is_number(params["C"]) or float(params["C"]) <= 0):
        return f"LogisticRegression C must be a positive number, got {params['C']!r}."
    if "max_iter" in params and (not _is_int(params["max_iter"]) or params["max_iter"] < 1):
        return f"LogisticRegression max_iter must be an integer >= 1, got {params['max_iter']!r}."
    if "class_weight" in params:
        cw = params["class_weight"]
        if cw not in (None, "balanced") and not isinstance(cw, dict):
            return f"Invalid class_weight value: {cw!r}."
    return None


def _flatten_trial_row(
    trial: dict[str, Any],
    *,
    status: str,
    error: str,
    duration_sec: float,
    n_features: int | None,
    scores: dict[str, Any] | None,
    metrics_list: list[str],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "trial_id": trial["trial_id"],
        "status": status,
        "error": error,
        "duration_sec": round(duration_sec, 3),
        "n_features": n_features if n_features is not None else "",
    }
    for k, v in trial["classifier_params"].items():
        row[f"clf_{k}"] = json.dumps(v) if isinstance(v, (dict, list)) else ("" if v is None else v)
    for k, v in trial["word"].items():
        row[f"word_{k}"] = json.dumps(v) if isinstance(v, list) else ("" if v is None else v)
    for k, v in trial["char"].items():
        row[f"char_{k}"] = json.dumps(v) if isinstance(v, list) else ("" if v is None else v)
    for k, v in trial["combination"].items():
        row[f"combo_{k}"] = v
    for k, v in trial["feature_selection"].items():
        row[f"fs_{k}"] = v

    for metric in metrics_list:
        val = scores.get(metric) if scores else None
        row[metric] = "" if val is None else val

    cm = scores.get("confusion_matrix") if scores else None
    for cm_key in ("tn", "fp", "fn", "tp"):
        row[cm_key] = "" if not cm else cm[cm_key]
    return row


def run_quick_test(config_path: Path | None = None) -> None:
    cfg = load_and_validate_quick_test_config(config_path)
    train_path = _resolve_path(cfg["dataset"]["train_path"])
    if not train_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")
    cfg["dataset"]["train_path"] = str(train_path)

    trials = expand_quick_test_trials(cfg)
    total = len(trials)
    metrics_list: list[str] = list(cfg["evaluation"]["metrics"])
    primary_metric: str = cfg["evaluation"]["primary_metric"]
    split_cfg = cfg["split"]
    algorithm = cfg["classifier"]["algorithm"]
    clf_cls = SUPPORTED_ALGORITHMS[algorithm]

    out_dir = RESULTS_DIR / f"qt{_timestamp_tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    config_out = out_dir / "config.json"
    results_out = out_dir / "results.csv"
    metrics_out = out_dir / "metrics.json"

    t_start = time.time()
    print(f"Quick Test starting: {total} trial(s) on single grouped fold {split_cfg['fold']}/{split_cfg['n_splits']}")
    print(f"  dataset: {train_path}")
    print(f"  output : {out_dir}")

    train_df = load_dataset(train_path)
    queries, labels = train_df["Query"], train_df["Label"]
    train_idx, test_idx = _split_grouped_fold(
        queries,
        labels,
        n_splits=split_cfg["n_splits"],
        fold=split_cfg["fold"],
        shuffle=split_cfg["shuffle"],
        random_state=split_cfg["random_state"],
    )
    q_train, y_train = queries.iloc[train_idx], labels.iloc[train_idx]
    q_test, y_test = queries.iloc[test_idx], labels.iloc[test_idx]
    print(f"  fold split: train={len(train_idx):,}, test={len(test_idx):,}")

    rows: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    best_record: dict[str, Any] | None = None
    best_score: float = float("-inf")

    for trial in trials:
        tid = trial["trial_id"]
        t0 = time.time()
        validation_error = validate_trial(trial)
        if validation_error is not None:
            failed += 1
            print(f"  [{tid}/{total}] INVALID | {validation_error}")
            rows.append(
                _flatten_trial_row(
                    trial,
                    status="invalid",
                    error=validation_error,
                    duration_sec=time.time() - t0,
                    n_features=None,
                    scores=None,
                    metrics_list=metrics_list,
                )
            )
            continue

        try:
            vectorizer = build_vectorizer(
                word_config=trial["word"],
                char_config=trial["char"],
                combination_config=trial["combination"],
                feature_selection_config=trial["feature_selection"],
            )
            X_train = vectorizer.fit_transform(q_train)
            X_test = vectorizer.transform(q_test)

            classifier = clf_cls(**trial["classifier_params"])
            classifier.fit(X_train, y_train)
            y_pred = classifier.predict(X_test)
            y_score = (
                _positive_scores(classifier, X_test)
                if ("roc_auc" in metrics_list or "pr_auc" in metrics_list)
                else None
            )
            scores = _scores(y_test, y_pred, y_score=y_score, metrics_list=metrics_list)
            duration = time.time() - t0
            succeeded += 1

            primary_val = scores.get(primary_metric)
            p_str = f"{primary_val:.2f}%" if isinstance(primary_val, (int, float)) else "n/a"
            print(
                f"  [{tid}/{total}] OK      | {primary_metric}={p_str} | "
                f"features={X_train.shape[1]:,} | {duration:.2f}s"
            )

            rows.append(
                _flatten_trial_row(
                    trial,
                    status="ok",
                    error="",
                    duration_sec=duration,
                    n_features=int(X_train.shape[1]),
                    scores=scores,
                    metrics_list=metrics_list,
                )
            )

            if isinstance(primary_val, (int, float)) and primary_val > best_score:
                best_score = float(primary_val)
                best_record = {
                    "trial_id": tid,
                    "primary_metric": primary_metric,
                    "primary_score": primary_val,
                    "n_features": int(X_train.shape[1]),
                    "duration_sec": round(duration, 3),
                    "vectorizer": describe_vectorizer(
                        word_config=trial["word"],
                        char_config=trial["char"],
                        feature_selection_config=trial["feature_selection"],
                    ),
                    "params": {
                        "classifier": {"algorithm": algorithm, "params": trial["classifier_params"]},
                        "features": {
                            "word": trial["word"],
                            "char": trial["char"],
                            "combination": trial["combination"],
                        },
                        "feature_selection": trial["feature_selection"],
                    },
                    "metrics": scores,
                }
        except Exception as exc:
            duration = time.time() - t0
            failed += 1
            err_msg = f"{type(exc).__name__}: {exc}"
            print(f"  [{tid}/{total}] FAILED  | {err_msg}")
            rows.append(
                _flatten_trial_row(
                    trial,
                    status="failed",
                    error=err_msg,
                    duration_sec=duration,
                    n_features=None,
                    scores=None,
                    metrics_list=metrics_list,
                )
            )

    config_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if rows:
        fieldnames = list(rows[0].keys())
        with results_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    total_duration = round(time.time() - t_start, 3)
    summary = {
        "generated_at": _utc_now_iso(),
        "mode": "quick_test",
        "sklearn_version": sklearn.__version__,
        "output_dir": str(out_dir),
        "config_json": config_out.name,
        "results_csv": results_out.name,
        "dataset": {
            "file": train_path.name,
            "path": str(train_path),
            "rows": int(len(train_df)),
        },
        "split": {
            "method": "StratifiedGroupKFold",
            "grouping": "lowercase + strip + collapsed whitespace query",
            "n_splits": split_cfg["n_splits"],
            "fold": split_cfg["fold"],
            "shuffle": split_cfg["shuffle"],
            "random_state": split_cfg["random_state"],
            "train_size": int(len(train_idx)),
            "test_size": int(len(test_idx)),
        },
        "evaluation": {
            "metrics": metrics_list,
            "primary_metric": primary_metric,
            "scale": "percentage (0-100)",
        },
        "summary": {
            "total_trials": total,
            "succeeded": succeeded,
            "failed": failed,
            "duration_sec": total_duration,
        },
        "best_trial": best_record,
    }
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(
        f"\nQuick Test done in {total_duration:.2f}s "
        f"({succeeded} succeeded, {failed} failed)"
    )
    if best_record is not None:
        print(
            f"Best trial: #{best_record['trial_id']} "
            f"({primary_metric}={best_record['primary_score']:.2f}%)"
        )
    print(f"Saved config  -> {config_out}")
    print(f"Saved results -> {results_out}")
    print(f"Saved metrics -> {metrics_out}")


# ---------------------------------------------------------------------------
# CLI parsing & dispatch
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--holdout-only",
        action="store_true",
        help="Evaluate grouped holdout (Experiment 1) without writing artifacts.",
    )
    modes.add_argument(
        "--quick-test",
        action="store_true",
        help="Run a single-fold parameter grid search and save outputs under ml/results/qt*/.",
    )
    modes.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate saved artifacts on an evaluation CSV without retraining.",
    )

    parser.add_argument(
        "--train-dataset",
        type=Path,
        help="Path to a custom training CSV. Saves artifacts under ml/results/train*/ (unless --holdout-only).",
    )
    parser.add_argument(
        "--eval-dataset",
        type=Path,
        help="Path to the independent evaluation CSV (default: config.EVAL_DATASET).",
    )
    parser.add_argument(
        "--eval-output",
        type=Path,
        help="Optional JSON output path for --evaluate-only (default: ml/results/test*/metrics.json).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to JSON experiment config file for --quick-test.",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.holdout_only:
        if args.eval_dataset is not None:
            parser.error("--eval-dataset cannot be used with --holdout-only.")
        if args.eval_output is not None:
            parser.error("--eval-output can only be used with --evaluate-only.")
        if args.config is not None:
            parser.error("--config can only be used with --quick-test.")
        return

    if args.evaluate_only:
        if args.train_dataset is not None:
            parser.error("--train-dataset cannot be used with --evaluate-only.")
        if args.config is not None:
            parser.error("--config can only be used with --quick-test.")
        return

    if args.quick_test:
        if args.train_dataset is not None:
            parser.error("--train-dataset cannot be used with --quick-test (set dataset.train_path in --config instead).")
        if args.eval_dataset is not None:
            parser.error("--eval-dataset cannot be used with --quick-test.")
        if args.eval_output is not None:
            parser.error("--eval-output can only be used with --evaluate-only.")
        return

    # Default / custom --train-dataset training mode
    if args.eval_output is not None:
        parser.error("--eval-output can only be used with --evaluate-only.")
    if args.config is not None:
        parser.error("--config can only be used with --quick-test.")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)

    try:
        if args.quick_test:
            run_quick_test(args.config)
            return

        if args.evaluate_only:
            eval_path = args.eval_dataset or EVAL_DATASET
            run_evaluate_only(eval_path, args.eval_output)
            return

        custom_train = args.train_dataset is not None
        train_path = args.train_dataset or TRAIN_DATASET
        eval_path = args.eval_dataset or EVAL_DATASET
        run_training(
            train_path,
            eval_path,
            holdout_only=args.holdout_only,
            custom_train=custom_train,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
