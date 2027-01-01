"""
Train and evaluate the SQL-Sniffer logistic-regression detector.

Usage:
    python ml/train_model.py [--eval-dataset PATH] [--config PATH]
    python ml/train_model.py --train-dataset PATH [--eval-dataset PATH] [--config PATH]
    python ml/train_model.py --evaluate-only [--eval-dataset PATH]
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from datetime import datetime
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
    BASE_DIR, DATA_DIR, EVAL_DATASET, METRICS_PATH, MODEL_PATH,
    RESULTS_DIR, TRAIN_DATASET, VECTORIZER_PATH,
)
from ml.preprocess import (  # noqa: E402
    DEFAULT_INFERENCE_CONFIG,
    DEFAULT_PREPROCESSING_CONFIG,
    build_vectorizer,
    describe_vectorizer,
    generate_sliding_windows,
    load_dataset,
    normalize_queries,
)

RANDOM_STATE = 42
CLASSIFIER_PARAMS: dict[str, Any] = dict(C=4.0, solver="liblinear", max_iter=1000, class_weight="balanced")


def _timestamp_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _utc_now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


_OP_SPACING_RE = r"\s*(--|/\*|\*/|!=|<>|<=|>=|[=<>(),;+\-*/])\s*"


def query_groups(queries):
    return (
        queries.str.lower()
        .str.strip()
        .str.replace(_OP_SPACING_RE, r" \1 ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def _positive_scores(classifier, features):
    if not hasattr(classifier, "predict_proba"):
        return None
    classes = list(classifier.classes_)
    return classifier.predict_proba(features)[:, classes.index(1)] if 1 in classes else None


def _normalize_preprocessing_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    raw = cfg if isinstance(cfg, dict) else {}
    norm = raw.get("normalize_sql", DEFAULT_PREPROCESSING_CONFIG["normalize_sql"])
    return {"normalize_sql": norm if isinstance(norm, bool) else DEFAULT_PREPROCESSING_CONFIG["normalize_sql"]}


def _normalize_inference_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    default_sw = DEFAULT_INFERENCE_CONFIG["sliding_window"]
    raw_sw = cfg.get("sliding_window") if isinstance(cfg, dict) else None
    if not isinstance(raw_sw, dict):
        return {"sliding_window": dict(default_sw)}
    enabled = raw_sw.get("enabled", default_sw["enabled"])
    ws = raw_sw.get("window_size", default_sw["window_size"])
    st = raw_sw.get("stride", default_sw["stride"])
    if (
        not isinstance(enabled, bool)
        or not isinstance(ws, int) or isinstance(ws, bool) or ws < 20
        or not isinstance(st, int) or isinstance(st, bool) or st < 1 or st > ws
    ):
        return {"sliding_window": dict(default_sw)}
    return {"sliding_window": {"enabled": enabled, "window_size": ws, "stride": st}}


def _read_preprocessing_config(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(metrics, dict):
        return _normalize_preprocessing_config(metrics.get("preprocessing"))
    return _normalize_preprocessing_config(None)


def _read_inference_config(metrics: dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(metrics, dict):
        return _normalize_inference_config(metrics.get("inference"))
    return _normalize_inference_config(None)


def score_queries(
    classifier,
    vectorizer,
    queries,
    *,
    normalize_sql: bool = False,
    sliding_window: dict[str, Any] | None = None,
    window_batch_size: int = 10_000,
):
    """Score queries with optional SQL normalization and sliding-window max-pooling.

    Returns (y_score_list_or_None, fallback_pred_or_None, X_full).
    """
    raw_list = list(queries)
    proc_list = normalize_queries(raw_list) if normalize_sql else raw_list
    X_full = vectorizer.transform(proc_list)
    full_scores = _positive_scores(classifier, X_full)
    if full_scores is None:
        return None, classifier.predict(X_full), X_full

    scores = [float(s) for s in full_scores]
    sw = sliding_window if isinstance(sliding_window, dict) else {}
    if sw.get("enabled"):
        ws = int(sw.get("window_size", 200))
        st = int(sw.get("stride", 100))
        win_pairs: list[tuple[int, str]] = []
        for idx, text in enumerate(proc_list):
            if len(text) > ws:
                for win in generate_sliding_windows(text, window_size=ws, stride=st):
                    win_pairs.append((idx, win))
        for start in range(0, len(win_pairs), window_batch_size):
            chunk = win_pairs[start : start + window_batch_size]
            X_chunk = vectorizer.transform([w for _, w in chunk])
            chunk_scores = _positive_scores(classifier, X_chunk)
            if chunk_scores is not None:
                for (parent_idx, _), ws_score in zip(chunk, chunk_scores):
                    val = float(ws_score)
                    if val > scores[parent_idx]:
                        scores[parent_idx] = val
    return scores, None, X_full


def _predict_with_threshold(classifier, features, threshold: float = 0.5):
    y_score = _positive_scores(classifier, features)
    if y_score is None:
        return classifier.predict(features), None
    return [1 if float(s) >= threshold else 0 for s in y_score], y_score


def _scores(y_true, y_pred, y_score=None, metrics_list: list[str] | None = None) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    requested = set(metrics_list) if metrics_list is not None else {"accuracy", "precision", "recall", "f1"}
    out: dict[str, Any] = {}
    if "accuracy" in requested:
        out["accuracy"] = round(float(accuracy_score(y_true, y_pred)) * 100, 2)
    if "precision" in requested:
        out["precision"] = round(float(precision_score(y_true, y_pred, zero_division=0)) * 100, 2)
    if "recall" in requested:
        out["recall"] = round(float(recall_score(y_true, y_pred, zero_division=0)) * 100, 2)
    if "f1" in requested:
        out["f1"] = round(float(f1_score(y_true, y_pred, zero_division=0)) * 100, 2)
    if "roc_auc" in requested or "pr_auc" in requested:
        both = len(set(int(v) for v in y_true)) == 2
        if "roc_auc" in requested:
            out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)) * 100, 2) if (y_score is not None and both) else None
        if "pr_auc" in requested:
            out["pr_auc"] = round(float(average_precision_score(y_true, y_score)) * 100, 2) if (y_score is not None and both) else None
    out["confusion_matrix"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    out["samples"] = int(len(y_true))
    return out


def _print_block(title: str, m: dict[str, Any]) -> None:
    if m.get("status") == "unavailable":
        print(f"\n=== {title} ===\n  Unavailable: {m.get('reason', 'missing data')}")
        return
    cm = m["confusion_matrix"]
    print(f"\n=== {title} ({m['samples']:,} samples) ===")
    print(f"  Accuracy : {m['accuracy']:.2f}%   Precision: {m['precision']:.2f}%")
    print(f"  Recall   : {m['recall']:.2f}%   F1-score : {m['f1']:.2f}%")
    print(f"  Confusion: TP={cm['tp']:,}  TN={cm['tn']:,}  FP={cm['fp']:,}  FN={cm['fn']:,}")


def _headline_from_scores(exp2_unseen: dict[str, Any], exp2_full: dict[str, Any]) -> dict[str, float]:
    src = exp2_unseen if "accuracy" in exp2_unseen else exp2_full
    return {k: src[k] for k in ("accuracy", "precision", "recall", "f1")}


def _split_grouped_fold(queries, labels, n_splits=5, fold=0, shuffle=True, random_state=RANDOM_STATE):
    kw: dict[str, Any] = {"n_splits": n_splits, "shuffle": shuffle}
    if shuffle:
        kw["random_state"] = random_state
    for idx, (tr, te) in enumerate(StratifiedGroupKFold(**kw).split(queries, labels, query_groups(queries))):
        if idx == fold:
            return tr, te
    raise ValueError(f"Fold index {fold} out of range for n_splits={n_splits}.")


def evaluate_holdout(train_df, *, word_config=None, char_config=None, combination_config=None,
                     feature_selection_config=None, classifier_params=None, split_config=None,
                     threshold=0.5, preprocessing_config=None, inference_config=None):
    queries, labels = train_df["Query"], train_df["Label"]
    sp = split_config or {}
    fold = 0 if sp.get("fold", 0) == "all" else sp.get("fold", 0)
    tr, te = _split_grouped_fold(
        queries, labels, sp.get("n_splits", 5), fold, sp.get("shuffle", True), sp.get("random_state", RANDOM_STATE)
    )
    prep_cfg = _normalize_preprocessing_config(preprocessing_config)
    inf_cfg = _normalize_inference_config(inference_config)
    vec = build_vectorizer(word_config=word_config, char_config=char_config,
                           combination_config=combination_config, feature_selection_config=feature_selection_config)
    tr_queries = normalize_queries(queries.iloc[tr]) if prep_cfg["normalize_sql"] else queries.iloc[tr]
    X_tr = vec.fit_transform(tr_queries)
    clf = LogisticRegression(**(classifier_params or CLASSIFIER_PARAMS)).fit(X_tr, labels.iloc[tr])
    y_score, fallback, _ = score_queries(
        clf, vec, queries.iloc[te],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    preds = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
    res = _scores(labels.iloc[te], preds)
    res.update(train_size=int(len(tr)), test_size=int(len(te)))
    return res


def _compute_unseen_scores(eval_df, ye, pred_full, train_path: Path | None) -> tuple[dict[str, Any], str]:
    if train_path is None or not train_path.is_file():
        reason = f"training dataset not found: {train_path}" if train_path else "training dataset path unavailable"
        return {"status": "unavailable", "reason": reason}, f"unseen-only unavailable ({reason})"
    train_queries = set(query_groups(load_dataset(train_path)["Query"]))
    mask = (~query_groups(eval_df["Query"]).isin(train_queries)).to_numpy()
    if int(mask.sum()) == 0:
        reason = "no unseen queries found relative to training dataset"
        return {"status": "unavailable", "reason": reason, "samples": 0}, f"unseen-only unavailable ({reason})"
    if isinstance(pred_full, list):
        pred_unseen = [p for p, keep in zip(pred_full, getattr(mask, "_data", mask)) if keep]
    else:
        pred_unseen = pred_full[mask]
    return _scores(ye[mask], pred_unseen), "unseen-only excludes queries matching training after lowercasing, whitespace, and operator-spacing normalization"


def _load_optional_config(config_path: Path) -> dict[str, Any]:
    try:
        from ml.quick_test import load_single_training_config
    except ImportError as exc:
        raise ValueError("Using --config requires ml/quick_test.py (dev helper).") from exc
    return load_single_training_config(config_path)


def run_training(train_path: Path, eval_path: Path, *, custom_train: bool = False, config_path: Path | None = None) -> None:
    word_cfg = char_cfg = combo_cfg = fs_cfg = split_cfg = None
    prep_cfg = _normalize_preprocessing_config(None)
    inf_cfg = _normalize_inference_config(None)
    clf_params, threshold = dict(CLASSIFIER_PARAMS), 0.5
    if config_path is not None:
        cfg = _load_optional_config(config_path)
        word_cfg, char_cfg, combo_cfg = cfg["word"], cfg["char"], cfg["combination"]
        fs_cfg, clf_params, split_cfg, threshold = cfg["feature_selection"], cfg["classifier_params"], cfg["split"], float(cfg["threshold"])
        prep_cfg = _normalize_preprocessing_config(cfg.get("preprocessing"))
        inf_cfg = _normalize_inference_config(cfg.get("inference"))
        if not custom_train:
            train_path = cfg["train_path"]

    if not train_path.is_file():
        raise FileNotFoundError(f"Training CSV not found: {train_path}")
    if not eval_path.is_file():
        raise FileNotFoundError(f"Evaluation CSV not found: {eval_path}. Supply it with --eval-dataset.")

    t0 = time.time()
    train_df = load_dataset(train_path)
    print(f"train (exp1): {len(train_df):,} rows  {train_df['Label'].value_counts().to_dict()}")
    exp1 = evaluate_holdout(
        train_df, word_config=word_cfg, char_config=char_cfg, combination_config=combo_cfg,
        feature_selection_config=fs_cfg, classifier_params=clf_params, split_config=split_cfg,
        threshold=threshold, preprocessing_config=prep_cfg, inference_config=inf_cfg,
    )
    _print_block("Experiment 1: within-distribution (grouped holdout)", exp1)

    eval_df = load_dataset(eval_path)
    print(f"eval  (exp2): {len(eval_df):,} rows  {eval_df['Label'].value_counts().to_dict()}")

    vectorizer = build_vectorizer(word_config=word_cfg, char_config=char_cfg,
                                  combination_config=combo_cfg, feature_selection_config=fs_cfg)
    fit_queries = normalize_queries(train_df["Query"]) if prep_cfg["normalize_sql"] else train_df["Query"]
    X_all, y_all = vectorizer.fit_transform(fit_queries), train_df["Label"].to_numpy()
    model = LogisticRegression(**clf_params).fit(X_all, y_all)

    ye = eval_df["Label"].to_numpy()
    y_score, fallback, _ = score_queries(
        model, vectorizer, eval_df["Query"],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    pred_full = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Experiment 2: full {eval_path.name}", exp2_full)

    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, train_path)
    _print_block("Experiment 2: UNSEEN-only (honest generalisation)", exp2_unseen)

    out_dir = (RESULTS_DIR / f"train{_timestamp_tag()}") if custom_train else MODEL_PATH.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    model_out, vec_out, metrics_out = out_dir / MODEL_PATH.name, out_dir / VECTORIZER_PATH.name, out_dir / METRICS_PATH.name
    joblib.dump(model, model_out)
    joblib.dump(vectorizer, vec_out)

    train_meta: dict[str, Any] = {"file": train_path.name, "rows": int(len(train_df))}
    eval_meta: dict[str, Any] = {"file": eval_path.name, "rows": int(len(eval_df))}
    if custom_train:
        train_meta["path"], eval_meta["path"] = str(train_path), str(eval_path)

    metrics = {
        "generated_at": _utc_now_iso(), "sklearn_version": sklearn.__version__,
        "model": "LogisticRegression", "model_params": clf_params, "threshold": threshold,
        "preprocessing": prep_cfg,
        "inference": inf_cfg,
        "features": {
            "n_features": int(X_all.shape[1]),
            "vectorizer": describe_vectorizer(
                word_config=word_cfg, char_config=char_cfg,
                feature_selection_config=fs_cfg, preprocessing_config=prep_cfg,
            ),
        },
        "datasets": {"train": train_meta, "eval": eval_meta, "overlap_note": overlap_note},
        "experiment_1": exp1, "experiment_2_full": exp2_full, "experiment_2_unseen": exp2_unseen,
        "headline": _headline_from_scores(exp2_unseen, exp2_full),
    }
    metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved outputs to {out_dir} ({time.time() - t0:.1f}s):")
    print(f"  model      -> {model_out}")
    print(f"  vectorizer -> {vec_out}")
    print(f"  metrics    -> {metrics_out}")


def _locate_reference_train(base_metrics: dict[str, Any] | None) -> Path | None:
    if base_metrics:
        ti = (base_metrics.get("datasets") or {}).get("train") or {}
        if ti.get("path"):
            p = Path(ti["path"])
            return p if p.is_absolute() or p.exists() else (BASE_DIR / p if (BASE_DIR / p).exists() else p)
        if ti.get("file"):
            return DATA_DIR / ti["file"]
    return TRAIN_DATASET if TRAIN_DATASET.is_file() else None


def _read_threshold(metrics: dict[str, Any] | None, default: float = 0.5) -> float:
    if isinstance(metrics, dict):
        raw = metrics.get("threshold")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and 0.0 < float(raw) < 1.0:
            return float(raw)
    return default


def run_evaluate_only(eval_path: Path) -> None:
    for p, label in ((MODEL_PATH, "model"), (VECTORIZER_PATH, "vectorizer"), (eval_path, "evaluation CSV")):
        if not p.is_file():
            raise FileNotFoundError(f"Saved {label} not found: {p}")

    t0 = time.time()
    model, vectorizer = joblib.load(MODEL_PATH), joblib.load(VECTORIZER_PATH)
    base_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.is_file() else None
    threshold = _read_threshold(base_metrics)
    prep_cfg = _read_preprocessing_config(base_metrics)
    inf_cfg = _read_inference_config(base_metrics)

    eval_df = load_dataset(eval_path)
    ye = eval_df["Label"].to_numpy()
    y_score, fallback, Xe = score_queries(
        model, vectorizer, eval_df["Query"],
        normalize_sql=prep_cfg["normalize_sql"],
        sliding_window=inf_cfg["sliding_window"],
    )
    pred_full = fallback if y_score is None else [1 if float(s) >= threshold else 0 for s in y_score]
    exp2_full = _scores(ye, pred_full)
    _print_block(f"Evaluate-only: full {eval_path.name} (threshold={threshold})", exp2_full)

    exp2_unseen, overlap_note = _compute_unseen_scores(eval_df, ye, pred_full, _locate_reference_train(base_metrics))
    _print_block(f"Evaluate-only: UNSEEN-only (threshold={threshold})", exp2_unseen)

    metrics = copy.deepcopy(base_metrics) if base_metrics is not None else {
        "sklearn_version": sklearn.__version__, "model": type(model).__name__,
        "model_params": model.get_params() if hasattr(model, "get_params") else {},
        "features": {"n_features": int(Xe.shape[1]), "vectorizer": "loaded from saved artifact"},
        "datasets": {"train": {"status": "unavailable", "reason": "base metrics.json not found"}},
        "experiment_1": {"status": "unavailable", "reason": "base metrics.json not found"},
    }
    metrics["generated_at"] = _utc_now_iso()
    metrics["threshold"] = threshold
    metrics["preprocessing"] = prep_cfg
    metrics["inference"] = inf_cfg
    metrics.setdefault("datasets", {})["eval"] = {"file": eval_path.name, "path": str(eval_path), "rows": int(len(eval_df))}
    metrics["datasets"]["overlap_note"] = overlap_note
    metrics.update(experiment_2_full=exp2_full, experiment_2_unseen=exp2_unseen,
                   headline=_headline_from_scores(exp2_unseen, exp2_full))

    out_dir = RESULTS_DIR / f"test{_timestamp_tag()}"
    out_path = out_dir / "metrics.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved outputs to {out_dir} ({time.time() - t0:.1f}s):")
    print(f"  metrics -> {out_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--evaluate-only", action="store_true", help="Evaluate saved artifacts without retraining.")
    p.add_argument("--train-dataset", type=Path, help="Custom training CSV (saves under ml/results/train*/).")
    p.add_argument("--eval-dataset", type=Path, help="Evaluation CSV (default: config.EVAL_DATASET).")
    p.add_argument("--config", type=Path, help="Optional single-value JSON config (uses ml/quick_test.py).")
    return p


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.evaluate_only:
        if args.train_dataset is not None:
            parser.error("--train-dataset cannot be used with --evaluate-only.")
        if args.config is not None:
            parser.error("--config cannot be used with --evaluate-only.")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    try:
        if args.evaluate_only:
            run_evaluate_only(args.eval_dataset or EVAL_DATASET)
        else:
            run_training(args.train_dataset or TRAIN_DATASET, args.eval_dataset or EVAL_DATASET,
                         custom_train=args.train_dataset is not None, config_path=args.config)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
