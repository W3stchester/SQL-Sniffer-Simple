"""
Dev-only hyperparameter & feature quick-test tool for SQL-Sniffer.

Search hyperparameters without publishing an active model.

Usage:
    python ml/quick_test.py [--config PATH]
      - Runs the Cartesian product of configured parameters on a single grouped
        fold (or full n-fold CV with mean & std when split.fold == "all").
      - Never overwrites ml/artifacts/ and never saves experimental models.
      - Writes config.json, results.csv, and metrics.json to
        ml/results/qtYYYYMMDD_HHMMSS/.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import sklearn
from sklearn.model_selection import StratifiedGroupKFold

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import RESULTS_DIR
from ml.datasets import dataset_reference, exclude_seen, grouped_rows, query_groups
from ml.evaluation import RANDOM_STATE
from ml.evaluation import score_metrics as _scores, timestamp_tag as _timestamp_tag, utc_now_iso as _utc_now_iso
from ml.experiment_config import (
    SUPPORTED_ALGORITHMS, _resolve_path, expand_quick_test_trials,
    load_and_validate_quick_test_config, validate_trial,
)
from ml.inference import predict_labels, score_queries
from ml.preprocess import (
    DEFAULT_INFERENCE_CONFIG, DEFAULT_PREPROCESSING_CONFIG, build_vectorizer, describe_vectorizer,
    load_dataset, normalize_queries,
)


def _selected_folds(
    queries,
    labels,
    n_splits: int = 5,
    fold: int | str = 0,
    shuffle: bool = True,
    random_state: int | None = RANDOM_STATE,
) -> list[tuple[int, Any, Any]]:
    groups = query_groups(queries, normalization_version=2)
    splitter_kwargs: dict[str, Any] = {"n_splits": n_splits, "shuffle": shuffle}
    if shuffle:
        splitter_kwargs["random_state"] = random_state
    splitter = StratifiedGroupKFold(**splitter_kwargs)
    folds = list(splitter.split(queries, labels, groups))
    if fold == "all":
        return [(idx, tr, te) for idx, (tr, te) in enumerate(folds)]
    if isinstance(fold, int) and 0 <= fold < len(folds):
        tr, te = folds[fold]
        return [(fold, tr, te)]
    raise ValueError(f"Fold index {fold!r} out of range for n_splits={n_splits}.")


def _flatten_trial_row(
    trial: dict[str, Any],
    *,
    status: str,
    error: str,
    duration_sec: float,
    n_features: int | None,
    scores: dict[str, Any] | None,
    metrics_std: dict[str, float] | None,
    val_scores: dict[str, Any] | None,
    metrics_list: list[str],
    include_std: bool,
    include_val: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "trial_id": trial["trial_id"],
        "status": status,
        "error": error,
        "duration_sec": round(duration_sec, 3),
        "n_features": n_features if n_features is not None else "",
        "eval_threshold": trial["threshold"],
    }
    if include_val:
        row["val_threshold"] = trial.get("val_threshold", trial["threshold"])
        row["val_samples"] = val_scores["samples"] if val_scores else ""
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
    prep = trial.get("preprocessing") or DEFAULT_PREPROCESSING_CONFIG
    sw = (trial.get("inference") or DEFAULT_INFERENCE_CONFIG).get("sliding_window") or DEFAULT_INFERENCE_CONFIG["sliding_window"]
    row["prep_normalize_sql"] = prep.get("normalize_sql", False)
    row["inf_sw_enabled"] = sw.get("enabled", False)
    row["inf_sw_window"] = sw.get("window_size", 200)
    row["inf_sw_stride"] = sw.get("stride", 100)

    for metric in metrics_list:
        val = scores.get(metric) if scores else None
        row[metric] = "" if val is None else val
        if include_std:
            sval = metrics_std.get(metric) if metrics_std else None
            row[f"{metric}_std"] = "" if sval is None else sval

    cm = scores.get("confusion_matrix") if scores else None
    for cm_key in ("tn", "fp", "fn", "tp"):
        row[cm_key] = "" if not cm else cm[cm_key]

    if include_val:
        for metric in metrics_list:
            vval = val_scores.get(metric) if val_scores else None
            row[f"val_{metric}"] = "" if vval is None else vval
        vcm = val_scores.get("confusion_matrix") if val_scores else None
        for cm_key in ("tn", "fp", "fn", "tp"):
            row[f"val_{cm_key}"] = "" if not vcm else vcm[cm_key]
    return row


def _aggregate_fold_scores(
    fold_scores: list[dict[str, Any]], metrics_list: list[str]
) -> tuple[dict[str, Any], dict[str, float]]:
    if len(fold_scores) == 1:
        return fold_scores[0], {}

    aggregated: dict[str, Any] = {}
    stds: dict[str, float] = {}
    for metric in metrics_list:
        vals = [float(s[metric]) for s in fold_scores if isinstance(s.get(metric), (int, float))]
        if vals:
            aggregated[metric] = statistics.mean(vals)
            stds[metric] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        else:
            aggregated[metric] = None

    cm_total = {
        key: sum(int(s["confusion_matrix"][key]) for s in fold_scores)
        for key in ("tn", "fp", "fn", "tp")
    }
    aggregated["confusion_matrix"] = cm_total
    aggregated["samples"] = sum(int(s["samples"]) for s in fold_scores)
    return aggregated, stds


def _format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total_sec = int(round(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}h {mins:02d}m"
    if mins > 0:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


class _ProgressTracker:
    """Lightweight CLI progress bar with live stage text (no external deps)."""

    def __init__(self, total_trials: int, total_models: int, width: int = 22) -> None:
        self.total = max(0, total_trials)
        self.total_models = max(0, total_models)
        self.width = width
        self.done = 0
        self.ok = 0
        self.invalid = 0
        self.failed = 0
        self.models_fitted = 0
        self.cache_hits = 0
        self.stage = "initializing"
        self.start_time = time.time()
        self.trials_start_time: float | None = None
        self.is_tty = bool(sys.stdout.isatty())
        self._last_len = 0

    def _bar(self, current: int, total: int) -> str:
        if total <= 0:
            return "[" + "#" * self.width + "]"
        ratio = min(1.0, max(0.0, current / total))
        filled = int(round(ratio * self.width))
        return "[" + "#" * filled + "-" * (self.width - filled) + "]"

    def _percent(self) -> int:
        return int(round((self.done / self.total) * 100)) if self.total > 0 else 100

    def _eta_seconds(self) -> float | None:
        if self.trials_start_time is None:
            return None
        elapsed = time.time() - self.trials_start_time
        rem_models = self.total_models - self.models_fitted
        if self.models_fitted > 0 and rem_models > 0:
            return (elapsed / self.models_fitted) * rem_models
        if self.done > 0 and self.total > self.done:
            return (elapsed / self.done) * (self.total - self.done)
        if self.done >= self.total:
            return 0.0
        return None

    def _status_line(self) -> str:
        elapsed = _format_duration(time.time() - self.start_time)
        eta = _format_duration(self._eta_seconds())
        counts = f"ok={self.ok} inv={self.invalid} fail={self.failed}"
        models = f"models={self.models_fitted}/{self.total_models}"
        bar = self._bar(self.done, self.total)
        line = (
            f"{bar} {self._percent():3d}% ({self.done}/{self.total}) | "
            f"{counts} | {models} | {elapsed} ETA {eta} | {self.stage}"
        )
        cols = shutil.get_terminal_size((120, 24)).columns
        if len(line) >= cols:
            line = line[: max(10, cols - 4)] + "..."
        return line

    def _clear_line(self) -> None:
        if self.is_tty and self._last_len > 0:
            sys.stdout.write("\r" + " " * self._last_len + "\r")
            sys.stdout.flush()
            self._last_len = 0

    def _draw(self) -> None:
        if not self.is_tty:
            return
        line = self._status_line()
        pad = max(0, self._last_len - len(line))
        sys.stdout.write("\r" + line + " " * pad)
        sys.stdout.flush()
        self._last_len = len(line)

    def start_trials(self) -> None:
        if self.trials_start_time is None:
            self.trials_start_time = time.time()

    def set_stage(self, stage: str, *, announce: bool = False) -> None:
        self.stage = stage
        if self.is_tty:
            self._draw()
        elif announce:
            print(f"[stage] {stage}", flush=True)

    def log(self, message: str) -> None:
        if self.is_tty:
            self._clear_line()
            print(message, flush=True)
            self._draw()
        else:
            print(message, flush=True)

    def complete_trial(self, status: str, message: str) -> None:
        self.done += 1
        if status == "ok":
            self.ok += 1
        elif status == "invalid":
            self.invalid += 1
        else:
            self.failed += 1
        if self.is_tty:
            self._clear_line()
            print(message, flush=True)
            if self.done < self.total:
                self._draw()
        else:
            bar = self._bar(self.done, self.total)
            eta = _format_duration(self._eta_seconds())
            print(
                f"{bar} {self._percent():3d}% {message} "
                f"[ok={self.ok} inv={self.invalid} fail={self.failed} "
                f"models={self.models_fitted}/{self.total_models} ETA {eta}]",
                flush=True,
            )

    def finish(self) -> None:
        self._clear_line()


def run_quick_test(config_path: Path | None = None) -> Path:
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
    val_cfg = cfg["validation"]
    use_val = bool(val_cfg["enabled"])
    val_primary = val_cfg["primary_metric"] or primary_metric
    algorithm = cfg["classifier"]["algorithm"]
    clf_cls = SUPPORTED_ALGORITHMS[algorithm]

    val_path: Path | None = None
    if use_val:
        val_path = _resolve_path(val_cfg["path"])
        if not val_path.is_file():
            raise FileNotFoundError(f"Validation CSV not found: {val_path}")
        val_cfg["path"] = str(val_path)

    out_dir = RESULTS_DIR / f"qt{_timestamp_tag()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    config_out = out_dir / "config.json"
    results_out = out_dir / "results.csv"
    metrics_out = out_dir / "metrics.json"
    best_config_out = out_dir / "best-config.json"

    def _model_cache_key(trial: dict[str, Any]) -> str:
        return json.dumps(
            {
                "classifier_params": trial["classifier_params"],
                "word": trial["word"],
                "char": trial["char"],
                "combination": trial["combination"],
                "feature_selection": trial["feature_selection"],
                "preprocessing": trial["preprocessing"],
                "inference": trial["inference"],
            },
            sort_keys=True,
        )

    def _feature_cache_key(trial: dict[str, Any]) -> str:
        return json.dumps(
            {
                "word": trial["word"],
                "char": trial["char"],
                "combination": trial["combination"],
                "feature_selection": trial["feature_selection"],
                "preprocessing": trial["preprocessing"],
            },
            sort_keys=True,
        )

    unique_model_keys = {_model_cache_key(t) for t in trials if validate_trial(t) is None}
    unique_feature_keys = {_feature_cache_key(t) for t in trials if validate_trial(t) is None}
    progress = _ProgressTracker(total_trials=total, total_models=len(unique_model_keys))

    t_start = time.time()
    progress.start_time = t_start
    is_full_cv = split_cfg["fold"] == "all"
    mode_label = (
        f"full {split_cfg['n_splits']}-fold CV"
        if is_full_cv
        else f"single grouped fold {split_cfg['fold']}/{split_cfg['n_splits']}"
    )
    print(
        f"Quick Test starting: {total} trial(s) ({len(unique_model_keys)} unique model(s), "
        f"{len(unique_feature_keys)} unique vectorizer(s)) on {mode_label}"
    )
    print(f"  dataset: {train_path}")
    if use_val:
        print(f"  val set: {val_path} (unseen_only={val_cfg['unseen_only']})")
    print(f"  output : {out_dir}")

    rows: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    invalid = 0
    best_record: dict[str, Any] | None = None
    best_rank = (float("-inf"), 0)
    ranking_metric = val_primary if use_val else primary_metric

    try:
        progress.set_stage("loading train dataset", announce=True)
        raw_train = load_dataset(train_path)
        train_df, train_quality = grouped_rows(raw_train, normalization_version=2)
        queries, labels = train_df["Query"], train_df["Label"]
        y_all_np = labels.to_numpy()

        progress.set_stage(
            f"preparing {split_cfg['n_splits']}-fold StratifiedGroupKFold split",
            announce=True,
        )
        folds = _selected_folds(
            queries,
            labels,
            n_splits=split_cfg["n_splits"],
            fold=split_cfg["fold"],
            shuffle=split_cfg["shuffle"],
            random_state=split_cfg["random_state"],
        )
        if len(folds) == 1:
            _, tr0, te0 = folds[0]
            progress.log(f"  fold split: train={len(tr0):,}, test={len(te0):,}")
        else:
            progress.log(f"  folds prepared: {len(folds)} grouped folds")

        val_eval_queries = None
        val_eval_labels = None
        val_total_rows = 0
        val_eval_rows = 0
        if use_val and val_path is not None:
            progress.set_stage("loading validation dataset", announce=True)
            val_df = load_dataset(val_path)
            val_total_rows = int(len(val_df))
            if val_cfg["unseen_only"]:
                progress.set_stage(
                    "filtering unseen validation queries (query_groups)", announce=True
                )
                val_df = exclude_seen(val_df, [raw_train], normalization_version=2)
            val_df, val_quality = grouped_rows(val_df, normalization_version=2)
            if val_df.empty:
                raise ValueError("No validation queries after filtering overlap and conflicting labels")
            val_eval_queries, val_eval_labels = val_df["Query"], val_df["Label"]
            val_eval_rows = len(val_df)
            progress.log(f"  val rows  : {val_eval_rows:,} evaluated (of {val_total_rows:,} total)")

        # Group trials by feature config so each unique vectorizer is fitted only once
        # and only one vectorized matrix set is kept in memory at a time.
        feature_groups: dict[str, list[dict[str, Any]]] = {}
        for trial in trials:
            feature_groups.setdefault(_feature_cache_key(trial), []).append(trial)
        ordered_trials = [trial for group in feature_groups.values() for trial in sorted(group, key=_model_cache_key)]

        # Single-entry vectorizer cache (O(1) RAM) + model probability cache for thresholds.
        active_feature_key: str | None = None
        active_fold_matrices: list[tuple[Any, Any, Any, Any, int, Any, Any]] = []
        active_val_matrices: tuple[Any, Any, Any] | None = None
        last_model_key = None
        last_result = None
        progress.start_trials()

        for trial in ordered_trials:
            tid = trial["trial_id"]
            t0 = time.time()
            progress.set_stage(f"trial {tid}/{total}: validating parameters")
            validation_error = validate_trial(trial)
            if validation_error is not None:
                invalid += 1
                progress.complete_trial(
                    "invalid", f"  [{tid}/{total}] INVALID | {validation_error}"
                )
                rows.append(
                    _flatten_trial_row(
                        trial,
                        status="invalid",
                        error=validation_error,
                        duration_sec=time.time() - t0,
                        n_features=None,
                        scores=None,
                        metrics_std=None,
                        val_scores=None,
                        metrics_list=metrics_list,
                        include_std=is_full_cv,
                        include_val=use_val,
                    )
                )
                continue

            try:
                cache_key = _model_cache_key(trial)
                used_cache = cache_key == last_model_key and last_result is not None
                if not used_cache:
                    last_result = None
                    model_num = progress.models_fitted + 1
                    norm_sql = bool(trial["preprocessing"]["normalize_sql"])
                    sw_trial = trial["inference"]["sliding_window"]
                    fkey = _feature_cache_key(trial)
                    if fkey != active_feature_key:
                        # Free previous matrices before building the next feature pipeline
                        active_feature_key = None
                        active_fold_matrices = []
                        active_val_matrices = None
                        new_fold_matrices: list[tuple[Any, Any, Any, Any, int, Any, Any]] = []
                        for fold_pos, (_, train_idx, test_idx) in enumerate(folds, start=1):
                            progress.set_stage(
                                f"trial {tid}/{total}: vectorizing fold {fold_pos}/{len(folds)} "
                                f"(model {model_num}/{len(unique_model_keys)})"
                            )
                            q_train, y_train = queries.iloc[train_idx], labels.iloc[train_idx]
                            q_test, y_test = queries.iloc[test_idx], labels.iloc[test_idx]
                            vectorizer = build_vectorizer(
                                word_config=trial["word"],
                                char_config=trial["char"],
                                combination_config=trial["combination"],
                                feature_selection_config=trial["feature_selection"],
                            )
                            q_train_in = normalize_queries(q_train) if norm_sql else q_train
                            q_test_in = normalize_queries(q_test) if norm_sql else q_test
                            X_train = vectorizer.fit_transform(q_train_in)
                            X_test = vectorizer.transform(q_test_in)
                            new_fold_matrices.append(
                                (X_train, y_train, X_test, y_test, int(X_train.shape[1]), vectorizer, q_test)
                            )

                        new_val_matrices: tuple[Any, Any, Any] | None = None
                        if use_val and val_eval_queries is not None:
                            progress.set_stage(
                                f"trial {tid}/{total}: vectorizing full train + validation "
                                f"(model {model_num}/{len(unique_model_keys)})"
                            )
                            full_vec = build_vectorizer(
                                word_config=trial["word"],
                                char_config=trial["char"],
                                combination_config=trial["combination"],
                                feature_selection_config=trial["feature_selection"],
                            )
                            queries_in = normalize_queries(queries) if norm_sql else queries
                            val_in = normalize_queries(val_eval_queries) if norm_sql else val_eval_queries
                            X_all = full_vec.fit_transform(queries_in)
                            X_val = full_vec.transform(val_in)
                            new_val_matrices = (X_all, X_val, full_vec)

                        active_fold_matrices = new_fold_matrices
                        active_val_matrices = new_val_matrices
                        active_feature_key = fkey

                    cv_preds_cache: list[tuple[Any, Any, Any]] = []
                    fold_features: list[int] = []
                    for fold_pos, (X_train, y_train, X_test, y_test, n_feat, fold_vec, q_test_raw) in enumerate(
                        active_fold_matrices, start=1
                    ):
                        progress.set_stage(
                            f"trial {tid}/{total}: fitting fold {fold_pos}/{len(folds)} "
                            f"(model {model_num}/{len(unique_model_keys)})"
                        )
                        fold_features.append(n_feat)
                        classifier = clf_cls(**trial["classifier_params"])
                        classifier.fit(X_train, y_train)
                        y_score, fallback, _ = score_queries(
                            classifier, fold_vec, q_test_raw, features=X_test,
                            normalize_sql=norm_sql, sliding_window=sw_trial, normalization_version=2,
                        )
                        cv_preds_cache.append((y_test, y_score, fallback))

                    val_pred_cache: tuple[Any, Any] | None = None
                    if use_val and active_val_matrices is not None:
                        progress.set_stage(
                            f"trial {tid}/{total}: fitting full train for validation "
                            f"(model {model_num}/{len(unique_model_keys)})"
                        )
                        X_all, X_val, full_vec = active_val_matrices
                        full_clf = clf_cls(**trial["classifier_params"])
                        full_clf.fit(X_all, y_all_np)
                        vy_score, vfallback, _ = score_queries(
                            full_clf, full_vec, val_eval_queries, features=X_val,
                            normalize_sql=norm_sql, sliding_window=sw_trial, normalization_version=2,
                        )
                        val_pred_cache = (vy_score, vfallback)

                    last_model_key = cache_key
                    last_result = (
                        cv_preds_cache,
                        round(statistics.mean(fold_features)),
                        val_pred_cache,
                    )
                    progress.models_fitted += 1
                else:
                    progress.cache_hits += 1
                    progress.set_stage(
                        f"trial {tid}/{total}: scoring cached model (thr={trial['threshold']})"
                    )

                cv_preds_cache, avg_features, val_pred_cache = last_result
                fold_scores = [
                    _scores(
                        y_test,
                        predict_labels(y_score, fallback, trial["threshold"]),
                        y_score=y_score,
                        metrics_list=metrics_list,
                    )
                    for y_test, y_score, fallback in cv_preds_cache
                ]
                scores, metrics_std = _aggregate_fold_scores(fold_scores, metrics_list)

                val_scores: dict[str, Any] | None = None
                if use_val and val_pred_cache is not None and val_eval_labels is not None:
                    vy_score, vfallback = val_pred_cache
                    vthr = trial["val_threshold"]
                    val_scores = _scores(
                        val_eval_labels,
                        predict_labels(vy_score, vfallback, vthr),
                        y_score=vy_score,
                        metrics_list=metrics_list,
                    )

                duration = time.time() - t0
                succeeded += 1

                primary_val = scores.get(primary_metric)
                std_val = metrics_std.get(primary_metric)
                p_str = f"{primary_val:.2f}%" if isinstance(primary_val, (int, float)) else "n/a"
                if is_full_cv and isinstance(std_val, (int, float)):
                    p_str += f" +/- {std_val:.2f}"
                val_msg = ""
                if use_val and val_scores is not None:
                    vv = val_scores.get(val_primary)
                    vv_str = f"{vv:.2f}%" if isinstance(vv, (int, float)) else "n/a"
                    val_msg = f" | val_{val_primary}={vv_str} (val_thr={trial['val_threshold']})"
                cache_tag = " [cached]" if used_cache else ""
                progress.complete_trial(
                    "ok",
                    f"  [{tid}/{total}] OK      | {primary_metric}={p_str} | "
                    f"thr={trial['threshold']}{val_msg} | features={avg_features:,} | "
                    f"{duration:.2f}s{cache_tag}",
                )

                rows.append(
                    _flatten_trial_row(
                        trial,
                        status="ok",
                        error="",
                        duration_sec=duration,
                        n_features=avg_features,
                        scores=scores,
                        metrics_std=metrics_std if is_full_cv else None,
                        val_scores=val_scores,
                        metrics_list=metrics_list,
                        include_std=is_full_cv,
                        include_val=use_val,
                    )
                )

                rank_value = (
                    val_scores.get(ranking_metric)
                    if (use_val and val_scores is not None)
                    else primary_val
                )
                rank = (float(rank_value), -tid) if isinstance(rank_value, (int, float)) else None
                if rank is not None and rank > best_rank:
                    best_rank = rank
                    best_record = {
                        "trial_id": tid,
                        "ranked_on": "validation" if use_val else "cv",
                        "primary_metric": ranking_metric,
                        "primary_score": rank_value,
                        "n_features": avg_features,
                        "duration_sec": round(duration, 3),
                        "vectorizer": describe_vectorizer(
                            word_config=trial["word"],
                            char_config=trial["char"],
                            feature_selection_config=trial["feature_selection"],
                            preprocessing_config=trial["preprocessing"],
                        ),
                        "params": {
                            "classifier": {
                                "algorithm": algorithm,
                                "params": trial["classifier_params"],
                            },
                            "features": {
                                "word": trial["word"],
                                "char": trial["char"],
                                "combination": trial["combination"],
                            },
                            "feature_selection": trial["feature_selection"],
                            "preprocessing": trial["preprocessing"],
                            "inference": trial["inference"],
                            "evaluation": {"threshold": trial["val_threshold"] if use_val else trial["threshold"]},
                        },
                        "metrics": scores,
                    }
                    if is_full_cv:
                        best_record["metrics_std"] = metrics_std
                    if use_val and val_scores is not None:
                        best_record["params"]["validation"] = {
                            "threshold": trial["val_threshold"]
                        }
                        best_record["validation_metrics"] = val_scores
            except Exception as exc:
                duration = time.time() - t0
                failed += 1
                err_msg = f"{type(exc).__name__}: {exc}"
                progress.complete_trial("failed", f"  [{tid}/{total}] FAILED  | {err_msg}")
                rows.append(
                    _flatten_trial_row(
                        trial,
                        status="failed",
                        error=err_msg,
                        duration_sec=duration,
                        n_features=None,
                        scores=None,
                        metrics_std=None,
                        val_scores=None,
                        metrics_list=metrics_list,
                        include_std=is_full_cv,
                        include_val=use_val,
                    )
                )

        progress.set_stage("saving config.json, results.csv, and metrics.json", announce=True)
        config_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if rows:
            rows.sort(key=lambda r: r["trial_id"])
            with results_out.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)
    finally:
        progress.finish()

    total_duration = round(time.time() - t_start, 3)
    split_summary: dict[str, Any] = {
        "method": "StratifiedGroupKFold",
        "grouping": "normalization v2 + lowercase + whitespace + operator spacing",
        "n_splits": split_cfg["n_splits"],
        "fold": split_cfg["fold"],
        "folds_evaluated": len(folds),
        "shuffle": split_cfg["shuffle"],
        "random_state": split_cfg["random_state"],
    }
    if len(folds) == 1:
        _, tr0, te0 = folds[0]
        split_summary["train_size"] = int(len(tr0))
        split_summary["test_size"] = int(len(te0))

    validation_summary: dict[str, Any] = {"enabled": use_val}
    if use_val and val_path is not None:
        validation_summary.update(
            {
                "file": val_path.name,
                "path": str(val_path),
                "total_rows": val_total_rows,
                "evaluated_rows": val_eval_rows,
                "quality": val_quality,
                "sha256": dataset_reference(val_path, val_eval_rows)["sha256"],
                "unseen_only": bool(val_cfg["unseen_only"]),
                "primary_metric": val_primary,
                "thresholds": val_cfg["threshold"] or cfg["evaluation"]["threshold"],
            }
        )

    if best_record is not None:
        best_config = {
            **best_record["params"],
            "dataset": cfg["dataset"],
            "split": split_cfg,
            "evaluation": {
                **best_record["params"]["evaluation"],
                "metrics": metrics_list,
                "primary_metric": primary_metric,
            },
            "validation": {
                **val_cfg,
                "threshold": best_record["params"].get("validation", {}).get("threshold"),
            },
        }
        best_config_out.write_text(json.dumps(best_config, indent=2), encoding="utf-8")

    summary = {
        "generated_at": _utc_now_iso(),
        "mode": "quick_test",
        "sklearn_version": sklearn.__version__,
        "output_dir": str(out_dir),
        "config_json": config_out.name,
        "results_csv": results_out.name,
        "best_config_json": best_config_out.name if best_record is not None else None,
        "dataset": {**dataset_reference(train_path, len(train_df)), "quality": train_quality},
        "split": split_summary,
        "evaluation": {
            "metrics": metrics_list,
            "primary_metric": primary_metric,
            "thresholds": cfg["evaluation"]["threshold"],
            "scale": "percentage (0-100)",
        },
        "validation": validation_summary,
        "summary": {
            "total_trials": total,
            "succeeded": succeeded,
            "failed": failed,
            "invalid": invalid,
            "duration_sec": total_duration,
        },
        "best_trial": best_record,
    }
    metrics_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nQuick Test done in {total_duration:.2f}s ({succeeded} succeeded, {failed} failed)")
    if best_record is not None:
        print(
            f"Best trial: #{best_record['trial_id']} "
            f"({best_record['ranked_on']} {ranking_metric}={best_record['primary_score']:.2f}%)"
        )
    print(f"Saved config  -> {config_out}")
    print(f"Saved results -> {results_out}")
    print(f"Saved metrics -> {metrics_out}")
    if best_record is None:
        raise ValueError("No trial produced a usable ranking score; see the saved results")
    print(f"Saved training config -> {best_config_out}")
    return out_dir


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to JSON config file (supports arrays for grid search and split.fold='all' for full CV).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        run_quick_test(args.config)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
