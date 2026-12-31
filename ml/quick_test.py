"""
Dev-only hyperparameter & feature quick-test tool for SQL-Sniffer.

Safe to delete after development without affecting ml/train_model.py or the API.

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
import itertools
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import BASE_DIR, RESULTS_DIR, TRAIN_DATASET  # noqa: E402
from ml.preprocess import (  # noqa: E402
    DEFAULT_CHAR_CONFIG,
    DEFAULT_COMBINATION_CONFIG,
    DEFAULT_FEATURE_SELECTION_CONFIG,
    DEFAULT_WORD_CONFIG,
    build_vectorizer,
    describe_vectorizer,
    load_dataset,
)
from ml.train_model import (  # noqa: E402
    CLASSIFIER_PARAMS,
    RANDOM_STATE,
    _predict_with_threshold,
    _scores,
    _timestamp_tag,
    _utc_now_iso,
    query_groups,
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
        "dataset": {"train_path": str(TRAIN_DATASET)},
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
            "threshold": [0.5],
        },
    }


def _resolve_path(raw: str | Path) -> Path:
    path = Path(raw)
    if path.is_absolute() or path.exists():
        return path
    candidate = BASE_DIR / path
    return candidate if candidate.exists() else path


def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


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
            _check_unknown_keys(ev_user, {"metrics", "primary_metric", "threshold"}, "evaluation")
            for k, v in ev_user.items():
                if k == "threshold":
                    cfg["evaluation"]["threshold"] = _as_list(v)
                else:
                    cfg["evaluation"][k] = v

    # ---- Validate normalized config ----
    if not isinstance(cfg["dataset"]["train_path"], str) or not cfg["dataset"]["train_path"].strip():
        raise ValueError("dataset.train_path must be a non-empty string.")

    split = cfg["split"]
    if not _is_int(split["n_splits"]) or split["n_splits"] < 2:
        raise ValueError(f"split.n_splits must be an integer >= 2, got {split['n_splits']!r}.")
    if split["fold"] != "all" and (
        not _is_int(split["fold"]) or not (0 <= split["fold"] < split["n_splits"])
    ):
        raise ValueError(
            f"split.fold must be 'all' or an integer in [0, {split['n_splits'] - 1}], got {split['fold']!r}."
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
        raise ValueError(f"Unsupported classifier.algorithm: {algo!r}. Supported: {supported}")
    for k, vals in cfg["classifier"]["params"].items():
        if not vals:
            raise ValueError(f"classifier.params.{k} must not be an empty list.")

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
    word["ngram_range"] = [
        _validate_ngram_range(v, "features.word.ngram_range") for v in word["ngram_range"]
    ]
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
    char["ngram_range"] = [
        _validate_ngram_range(v, "features.char.ngram_range") for v in char["ngram_range"]
    ]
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
    thresholds = ev["threshold"]
    if not thresholds:
        raise ValueError("evaluation.threshold must not be an empty list.")
    for t in thresholds:
        if not _is_number(t) or not (0.0 < float(t) < 1.0):
            raise ValueError(
                f"evaluation.threshold values must be numbers strictly between 0 and 1, got {t!r}."
            )
    ev["threshold"] = [float(t) for t in thresholds]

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
    thresholds = list(cfg["evaluation"]["threshold"])

    trials: list[dict[str, Any]] = []
    for idx, (clf_p, word_p, char_p, comb_p, fs_p, thr) in enumerate(
        itertools.product(clf_combos, word_combos, char_combos, combo_combos, fs_combos, thresholds),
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
                "threshold": float(thr),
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


def load_single_training_config(config_path: Path) -> dict[str, Any]:
    """Load a config.json requiring exactly one value per parameter for train_model.py."""
    cfg = load_and_validate_quick_test_config(config_path)
    trials = expand_quick_test_trials(cfg)
    if len(trials) != 1:
        raise ValueError(
            f"Normal training mode requires a single value per parameter "
            f"(config expands to {len(trials)} combinations). Use ml/quick_test.py for grid search."
        )
    single = trials[0]
    err = validate_trial(single)
    if err is not None:
        raise ValueError(f"Invalid training config: {err}")
    single["split"] = cfg["split"]
    single["train_path"] = _resolve_path(cfg["dataset"]["train_path"])
    return single


def _selected_folds(
    queries,
    labels,
    n_splits: int = 5,
    fold: int | str = 0,
    shuffle: bool = True,
    random_state: int | None = RANDOM_STATE,
) -> list[tuple[int, Any, Any]]:
    groups = query_groups(queries)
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
    metrics_list: list[str],
    include_std: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "trial_id": trial["trial_id"],
        "status": status,
        "error": error,
        "duration_sec": round(duration_sec, 3),
        "n_features": n_features if n_features is not None else "",
        "eval_threshold": trial["threshold"],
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
        if include_std:
            sval = metrics_std.get(metric) if metrics_std else None
            row[f"{metric}_std"] = "" if sval is None else sval

    cm = scores.get("confusion_matrix") if scores else None
    for cm_key in ("tn", "fp", "fn", "tp"):
        row[cm_key] = "" if not cm else cm[cm_key]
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
            aggregated[metric] = round(statistics.mean(vals), 2)
            stds[metric] = round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0
        else:
            aggregated[metric] = None

    cm_total = {
        key: sum(int(s["confusion_matrix"][key]) for s in fold_scores)
        for key in ("tn", "fp", "fn", "tp")
    }
    aggregated["confusion_matrix"] = cm_total
    aggregated["samples"] = sum(int(s["samples"]) for s in fold_scores)
    return aggregated, stds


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
    is_full_cv = split_cfg["fold"] == "all"
    mode_label = (
        f"full {split_cfg['n_splits']}-fold CV"
        if is_full_cv
        else f"single grouped fold {split_cfg['fold']}/{split_cfg['n_splits']}"
    )
    print(f"Quick Test starting: {total} trial(s) on {mode_label}")
    print(f"  dataset: {train_path}")
    print(f"  output : {out_dir}")

    train_df = load_dataset(train_path)
    queries, labels = train_df["Query"], train_df["Label"]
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
        print(f"  fold split: train={len(tr0):,}, test={len(te0):,}")
    else:
        print(f"  folds prepared: {len(folds)} grouped folds")

    rows: list[dict[str, Any]] = []
    succeeded = 0
    failed = 0
    best_record: dict[str, Any] | None = None
    best_score = float("-inf")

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
                    metrics_std=None,
                    metrics_list=metrics_list,
                    include_std=is_full_cv,
                )
            )
            continue

        try:
            fold_scores: list[dict[str, Any]] = []
            fold_features: list[int] = []
            for _, train_idx, test_idx in folds:
                q_train, y_train = queries.iloc[train_idx], labels.iloc[train_idx]
                q_test, y_test = queries.iloc[test_idx], labels.iloc[test_idx]
                vectorizer = build_vectorizer(
                    word_config=trial["word"],
                    char_config=trial["char"],
                    combination_config=trial["combination"],
                    feature_selection_config=trial["feature_selection"],
                )
                X_train = vectorizer.fit_transform(q_train)
                X_test = vectorizer.transform(q_test)
                fold_features.append(int(X_train.shape[1]))

                classifier = clf_cls(**trial["classifier_params"])
                classifier.fit(X_train, y_train)
                y_pred, y_score = _predict_with_threshold(classifier, X_test, trial["threshold"])
                fold_scores.append(
                    _scores(y_test, y_pred, y_score=y_score, metrics_list=metrics_list)
                )

            scores, metrics_std = _aggregate_fold_scores(fold_scores, metrics_list)
            avg_features = round(statistics.mean(fold_features))
            duration = time.time() - t0
            succeeded += 1

            primary_val = scores.get(primary_metric)
            std_val = metrics_std.get(primary_metric)
            p_str = f"{primary_val:.2f}%" if isinstance(primary_val, (int, float)) else "n/a"
            if is_full_cv and isinstance(std_val, (int, float)):
                p_str += f" ± {std_val:.2f}"
            print(
                f"  [{tid}/{total}] OK      | {primary_metric}={p_str} | "
                f"thr={trial['threshold']} | features={avg_features:,} | {duration:.2f}s"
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
                    metrics_list=metrics_list,
                    include_std=is_full_cv,
                )
            )

            if isinstance(primary_val, (int, float)) and primary_val > best_score:
                best_score = float(primary_val)
                best_record = {
                    "trial_id": tid,
                    "primary_metric": primary_metric,
                    "primary_score": primary_val,
                    "n_features": avg_features,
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
                        "evaluation": {"threshold": trial["threshold"]},
                    },
                    "metrics": scores,
                }
                if is_full_cv:
                    best_record["metrics_std"] = metrics_std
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
                    metrics_std=None,
                    metrics_list=metrics_list,
                    include_std=is_full_cv,
                )
            )

    config_out.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    if rows:
        with results_out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    total_duration = round(time.time() - t_start, 3)
    split_summary: dict[str, Any] = {
        "method": "StratifiedGroupKFold",
        "grouping": "lowercase + strip + collapsed whitespace query",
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
        "split": split_summary,
        "evaluation": {
            "metrics": metrics_list,
            "primary_metric": primary_metric,
            "thresholds": cfg["evaluation"]["threshold"],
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

    print(f"\nQuick Test done in {total_duration:.2f}s ({succeeded} succeeded, {failed} failed)")
    if best_record is not None:
        print(f"Best trial: #{best_record['trial_id']} ({primary_metric}={best_record['primary_score']:.2f}%)")
    print(f"Saved config  -> {config_out}")
    print(f"Saved results -> {results_out}")
    print(f"Saved metrics -> {metrics_out}")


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
