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
import re
import shutil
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
    DEFAULT_INFERENCE_CONFIG,
    DEFAULT_PREPROCESSING_CONFIG,
    DEFAULT_WORD_CONFIG,
    build_vectorizer,
    describe_vectorizer,
    load_dataset,
    normalize_queries,
)
from ml.train_model import (  # noqa: E402
    CLASSIFIER_PARAMS,
    RANDOM_STATE,
    _positive_scores,
    _scores,
    _timestamp_tag,
    _utc_now_iso,
    query_groups,
    score_queries,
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
                "sublinear_tf": [DEFAULT_CHAR_CONFIG["sublinear_tf"]],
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
        "preprocessing": {
            "normalize_sql": [DEFAULT_PREPROCESSING_CONFIG["normalize_sql"]],
        },
        "inference": {
            "sliding_window": {
                "enabled": [DEFAULT_INFERENCE_CONFIG["sliding_window"]["enabled"]],
                "window_size": [DEFAULT_INFERENCE_CONFIG["sliding_window"]["window_size"]],
                "stride": [DEFAULT_INFERENCE_CONFIG["sliding_window"]["stride"]],
            },
        },
        "evaluation": {
            "metrics": list(SUPPORTED_METRICS),
            "primary_metric": "f1",
            "threshold": [0.5],
        },
        "validation": {
            "enabled": False,
            "path": None,
            "unseen_only": True,
            "primary_metric": None,
            "threshold": None,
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


_JSON_COMMENT_RE = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*')


def _strip_json_comments(text: str) -> str:
    return _JSON_COMMENT_RE.sub(
        lambda m: m.group(0) if m.group(0).startswith('"') else "", text
    )


def load_and_validate_quick_test_config(config_path: Path | None) -> dict[str, Any]:
    """Merge user JSON config (if any) over defaults and validate schema & types."""
    cfg = build_default_quick_test_config()
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        try:
            raw_text = config_path.read_text(encoding="utf-8")
            user_cfg = json.loads(_strip_json_comments(raw_text))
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

        if "preprocessing" in user_cfg:
            prep_user = user_cfg["preprocessing"]
            if not isinstance(prep_user, dict):
                raise ValueError("config.preprocessing must be an object.")
            _check_unknown_keys(prep_user, {"normalize_sql"}, "preprocessing")
            for k, v in prep_user.items():
                cfg["preprocessing"][k] = _as_list(v)

        if "inference" in user_cfg:
            inf_user = user_cfg["inference"]
            if not isinstance(inf_user, dict):
                raise ValueError("config.inference must be an object.")
            _check_unknown_keys(inf_user, {"sliding_window"}, "inference")
            if "sliding_window" in inf_user:
                sw_user = inf_user["sliding_window"]
                if not isinstance(sw_user, dict):
                    raise ValueError("config.inference.sliding_window must be an object.")
                _check_unknown_keys(
                    sw_user,
                    {"enabled", "window_size", "stride"},
                    "inference.sliding_window",
                )
                for k, v in sw_user.items():
                    cfg["inference"]["sliding_window"][k] = _as_list(v)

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

        if "validation" in user_cfg:
            val_user = user_cfg["validation"]
            if not isinstance(val_user, dict):
                raise ValueError("config.validation must be an object.")
            _check_unknown_keys(
                val_user,
                {"enabled", "path", "unseen_only", "primary_metric", "threshold"},
                "validation",
            )
            for k, v in val_user.items():
                if k == "threshold" and v is not None:
                    cfg["validation"]["threshold"] = _as_list(v)
                else:
                    cfg["validation"][k] = v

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
    for k in ("binary", "sublinear_tf"):
        for v in char[k]:
            if not _is_bool(v):
                raise ValueError(f"features.char.{k} values must be booleans, got {v!r}.")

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

    prep_cfg = cfg["preprocessing"]
    for k, vals in prep_cfg.items():
        if not vals:
            raise ValueError(f"preprocessing.{k} must not be an empty list.")
    for v in prep_cfg["normalize_sql"]:
        if not _is_bool(v):
            raise ValueError(f"preprocessing.normalize_sql values must be booleans, got {v!r}.")

    sw_cfg = cfg["inference"]["sliding_window"]
    for k, vals in sw_cfg.items():
        if not vals:
            raise ValueError(f"inference.sliding_window.{k} must not be an empty list.")
    for v in sw_cfg["enabled"]:
        if not _is_bool(v):
            raise ValueError(
                f"inference.sliding_window.enabled values must be booleans, got {v!r}."
            )
    for v in sw_cfg["window_size"]:
        if not _is_int(v) or v < 20:
            raise ValueError(
                f"inference.sliding_window.window_size values must be ints >= 20, got {v!r}."
            )
    for v in sw_cfg["stride"]:
        if not _is_int(v) or v < 1:
            raise ValueError(
                f"inference.sliding_window.stride values must be ints >= 1, got {v!r}."
            )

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

    val_cfg = cfg["validation"]
    if not _is_bool(val_cfg["enabled"]):
        raise ValueError(f"validation.enabled must be a boolean, got {val_cfg['enabled']!r}.")
    if not _is_bool(val_cfg["unseen_only"]):
        raise ValueError(
            f"validation.unseen_only must be a boolean, got {val_cfg['unseen_only']!r}."
        )
    if val_cfg["enabled"]:
        if not isinstance(val_cfg["path"], str) or not val_cfg["path"].strip():
            raise ValueError("validation.path must be a non-empty string when validation.enabled is true.")
    elif val_cfg["path"] is not None and (
        not isinstance(val_cfg["path"], str) or not val_cfg["path"].strip()
    ):
        raise ValueError("validation.path must be a non-empty string or null.")
    if val_cfg["primary_metric"] is not None and val_cfg["primary_metric"] not in metrics_list:
        raise ValueError(
            f"validation.primary_metric {val_cfg['primary_metric']!r} must be included in evaluation.metrics {metrics_list}."
        )
    if val_cfg["threshold"] is not None:
        v_thresholds = val_cfg["threshold"]
        if not v_thresholds:
            raise ValueError("validation.threshold must not be an empty list.")
        for t in v_thresholds:
            if not _is_number(t) or not (0.0 < float(t) < 1.0):
                raise ValueError(
                    f"validation.threshold values must be numbers strictly between 0 and 1, got {t!r}."
                )
        val_cfg["threshold"] = [float(t) for t in v_thresholds]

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
    prep_combos = _expand_section(cfg["preprocessing"])
    sw_combos = _expand_section(cfg["inference"]["sliding_window"])
    thresholds = list(cfg["evaluation"]["threshold"])

    val_cfg = cfg["validation"]
    use_separate_val_thr = val_cfg["enabled"] and val_cfg["threshold"] is not None
    val_thresholds: list[float | None] = (
        list(val_cfg["threshold"]) if use_separate_val_thr else [None]
    )

    trials: list[dict[str, Any]] = []
    for idx, (clf_p, word_p, char_p, comb_p, fs_p, prep_p, sw_p, thr, vthr) in enumerate(
        itertools.product(
            clf_combos,
            word_combos,
            char_combos,
            combo_combos,
            fs_combos,
            prep_combos,
            sw_combos,
            thresholds,
            val_thresholds,
        ),
        start=1,
    ):
        trial: dict[str, Any] = {
            "trial_id": idx,
            "classifier_params": dict(clf_p),
            "word": dict(word_p),
            "char": dict(char_p),
            "combination": dict(comb_p),
            "feature_selection": dict(fs_p),
            "preprocessing": dict(prep_p),
            "inference": {"sliding_window": dict(sw_p)},
            "threshold": float(thr),
        }
        if val_cfg["enabled"]:
            trial["val_threshold"] = float(thr if vthr is None else vthr)
        trials.append(trial)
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

    sw = (trial.get("inference") or {}).get("sliding_window") or {}
    if sw.get("enabled"):
        ws = sw.get("window_size", 200)
        st = sw.get("stride", 100)
        if not _is_int(ws) or ws < 20:
            return f"inference.sliding_window.window_size must be >= 20, got {ws!r}."
        if not _is_int(st) or not (1 <= st <= ws):
            return (
                f"inference.sliding_window.stride ({st}) must satisfy "
                f"1 <= stride <= window_size ({ws})."
            )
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
        return "[" + "█" * filled + "░" * (self.width - filled) + "]"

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

    def _apply_threshold(y_score, fallback_pred, thr: float):
        if y_score is None:
            return fallback_pred
        return [1 if float(s) >= thr else 0 for s in y_score]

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
    best_record: dict[str, Any] | None = None
    best_score = float("-inf")
    ranking_metric = val_primary if use_val else primary_metric

    try:
        progress.set_stage("loading train dataset", announce=True)
        train_df = load_dataset(train_path)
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
                train_groups = set(query_groups(queries))
                mask = (~query_groups(val_df["Query"]).isin(train_groups)).to_numpy()
                mask_vals = list(getattr(mask, "_data", mask))
                keep_indices = [i for i, keep in enumerate(mask_vals) if keep]
                if not keep_indices:
                    raise ValueError(
                        "No unseen queries found in validation dataset relative to train dataset."
                    )
                val_eval_queries = val_df["Query"].iloc[keep_indices]
                val_eval_labels = val_df["Label"].iloc[keep_indices]
            else:
                val_eval_queries = val_df["Query"]
                val_eval_labels = val_df["Label"]
            val_eval_rows = int(len(val_eval_labels))
            progress.log(f"  val rows  : {val_eval_rows:,} evaluated (of {val_total_rows:,} total)")

        # Group trials by feature config so each unique vectorizer is fitted only once
        # and only one vectorized matrix set is kept in memory at a time.
        feature_groups: dict[str, list[dict[str, Any]]] = {}
        for trial in trials:
            feature_groups.setdefault(_feature_cache_key(trial), []).append(trial)
        ordered_trials = [t for group in feature_groups.values() for t in group]

        # Single-entry vectorizer cache (O(1) RAM) + model probability cache for thresholds.
        active_feature_key: str | None = None
        active_fold_matrices: list[tuple[Any, Any, Any, Any, int, Any, Any]] = []
        active_val_matrices: tuple[Any, Any, Any] | None = None
        fit_cache: dict[str, tuple[list[tuple[Any, Any, Any]], int, tuple[Any, Any] | None]] = {}
        progress.start_trials()

        for trial in ordered_trials:
            tid = trial["trial_id"]
            t0 = time.time()
            progress.set_stage(f"trial {tid}/{total}: validating parameters")
            validation_error = validate_trial(trial)
            if validation_error is not None:
                failed += 1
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
                used_cache = cache_key in fit_cache
                if not used_cache:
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
                        if sw_trial.get("enabled"):
                            y_score, fallback, _ = score_queries(
                                classifier,
                                fold_vec,
                                q_test_raw,
                                normalize_sql=norm_sql,
                                sliding_window=sw_trial,
                            )
                        else:
                            y_score = _positive_scores(classifier, X_test)
                            fallback = None if y_score is not None else classifier.predict(X_test)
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
                        if sw_trial.get("enabled") and val_eval_queries is not None:
                            vy_score, vfallback, _ = score_queries(
                                full_clf,
                                full_vec,
                                val_eval_queries,
                                normalize_sql=norm_sql,
                                sliding_window=sw_trial,
                            )
                        else:
                            vy_score = _positive_scores(full_clf, X_val)
                            vfallback = None if vy_score is not None else full_clf.predict(X_val)
                        val_pred_cache = (vy_score, vfallback)

                    fit_cache[cache_key] = (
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

                cv_preds_cache, avg_features, val_pred_cache = fit_cache[cache_key]
                fold_scores = [
                    _scores(
                        y_test,
                        _apply_threshold(y_score, fallback, trial["threshold"]),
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
                        _apply_threshold(vy_score, vfallback, vthr),
                        y_score=vy_score,
                        metrics_list=metrics_list,
                    )

                duration = time.time() - t0
                succeeded += 1

                primary_val = scores.get(primary_metric)
                std_val = metrics_std.get(primary_metric)
                p_str = f"{primary_val:.2f}%" if isinstance(primary_val, (int, float)) else "n/a"
                if is_full_cv and isinstance(std_val, (int, float)):
                    p_str += f" ± {std_val:.2f}"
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
                if isinstance(rank_value, (int, float)) and rank_value > best_score:
                    best_score = float(rank_value)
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
                            "evaluation": {"threshold": trial["threshold"]},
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
        "grouping": "lowercase + strip + collapsed whitespace + operator spacing",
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
                "unseen_only": bool(val_cfg["unseen_only"]),
                "primary_metric": val_primary,
                "thresholds": val_cfg["threshold"] or cfg["evaluation"]["threshold"],
            }
        )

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
        "validation": validation_summary,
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
        print(
            f"Best trial: #{best_record['trial_id']} "
            f"({best_record['ranked_on']} {ranking_metric}={best_record['primary_score']:.2f}%)"
        )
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