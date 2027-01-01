"""Validation and expansion for training and experiment configurations."""
from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path
from typing import Any

from sklearn.linear_model import LogisticRegression

from config import BASE_DIR, TRAIN_DATASET
from ml.runtime.inference import DEFAULT_INFERENCE_CONFIG
from ml.runtime.text import DEFAULT_PREPROCESSING_CONFIG

from .evaluation import CLASSIFIER_PARAMS, RANDOM_STATE
from .features import (
    DEFAULT_CHAR_CONFIG, DEFAULT_COMBINATION_CONFIG, DEFAULT_FEATURE_SELECTION_CONFIG,
    DEFAULT_WORD_CONFIG,
)


SUPPORTED_METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "pr_auc")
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
    return type(v) in {int, float} and math.isfinite(v)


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
            f"(config expands to {len(trials)} combinations). Use python -m ml.training.search for grid search."
        )
    single = trials[0]
    err = validate_trial(single)
    if err is not None:
        raise ValueError(f"Invalid training config: {err}")
    single["split"] = cfg["split"]
    single["train_path"] = _resolve_path(cfg["dataset"]["train_path"])
    single["metrics"] = cfg["evaluation"]["metrics"]
    single["selection_path"] = _resolve_path(cfg["validation"]["path"]) if cfg["validation"]["enabled"] else None
    return single
