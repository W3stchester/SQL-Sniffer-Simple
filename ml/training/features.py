"""Build and describe the feature pipelines used in training."""
from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import FeatureUnion, Pipeline

from ml.runtime.text import DEFAULT_PREPROCESSING_CONFIG

# Words/identifiers OR any single non-word, non-space character (', ", -, =, ;, (, )...).
SQL_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"

DEFAULT_WORD_CONFIG: dict[str, Any] = {
    "enabled": True,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 1.0,
    "max_features": 50_000,
    "binary": False,
    "sublinear_tf": False,
}

DEFAULT_CHAR_CONFIG: dict[str, Any] = {
    "enabled": True,
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 3,
    "max_df": 1.0,
    "max_features": 60_000,
    "binary": False,
    "sublinear_tf": False,
}

DEFAULT_COMBINATION_CONFIG: dict[str, Any] = {
    "word_weight": 1.0,
    "char_weight": 1.0,
}

DEFAULT_FEATURE_SELECTION_CONFIG: dict[str, Any] = {
    "enabled": True,
    "method": "variance_threshold",
    "threshold": 0.0,
}

# Extensible registry so future feature selectors can be plugged in easily.
_FEATURE_SELECTORS = {
    "variance_threshold": lambda cfg: VarianceThreshold(
        threshold=float(cfg.get("threshold", 0.0))
    ),
}


def _build_text_vectorizer(cfg: dict[str, Any], **specific):
    params = {
        "lowercase": True,
        "ngram_range": tuple(cfg["ngram_range"]),
        "min_df": cfg["min_df"],
        "max_df": cfg["max_df"],
        "max_features": cfg["max_features"],
        "binary": bool(cfg["binary"]),
        **specific,
    }
    # CountVectorizer does not support sublinear_tf; switch to TfidfVectorizer only when enabled
    # so the default pipeline remains byte-for-byte faithful to CountVectorizer.
    if cfg.get("sublinear_tf"):
        return TfidfVectorizer(**params, sublinear_tf=True)
    return CountVectorizer(**params)


def _build_feature_selector(cfg: dict[str, Any]):
    method = cfg.get("method", "variance_threshold")
    builder = _FEATURE_SELECTORS.get(method)
    if builder is None:
        supported = ", ".join(sorted(_FEATURE_SELECTORS))
        raise ValueError(
            f"Unsupported feature_selection.method: {method!r}. Supported: {supported}"
        )
    return builder(cfg)


def build_vectorizer(
    word_config: dict[str, Any] | None = None,
    char_config: dict[str, Any] | None = None,
    combination_config: dict[str, Any] | None = None,
    feature_selection_config: dict[str, Any] | None = None,
) -> Pipeline:
    """Construct the (unfitted) feature pipeline.

    With no arguments, produces the exact default SQL-Sniffer pipeline:
    FeatureUnion(word 1-2 gram + char_wb 3-5 gram) -> VarianceThreshold(0.0).
    """
    word_cfg = {**DEFAULT_WORD_CONFIG, **(word_config or {})}
    char_cfg = {**DEFAULT_CHAR_CONFIG, **(char_config or {})}
    combo_cfg = {**DEFAULT_COMBINATION_CONFIG, **(combination_config or {})}
    fs_cfg = {**DEFAULT_FEATURE_SELECTION_CONFIG, **(feature_selection_config or {})}

    transformers: list[tuple[str, Any]] = []
    weights: dict[str, float] = {}

    if word_cfg.get("enabled", True):
        transformers.append(("word", _build_text_vectorizer(word_cfg, token_pattern=SQL_TOKEN_PATTERN)))
        weights["word"] = float(combo_cfg.get("word_weight", 1.0))
    if char_cfg.get("enabled", True):
        transformers.append(("char", _build_text_vectorizer(char_cfg, analyzer=char_cfg["analyzer"])))
        weights["char"] = float(combo_cfg.get("char_weight", 1.0))

    if not transformers:
        raise ValueError(
            "At least one of features.word.enabled or features.char.enabled must be True."
        )

    features = FeatureUnion(transformers, transformer_weights=weights)
    steps: list[tuple[str, Any]] = [("features", features)]

    if fs_cfg.get("enabled", True):
        steps.append(("variance", _build_feature_selector(fs_cfg)))

    return Pipeline(steps)


def describe_vectorizer(
    word_config: dict[str, Any] | None = None,
    char_config: dict[str, Any] | None = None,
    feature_selection_config: dict[str, Any] | None = None,
    preprocessing_config: dict[str, Any] | None = None,
) -> str:
    """Return a concise human-readable description of the configured feature pipeline."""
    word_cfg = {**DEFAULT_WORD_CONFIG, **(word_config or {})}
    char_cfg = {**DEFAULT_CHAR_CONFIG, **(char_config or {})}
    fs_cfg = {**DEFAULT_FEATURE_SELECTION_CONFIG, **(feature_selection_config or {})}
    prep_cfg = {**DEFAULT_PREPROCESSING_CONFIG, **(preprocessing_config or {})}

    parts: list[str] = []
    if word_cfg.get("enabled", True):
        lo, hi = word_cfg["ngram_range"]
        kind = "word-tfidf" if word_cfg.get("sublinear_tf") else "word"
        parts.append(f"{kind} {lo}-{hi} gram")
    if char_cfg.get("enabled", True):
        lo, hi = char_cfg["ngram_range"]
        kind = f"{char_cfg['analyzer']}-tfidf" if char_cfg.get("sublinear_tf") else char_cfg["analyzer"]
        parts.append(f"{kind} {lo}-{hi} gram")

    desc = f"FeatureUnion({' + '.join(parts)})"
    if fs_cfg.get("enabled", True):
        method = fs_cfg.get("method", "variance_threshold")
        label = "VarianceThreshold" if method == "variance_threshold" else method
        desc += f" -> {label}"
    if prep_cfg.get("normalize_sql"):
        desc = f"sql_norm -> {desc}"
    return desc
