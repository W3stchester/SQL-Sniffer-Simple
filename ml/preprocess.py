from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import unquote

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import FeatureUnion, Pipeline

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

DEFAULT_PREPROCESSING_CONFIG: dict[str, Any] = {
    "normalize_sql": False,
}

DEFAULT_INFERENCE_CONFIG: dict[str, Any] = {
    "sliding_window": {
        "enabled": False,
        "window_size": 200,
        "stride": 100,
    },
}

_SQL_KEYWORDS: frozenset[str] = frozenset({
    "select", "union", "from", "where", "and", "or", "order", "group",
    "having", "limit", "insert", "update", "delete", "drop", "create",
    "alter", "table", "into", "values", "set", "all", "like", "null",
    "sleep", "pg_sleep", "benchmark", "waitfor", "delay", "exec",
    "execute", "declare", "cast", "convert", "concat", "char", "ascii",
    "substring", "substr", "extractvalue", "updatexml",
    "information_schema", "version", "database", "user", "distinct",
    "between", "exists", "case", "when", "then", "else", "end", "dual",
    "top",
})

_COMMENT_LEXER_RE = re.compile(
    r"(/\*.*?\*/)|(--[^\r\n]*)|(#[^\r\n]*)|(/\*.*)", re.DOTALL
)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f\xa0]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LEFT_ALPHA_RE = re.compile(r"([A-Za-z]+)$")
_RIGHT_ALPHA_RE = re.compile(r"([A-Za-z]+)")

# Extensible registry so future feature selectors can be plugged in easily.
_FEATURE_SELECTORS = {
    "variance_threshold": lambda cfg: VarianceThreshold(
        threshold=float(cfg.get("threshold", 0.0))
    ),
}


def normalize_sql_query(text: str) -> str:
    """Apply serialization-safe SQL-aware normalization before vectorization.

    Steps:
    1. Single-pass URL percent-decoding when '%' is present (preserves '+').
    2. Single-pass SQL comment lexer:
       - closed /*...*/ rejoins split SQL keywords (e.g. UnI/*Fk**/ON -> UnION)
         and otherwise becomes a single space (e.g. AND/**/1=1 -> AND 1=1);
       - line/hash/unclosed comments keep their marker while stripping trailing text.
    3. Normalize control/non-breaking whitespace and collapse repeated spaces.
    4. Keep a non-empty placeholder ('/* */') when a non-empty input was purely comments.
    """
    raw = "" if text is None else str(text)
    if not raw:
        return ""

    decoded = unquote(raw) if "%" in raw else raw

    def _replace_comment(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            left_slice = decoded[max(0, match.start() - 20) : match.start()]
            right_slice = decoded[match.end() : match.end() + 20]
            lm = _LEFT_ALPHA_RE.search(left_slice)
            rm = _RIGHT_ALPHA_RE.match(right_slice)
            if lm and rm and (lm.group(1) + rm.group(1)).lower() in _SQL_KEYWORDS:
                return ""
            return " "
        if match.group(2) is not None:
            return "--"
        if match.group(3) is not None:
            return "#"
        return "/*"

    cleaned = _COMMENT_LEXER_RE.sub(_replace_comment, decoded)
    cleaned = _CTRL_WS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned and raw.strip():
        return "/* */"
    return cleaned


def normalize_queries(queries: Iterable[str]) -> list[str]:
    """Normalize an iterable of query strings using normalize_sql_query."""
    return [normalize_sql_query(q) for q in queries]


def generate_sliding_windows(
    text: str, window_size: int = 200, stride: int = 100
) -> list[str]:
    """Split a long query into overlapping windows covering the full string including tail."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size!r}.")
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride!r}.")
    s = "" if text is None else str(text)
    if len(s) <= window_size:
        return [s]

    windows: list[str] = []
    max_start = len(s) - window_size
    pos = 0
    while pos < max_start:
        windows.append(s[pos : pos + window_size])
        pos += stride
    windows.append(s[max_start:])
    return windows


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a {Query,Label} CSV robustly (datasets contain non-UTF-8 bytes)."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    # Normalise column names (datasets use 'Query','Label').
    cols = {c.lower().strip(): c for c in df.columns}
    qcol = cols.get("query", df.columns[0])
    lcol = cols.get("label", df.columns[-1])
    df = df[[qcol, lcol]].rename(columns={qcol: "Query", lcol: "Label"})
    df["Query"] = df["Query"].astype(str)
    df = df.dropna(subset=["Query", "Label"])
    df = df[df["Query"].str.strip() != ""]
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(int)
    return df.reset_index(drop=True)


def _build_word_vectorizer(cfg: dict[str, Any]):
    params = {
        "lowercase": True,
        "token_pattern": SQL_TOKEN_PATTERN,
        "ngram_range": tuple(cfg["ngram_range"]),
        "min_df": cfg["min_df"],
        "max_df": cfg["max_df"],
        "max_features": cfg["max_features"],
        "binary": bool(cfg["binary"]),
    }
    # CountVectorizer does not support sublinear_tf; switch to TfidfVectorizer only when enabled
    # so the default pipeline remains byte-for-byte faithful to CountVectorizer.
    if cfg.get("sublinear_tf"):
        return TfidfVectorizer(**params, sublinear_tf=True)
    return CountVectorizer(**params)


def _build_char_vectorizer(cfg: dict[str, Any]):
    params = {
        "lowercase": True,
        "analyzer": cfg["analyzer"],
        "ngram_range": tuple(cfg["ngram_range"]),
        "min_df": cfg["min_df"],
        "max_df": cfg["max_df"],
        "max_features": cfg["max_features"],
        "binary": bool(cfg["binary"]),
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
        transformers.append(("word", _build_word_vectorizer(word_cfg)))
        weights["word"] = float(combo_cfg.get("word_weight", 1.0))
    if char_cfg.get("enabled", True):
        transformers.append(("char", _build_char_vectorizer(char_cfg)))
        weights["char"] = float(combo_cfg.get("char_weight", 1.0))

    if not transformers:
        raise ValueError(
            "At least one of features.word.enabled or features.char.enabled must be True."
        )

    transformer_weights = weights if len(transformers) > 1 else None
    features = FeatureUnion(transformers, transformer_weights=transformer_weights)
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
