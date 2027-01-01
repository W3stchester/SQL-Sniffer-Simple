"""Normalize query text and produce overlapping inference windows."""
from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import unquote

DEFAULT_PREPROCESSING_CONFIG: dict[str, Any] = {
    "normalize_sql": False,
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
_QUOTED_OR_COMMENT_RE = re.compile(
    r"('(?:''|\\.|[^'\\])*'|\"(?:\"\"|\\.|[^\"\\])*\"|"
    r"\x60(?:\x60\x60|[^\x60])*\x60|\[[^\]\r\n]*\])|"
    r"(/\*.*?\*/)|(--[^\r\n]*)|(#[^\r\n]*)|(/\*.*)", re.DOTALL
)
_CTRL_WS_RE = re.compile(r"[\x00-\x1f\x7f\xa0]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_LEFT_ALPHA_RE = re.compile(r"([A-Za-z]+)$")
_RIGHT_ALPHA_RE = re.compile(r"([A-Za-z]+)")


def normalize_sql_query(text: str, *, version: int = 2) -> str:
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
        offset = int(version >= 2)
        if offset and match.group(1) is not None:
            return match.group(1)
        if match.group(1 + offset) is not None:
            left_slice = decoded[max(0, match.start() - 20) : match.start()]
            right_slice = decoded[match.end() : match.end() + 20]
            lm = _LEFT_ALPHA_RE.search(left_slice)
            rm = _RIGHT_ALPHA_RE.match(right_slice)
            if lm and rm and (lm.group(1) + rm.group(1)).lower() in _SQL_KEYWORDS:
                return ""
            return " "
        if match.group(2 + offset) is not None:
            return "--"
        if match.group(3 + offset) is not None:
            return "#"
        return "/*"

    lexer = _QUOTED_OR_COMMENT_RE if version >= 2 else _COMMENT_LEXER_RE
    cleaned = lexer.sub(_replace_comment, decoded)
    cleaned = _CTRL_WS_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    if not cleaned and raw.strip():
        return "/* */"
    return cleaned


def normalize_queries(queries: Iterable[str], *, version: int = 2) -> list[str]:
    """Normalize an iterable of query strings using normalize_sql_query."""
    return [normalize_sql_query(query, version=version) for query in queries]


def iter_sliding_windows(
    text: str, window_size: int = 200, stride: int = 100
):
    """Split a long query into overlapping windows covering the full string including tail."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size!r}.")
    if not 1 <= stride <= window_size:
        raise ValueError(f"stride must be between 1 and window_size, got {stride!r}.")
    s = "" if text is None else str(text)
    if len(s) <= window_size:
        yield s
        return

    max_start = len(s) - window_size
    for start in range(0, max_start, stride):
        yield s[start : start + window_size]
    yield s[max_start:]


def generate_sliding_windows(text: str, window_size: int = 200, stride: int = 100) -> list[str]:
    return list(iter_sliding_windows(text, window_size, stride))
