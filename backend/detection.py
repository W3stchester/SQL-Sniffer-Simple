from __future__ import annotations

import re
from collections.abc import Iterable

from ml.runtime.bundle import ModelUnavailable as ModelUnavailable, load_bundle
from ml.runtime.inference import inference_config, preprocessing_config, read_threshold, score_queries
from ml.runtime.text import normalize_sql_query

_ATTACK_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("Tautology / Auth Bypass", re.compile(r"(\bor\b|\band\b)\s+['\"]?\d+['\"]?\s*=\s*['\"]?\d+", re.I)),
    ("Tautology / Auth Bypass", re.compile(r"['\"]\s*(or|and)\s*['\"]?\w+['\"]?\s*=\s*['\"]?\w+", re.I)),
    ("Union-based", re.compile(r"\bunion\b(\s+all)?\s+select\b", re.I)),
    ("Stacked Queries", re.compile(r";\s*(drop|insert|update|delete|create|alter|exec)\b", re.I)),
    ("Time-based Blind", re.compile(r"\b(sleep|pg_sleep|waitfor\s+delay|benchmark)\b", re.I)),
    ("Error-based", re.compile(r"\b(extractvalue|updatexml|utl_inaddr|convert\s*\(|cast\s*\()", re.I)),
    ("Command Execution", re.compile(r"\b(xp_cmdshell|exec\s*\(|sp_executesql)\b", re.I)),
    ("Comment Injection", re.compile(r"(--|#|/\*)", re.I)),
    ("Schema Enumeration", re.compile(r"\b(information_schema|sys\.|all_tables|table_name|version\s*\()", re.I)),
]


def load_active():
    return load_bundle()


def classify_attack_type(query: str, *, version: int = 2) -> str:
    normalized = normalize_sql_query(query, version=version)
    for value in dict.fromkeys((normalized, query)):
        for label, pattern in _ATTACK_PATTERNS:
            if pattern.search(value):
                return label
    return "Generic / Obfuscated"


def detect_most_suspicious(queries: Iterable[str]) -> dict:
    bundle = load_active()
    queries = list(queries)
    settings = bundle.metrics
    threshold = read_threshold(settings)
    version = settings.get("normalization_version", 1)
    scores, _, _ = score_queries(
        bundle.model, bundle.vectorizer, queries,
        normalize_sql=preprocessing_config(settings.get("preprocessing"))["normalize_sql"],
        sliding_window=inference_config(settings.get("inference"))["sliding_window"],
        normalization_version=version,
    )
    if scores is None:
        raise ModelUnavailable("model did not produce attack scores")
    query, score = max(zip(queries, scores), key=lambda pair: pair[1])
    prediction = int(score >= threshold)
    return {
        "query": query,
        "prediction": prediction,
        "confidence": score,
        "verdict": "Suspicious" if prediction else "Normal",
        "attack_type": classify_attack_type(query, version=version) if prediction else None,
    }


def detect(query: str) -> dict:
    return detect_most_suspicious([query])
