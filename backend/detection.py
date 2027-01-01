from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import METRICS_PATH, MODEL_PATH, VECTORIZER_PATH  # noqa: E402
from ml.preprocess import (  # noqa: E402
    DEFAULT_INFERENCE_CONFIG,
    DEFAULT_PREPROCESSING_CONFIG,
    generate_sliding_windows,
    normalize_sql_query,
)

# Fallback verdict threshold on P(malicious) when metrics.json does not specify one.
DEFAULT_THRESHOLD = 0.5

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


@lru_cache(maxsize=1)
def _load():
    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Model artifacts not found. Run `python ml/train_model.py` first.\n"
            f"  expected: {MODEL_PATH}\n            {VECTORIZER_PATH}"
        )
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


@lru_cache(maxsize=1)
def _load_inference_settings() -> dict:
    default_sw = DEFAULT_INFERENCE_CONFIG["sliding_window"]
    settings: dict = {
        "threshold": DEFAULT_THRESHOLD,
        "normalize_sql": bool(DEFAULT_PREPROCESSING_CONFIG["normalize_sql"]),
        "sliding_window": dict(default_sw),
    }
    if not METRICS_PATH.exists():
        return settings
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return settings
        raw_thr = data.get("threshold")
        if isinstance(raw_thr, (int, float)) and not isinstance(raw_thr, bool) and 0.0 < float(raw_thr) < 1.0:
            settings["threshold"] = float(raw_thr)
        raw_prep = data.get("preprocessing")
        if isinstance(raw_prep, dict) and isinstance(raw_prep.get("normalize_sql"), bool):
            settings["normalize_sql"] = raw_prep["normalize_sql"]
        raw_inf = data.get("inference")
        raw_sw = raw_inf.get("sliding_window") if isinstance(raw_inf, dict) else None
        if isinstance(raw_sw, dict):
            enabled = raw_sw.get("enabled", default_sw["enabled"])
            ws = raw_sw.get("window_size", default_sw["window_size"])
            st = raw_sw.get("stride", default_sw["stride"])
            if (
                isinstance(enabled, bool)
                and isinstance(ws, int) and not isinstance(ws, bool) and ws >= 20
                and isinstance(st, int) and not isinstance(st, bool) and 1 <= st <= ws
            ):
                settings["sliding_window"] = {
                    "enabled": enabled,
                    "window_size": ws,
                    "stride": st,
                }
    except (OSError, ValueError):
        pass
    return settings


def _load_threshold() -> float:
    return _load_inference_settings()["threshold"]


def get_threshold() -> float:
    return _load_inference_settings()["threshold"]


def reload_threshold() -> float:
    _load_inference_settings.cache_clear()
    return _load_inference_settings()["threshold"]


def model_loaded() -> bool:
    try:
        _load()
        return True
    except Exception:
        return False


def classify_attack_type(query: str) -> str:
    raw = "" if query is None else str(query)
    normalized = normalize_sql_query(raw)
    for label, pattern in _ATTACK_PATTERNS:
        if pattern.search(normalized):
            return label
    if normalized != raw:
        for label, pattern in _ATTACK_PATTERNS:
            if pattern.search(raw):
                return label
    return "Generic / Obfuscated"


def _attack_scores(queries: list[str]) -> list[float]:
    settings = _load_inference_settings()
    model, vectorizer = _load()
    positive_column = list(model.classes_).index(1)
    proc = [normalize_sql_query(q) for q in queries] if settings["normalize_sql"] else list(queries)
    scores = [
        float(s)
        for s in model.predict_proba(vectorizer.transform(proc))[:, positive_column]
    ]
    sw = settings["sliding_window"]
    if sw["enabled"]:
        ws = int(sw["window_size"])
        st = int(sw["stride"])
        win_pairs: list[tuple[int, str]] = []
        for idx, text in enumerate(proc):
            if len(text) > ws:
                for win in generate_sliding_windows(text, window_size=ws, stride=st):
                    win_pairs.append((idx, win))
        if win_pairs:
            win_scores = model.predict_proba(
                vectorizer.transform([w for _, w in win_pairs])
            )[:, positive_column]
            for (parent_idx, _), ws_score in zip(win_pairs, win_scores):
                val = float(ws_score)
                if val > scores[parent_idx]:
                    scores[parent_idx] = val
    return scores


def detect(query: str) -> dict:
    """Classify a single query/payload.

    Returns: {query, prediction(0|1), confidence(float), verdict, attack_type}
    """
    query = "" if query is None else str(query)
    proba = float(_attack_scores([query])[0])
    prediction = int(proba >= get_threshold())
    return {
        "query": query,
        "prediction": prediction,
        "confidence": round(proba, 4),
        "verdict": "Suspicious" if prediction == 1 else "Normal",
        "attack_type": classify_attack_type(query) if prediction == 1 else None,
    }
