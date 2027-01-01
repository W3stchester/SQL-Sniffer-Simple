from __future__ import annotations

from itertools import islice
from typing import Any

from .text import DEFAULT_PREPROCESSING_CONFIG, iter_sliding_windows, normalize_queries

DEFAULT_INFERENCE_CONFIG = {
    "sliding_window": {"enabled": False, "window_size": 200, "stride": 100},
}


def preprocessing_config(config: Any) -> dict:
    default = DEFAULT_PREPROCESSING_CONFIG["normalize_sql"]
    value = config.get("normalize_sql") if isinstance(config, dict) else None
    return {"normalize_sql": value if isinstance(value, bool) else default}


def inference_config(config: Any) -> dict:
    default = DEFAULT_INFERENCE_CONFIG["sliding_window"]
    raw = config.get("sliding_window") if isinstance(config, dict) else None
    values = {**default, **raw} if isinstance(raw, dict) else dict(default)
    size, stride = values["window_size"], values["stride"]
    if (
        type(values["enabled"]) is not bool or type(size) is not int or size < 20
        or type(stride) is not int or not 1 <= stride <= size
    ):
        values = dict(default)
    return {"sliding_window": {key: values[key] for key in default}}


def read_threshold(metrics: Any) -> float:
    threshold = metrics.get("threshold") if isinstance(metrics, dict) else None
    return float(threshold) if type(threshold) in {int, float} and 0 < threshold < 1 else 0.5


def positive_scores(classifier, features):
    if not hasattr(classifier, "predict_proba"):
        return None
    classes = list(classifier.classes_)
    return classifier.predict_proba(features)[:, classes.index(1)] if 1 in classes else None


def predict_labels(scores, fallback, threshold: float):
    return fallback if scores is None else [int(score >= threshold) for score in scores]


def score_queries(
    classifier, vectorizer, queries, *, normalize_sql=False, sliding_window=None,
    window_batch_size=2048, features=None, already_processed=False, normalization_version=1,
):
    processed = (
        normalize_queries(queries, version=normalization_version)
        if normalize_sql and not already_processed else list(queries)
    )
    if features is None:
        features = vectorizer.transform(processed)
    full = positive_scores(classifier, features)
    if full is None:
        return None, classifier.predict(features), features
    scores = [float(score) for score in full]
    if sliding_window and sliding_window.get("enabled"):
        size = sliding_window["window_size"]
        stride = sliding_window["stride"]
        indexed = (
            (index, window)
            for index, query in enumerate(processed)
            if len(query) > size
            for window in iter_sliding_windows(query, size, stride)
        )
        while batch := list(islice(indexed, window_batch_size)):
            window_features = vectorizer.transform([window for _, window in batch])
            for (index, _), score in zip(batch, positive_scores(classifier, window_features)):
                scores[index] = max(scores[index], float(score))
    return scores, None, features
