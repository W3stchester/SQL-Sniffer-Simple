from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import sklearn

from config import ACTIVE_BUNDLE, LEGACY_ACTIVE_BUNDLE, METRICS_PATH, MODEL_PATH, VECTORIZER_PATH


class ModelUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Bundle:
    model: object
    vectorizer: object
    metrics: dict


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(path: Path) -> tuple:
    stamp = path.stat()
    return path, stamp.st_mtime_ns, stamp.st_size, stamp.st_ino


def _check(bundle: Bundle) -> Bundle:
    metadata = bundle.metrics
    if not isinstance(metadata, dict) or metadata.get("sklearn_version") != sklearn.__version__:
        raise ValueError(f"bundle requires its training version of scikit-learn; running {sklearn.__version__}")
    if list(bundle.model.classes_) != [0, 1]:
        raise ValueError("bundle must have classes 0 and 1")
    features = bundle.vectorizer.transform(["health check"])
    if bundle.model.n_features_in_ != features.shape[1]:
        raise ValueError("model and vectorizer feature counts differ")
    bundle.model.predict_proba(features)
    return bundle


@lru_cache(maxsize=2)
def _read_path(identity: tuple) -> Bundle:
    bundle = joblib.load(identity[0])
    if not isinstance(bundle, dict) or bundle.get("format") != 1:
        raise ValueError("unknown model bundle format")
    return _check(Bundle(bundle["model"], bundle["vectorizer"], bundle["metrics"]))


@lru_cache(maxsize=2)
def _read_legacy(identities: tuple) -> Bundle:
    model_path, vectorizer_path, metrics_path, manifest_path = [ident[0] for ident in identities]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for path in (model_path, vectorizer_path, metrics_path):
        if file_digest(path) != manifest.get(path.name):
            raise ValueError(f"unexpected digest for {path.name}")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = _check(Bundle(joblib.load(model_path), joblib.load(vectorizer_path), metrics))
    if tuple(_identity(path) for path in (model_path, vectorizer_path, metrics_path, manifest_path)) != identities:
        raise ValueError("model files changed while loading")
    return bundle


def load_bundle(path: Path | None = None) -> Bundle:
    try:
        if path is not None:
            return _read_path(_identity(path))
        for active in (ACTIVE_BUNDLE, LEGACY_ACTIVE_BUNDLE):
            if active.exists():
                return _read_path(_identity(active))
        manifest = METRICS_PATH.with_name("manifest.json")
        return _read_legacy(tuple(_identity(file) for file in (MODEL_PATH, VECTORIZER_PATH, METRICS_PATH, manifest)))
    except Exception as exc:
        raise ModelUnavailable(f"model unavailable: {type(exc).__name__}: {exc}") from exc


def save_bundle(path: Path, model, vectorizer, metrics: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        joblib.dump({"format": 1, "model": model, "vectorizer": vectorizer, "metrics": metrics},
                    temporary, compress=3)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
