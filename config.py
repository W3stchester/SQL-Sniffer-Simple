"""Central configuration for SQL-Sniffer.

All settings are read from environment variables (loaded from .env if present),
with safe defaults so the project runs out-of-the-box after `pip install`.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
DATA_DIR = BASE_DIR / "data"
ML_DIR = BASE_DIR / "ml"
ARTIFACTS_DIR = ML_DIR / "artifacts"
ML_CONFIG_DIR = ML_DIR / "configs"
LOGS_DIR = BASE_DIR / "logs"
RUNTIME_DIR = BASE_DIR / "runtime"
EXPERIMENTS_DIR = RUNTIME_DIR / "experiments"

# ---- ML artifacts ----
MODEL_PATH = ARTIFACTS_DIR / "ML_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
ACTIVE_BUNDLE = RUNTIME_DIR / "models" / "active.joblib"
LEGACY_ACTIVE_BUNDLE = ARTIFACTS_DIR / "active.joblib"

# ---- Datasets (Modified = experiment 1 / train ; clean = experiment 2 / eval) ----
TRAIN_DATASET = DATA_DIR / "train.csv"
EVAL_DATASET = DATA_DIR / "eval-test.csv"

# ---- Database & logs ----
def project_path(value: str | Path) -> Path:
    return BASE_DIR / value


DB_PATH = project_path(os.getenv("DB_PATH", str(RUNTIME_DIR / "sql-sniffer.db")))
MONITOR_LOG_PATH = project_path(
    os.getenv("MONITOR_LOG_PATH") or os.getenv("ACCESS_LOG_PATH") or LOGS_DIR / "monitor.log"
)
MAX_QUERY_LENGTH = 8192
MAX_LOG_LINE_BYTES = 65536
MAX_PARAMETER_VALUES = 64

# ---- Web server ----
HOST = os.getenv("HOST", "127.0.0.1")


def server_port() -> int:
    try:
        port = int(os.getenv("PORT", "5000"))
    except ValueError:
        port = 0
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be an integer between 1 and 65535")
    return port
