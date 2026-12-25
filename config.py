"""Central configuration for SQL-Sniffer.

All settings are read from environment variables (loaded from .env if present),
with safe defaults so the project runs out-of-the-box after `pip install`.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:  # python-dotenv missing -> rely on real env vars
    pass

# ---- Paths ----
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ML_DIR = BASE_DIR / "ml"
ARTIFACTS_DIR = ML_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"
RUNTIME_DIR = BASE_DIR / "runtime"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

for _d in (LOGS_DIR, RUNTIME_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---- ML artifacts ----
MODEL_PATH = ARTIFACTS_DIR / "ML_model.pkl"
VECTORIZER_PATH = ARTIFACTS_DIR / "vectorizer.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# ---- Datasets (Modified = experiment 1 / train ; clean = experiment 2 / eval) ----
TRAIN_DATASET = DATA_DIR / "Modified_SQL_Dataset.csv"
EVAL_DATASET = DATA_DIR / "clean_sql_dataset.csv"

# ---- Database & logs ----
DB_PATH = RUNTIME_DIR / "sql-sniffer.db"
ACCESS_LOG_PATH = Path(os.getenv("ACCESS_LOG_PATH", str(LOGS_DIR / "access.log")))
if not ACCESS_LOG_PATH.is_absolute():
    ACCESS_LOG_PATH = BASE_DIR / ACCESS_LOG_PATH

# ---- Web server ----
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "5000"))

VERSION = "1.0.0"
