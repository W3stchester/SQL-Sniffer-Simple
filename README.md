<div align="center">

# 🛡️ SQL-Sniffer

### Machine-Learning Intrusion Detection System for SQL Injection Attacks

*Real-time detection · live monitoring dashboard*

Built with **Python + scikit-learn** (Logistic Regression), **Flask**, and a
**React + Vite + TypeScript** dashboard.

</div>

---

## ✨ What it does

SQL-Sniffer inspects incoming queries, classifies each query as **Suspicious**
or **Normal** with a trained logistic-regression model, stores detections in
SQLite, and displays metrics and attack breakdowns in a real-time dashboard.

- 🧠 **ML detection** — Logistic Regression over TF-IDF word + character n-grams with SQL-aware normalization and sliding-window max-pooling against obfuscation and good-word padding.
- ⚡ **Real-time monitoring** — inline REST API (`POST /api/scan`) plus a standalone `tail -f` access-log monitor (`backend/monitor.py`).
- 📊 **Live dashboard** — interactive query scanner, KPI cards, 24-hour threat timeline, attack-type breakdown, live detection feed, and model evaluation metrics.
- 🧹 **Privacy-focused** — no SMTP email alerting, no client IP tracking, and no geolocation lookups.

---

## 📈 Model Results

| Metric | Experiment 1 (grouped 20%) | Experiment 2 (full) | Experiment 2 (unseen-only) |
|---|---|---|---|
| Accuracy | **99.60%** | **95.92%** | **94.39%** |
| Precision | **99.52%** | **99.87%** | **99.85%** |
| Recall | **99.38%** | **92.33%** | **89.39%** |
| F1 | **99.45%** | **95.95%** | **94.33%** |
| TP / TN | 2,262 / 3,897 | 71,789 / 70,482 | 49,708 / 50,914 |
| FP / FN | 11 / 14 | 93 / 5,960 | 76 / 5,903 |
| Samples | 6,184 | 148,324 | 106,601 |

Active artifact configuration (`ml/config_final_v2_robust.json`, scikit-learn `1.8.0`):

- **Model:** `LogisticRegression(C=1.0, penalty="l2", solver="liblinear", class_weight="balanced", max_iter=1000, random_state=42)`
- **Pipeline (`108,568` features):** `sql_norm -> FeatureUnion(word-tfidf 1-2 gram + char_wb-tfidf 2-5 gram) -> VarianceThreshold`
- **Defenses & threshold:** `normalize_sql = true`, `sliding_window = {enabled: true, window_size: 200, stride: 100}`, `threshold = 0.35`

The dashboard highlights the unseen-only result. Experiment 1 groups equivalent
queries before splitting and fits the vectorizer on the training fold only.
Unseen-only excludes evaluation queries matching training after lowercasing,
whitespace, and operator-spacing normalization. Both the backend and
`--evaluate-only` read `threshold`, `preprocessing`, and `inference` directly
from `metrics.json` (defaulting to `0.5` and defenses off when omitted).

> Metrics are stored in [`ml/artifacts/metrics.json`](ml/artifacts/metrics.json) and generated with `python ml/train_model.py --config ml/config_final_v2_robust.json`.

---

## 🚀 Quick start (local development)

### 1. Backend (Python / Flask)

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env   # optional: configure HOST and PORT
python backend/app.py
```

The Flask API runs on **http://127.0.0.1:5000**. Check it at `/api/health`.

### 2. Frontend (React / Vite)

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the dashboard at **http://localhost:3000**. Vite proxies `/api` requests to
`http://127.0.0.1:5000`.

### 3. Generate demo traffic (optional)

```bash
source .venv/bin/activate
python backend/simulate_traffic.py 60 0.35     # 60 requests, ~35% malicious
python backend/simulate_traffic.py loop        # continuous stream
```

### 4. Training, quick test & evaluation CLI

```bash
source .venv/bin/activate

# Default training + both evaluations (writes to ml/artifacts/)
python ml/train_model.py
python ml/train_model.py --config ml/config_final_v2_robust.json --eval-dataset "path/to/eval-test.csv"

# Custom training dataset (writes to ml/results/trainYYYYMMDD_HHMMSS/)
python ml/train_model.py --train-dataset "path/to/train.csv" --eval-dataset "path/to/eval.csv"

# Dev-only parameter grid search with CLI progress bar, validation set & caching
# (writes config.json, results.csv, and metrics.json to ml/results/qtYYYYMMDD_HHMMSS/)
python ml/quick_test.py
python ml/quick_test.py --config ml/config.json.example

# Evaluate saved artifacts without retraining (uses saved threshold & defenses)
python ml/train_model.py --evaluate-only --eval-dataset "path/to/new_dataset.csv"
```

### 5. Tests

```bash
source .venv/bin/activate
python tests/smoke_test.py
python -m unittest discover tests
```

---

## ⚙️ Configuration

Copy `.env.example` to `.env` if you want to override defaults:

```env
HOST=127.0.0.1
PORT=5000
```

---

## 📁 Project structure

```text
sql-sniffer/
├── backend/
│   ├── app.py                   # Flask REST API + cache reload on /api/reset
│   ├── detection.py             # Load model + threshold/normalization/windowing inference
│   ├── database.py              # SQLite event store + statistics
│   ├── accesslog.py             # Access log writer & parser (no IP logging)
│   ├── monitor.py               # Standalone tail -f log monitor
│   ├── simulate_traffic.py      # Demo traffic generator
│   └── requirements.txt         # Pinned Python dependencies
├── ml/
│   ├── preprocess.py            # SQL normalization, sliding windows, TF-IDF/Count pipeline
│   ├── train_model.py           # Core training, score_queries & --evaluate-only CLI
│   ├── quick_test.py            # Dev-only grid search, progress bar & caching tool
│   ├── config.json.example      # Commented JSON template for quick_test / training
│   ├── config_final_v2_robust.json  # Active robust TF-IDF + defenses config
│   ├── config_final.json        # Previous baseline final config
│   ├── config_01_count.json     # CountVectorizer experiment config
│   ├── config_02_tfidf.json     # TF-IDF experiment config
│   ├── config_03a_cv_count.json # Full-CV Count experiment config
│   ├── config_03b_cv_tfidf.json # Full-CV TF-IDF experiment config
│   ├── artifacts/               # ML_model.pkl, vectorizer.joblib, metrics.json
│   └── results/                 # Timestamped CLI outputs (qt*, train*, test*)
├── frontend/                    # React + Vite + TypeScript dashboard
├── data/                        # Bundled datasets (train.csv, validation.csv)
├── tests/
│   ├── smoke_test.py            # Detection, DB, and optional live API smoke test
│   ├── test_monitor.py          # Log monitor accounting tests
│   └── test_train_cli.py        # Training/CLI, normalization, windowing & config tests
├── docs/                        # Project documentation
├── config.py                    # Central configuration (.env driven)
└── .env.example                 # HOST and PORT template
```

---

## ⚠️ Scope & ethics

SQL-Sniffer **detects** potential SQL injection strings — it does not execute
SQL or perform attacks. Use it only to monitor and defend applications you own.
