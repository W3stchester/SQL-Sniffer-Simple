#!/usr/bin/env bash
# SQL-Sniffer — one-time setup (macOS / Linux).
# Creates a virtualenv, installs Python deps, prepares .env, and ensures the
# model is ready. Safe to re-run.
set -euo pipefail
cd "$(dirname "$0")"

echo "==> SQL-Sniffer setup"

# 1. Python check
if ! command -v python3 >/dev/null 2>&1; then
  echo "ERROR: python3 not found. Install Python 3.12+ (e.g. 'brew install python')." >&2
  exit 1
fi
echo "    python3: $(python3 --version)"

# 2. Virtualenv
if [ ! -d ".venv" ]; then
  echo "==> Creating virtualenv (.venv)"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

# 3. Dependencies
echo "==> Installing Python dependencies"
python -m pip install --upgrade pip >/dev/null
pip install -r backend/requirements.txt

# 4. .env
if [ ! -f ".env" ]; then
  echo "==> Creating .env from .env.example"
  cp .env.example .env
fi

# 5. Model artifacts (pre-trained & committed; retrain only if missing)
if [ ! -f "ml/artifacts/ML_model.pkl" ] || [ ! -f "ml/artifacts/vectorizer.joblib" ]; then
  echo "==> Model artifacts missing — training now (one-time, ~1 min)"
  python ml/train_model.py
else
  echo "    model artifacts present — skipping training"
fi

echo ""
echo "==> Backend setup complete. Start the API with: ./run.sh"
