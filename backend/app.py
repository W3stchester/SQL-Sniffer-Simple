"""
Endpoints (all JSON):
    GET  /api/health           service + model status
    GET  /api/model            model metadata + metrics (ml/artifacts/metrics.json)
    POST /api/scan             {query, source?} -> detection result
    POST /api/reset            clear recorded detections
    GET  /api/events           recent events  (?limit=&verdict=)
    GET  /api/stats            aggregated dashboard statistics
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from urllib.parse import quote

from flask import Flask, jsonify, request

_BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BACKEND_DIR))
sys.path.insert(0, str(_BACKEND_DIR.parent))

import accesslog  # noqa: E402
import database  # noqa: E402
import detection  # noqa: E402
from config import (  # noqa: E402
    HOST,
    METRICS_PATH,
    PORT,
    VERSION,
)

app = Flask(__name__, static_folder=None)
database.init_db()

DEFAULT_UA = "SQL-Sniffer-Client"


def _load_metrics() -> dict | None:
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_metrics_cache: dict | None = _load_metrics()


@app.get("/api/health")
def health():
    return jsonify(
        status="ok",
        version=VERSION,
        model_loaded=detection.model_loaded(),
    )


@app.get("/api/model")
def model_info():
    if _metrics_cache is not None:
        return jsonify(_metrics_cache)
    return jsonify(error="metrics not found; run ml/train_model.py"), 404


@app.post("/api/scan")
def scan():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}

    raw_query = data.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        return jsonify(error="missing or invalid 'query' (must be a non-empty string)"), 400
    query = raw_query.strip()

    source = data.get("source") if isinstance(data.get("source"), str) and data.get("source") else "scanner"
    raw_method = data.get("method")
    method = raw_method.upper() if isinstance(raw_method, str) and raw_method else "GET"
    raw_ua = data.get("user_agent")
    user_agent = raw_ua if isinstance(raw_ua, str) and raw_ua else request.headers.get("User-Agent", DEFAULT_UA)
    raw_path = data.get("path")
    path = raw_path if isinstance(raw_path, str) and raw_path else "/search"

    result = detection.detect(query)
    log_line = accesslog.write_access_log(
        method, f"{path}?q={quote(query)}", user_agent=user_agent
    )

    event = {
        **result,
        "method": method,
        "path": path,
        "user_agent": user_agent,
        "source": source,
        "log_line": log_line.strip(),
    }

    event_id = database.insert_event(event)
    event["id"] = event_id
    return jsonify(event)


@app.post("/api/reset")
def reset():
    global _metrics_cache
    cleared = database.clear_events()
    _metrics_cache = _load_metrics()
    detection.reload_threshold()
    return jsonify(status="ok", cleared=cleared)


@app.get("/api/events")
def events():
    raw_limit = request.args.get("limit", "50")
    try:
        limit = int(raw_limit)
    except (TypeError, ValueError):
        return jsonify(error="invalid 'limit' (must be an integer)"), 400
    if limit < 1:
        return jsonify(error="invalid 'limit' (must be >= 1)"), 400
    limit = min(limit, 500)
    verdict = request.args.get("verdict")
    return jsonify(events=database.recent_events(limit=limit, verdict=verdict))


@app.get("/api/stats")
def stats():
    data = database.get_stats()
    if _metrics_cache is not None:
        data["model"] = _metrics_cache.get("headline", {})
    return jsonify(data)


@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return jsonify(error="not found"), 404
    return error


def main() -> None:
    print(f"SQL-Sniffer v{VERSION}  |  model_loaded={detection.model_loaded()}")
    print(f"API: http://{HOST}:{PORT}")
    app.run(host=HOST, port=PORT, debug=bool(os.getenv("FLASK_DEBUG")), threaded=True)


if __name__ == "__main__":
    main()
