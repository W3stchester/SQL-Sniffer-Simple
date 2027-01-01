"""Flask API and optional built dashboard."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import accesslog, database, detection
from config import BASE_DIR, HOST, MAX_QUERY_LENGTH, server_port

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024
DIST = BASE_DIR / "frontend" / "dist"


@app.get("/api/health")
def health():
    try:
        detection.load_active()
    except detection.ModelUnavailable as exc:
        return jsonify(status="degraded", model_loaded=False, error=str(exc)), 503
    return jsonify(status="ok", model_loaded=True)


@app.get("/api/model")
def model_info():
    return jsonify(detection.load_active().metrics)


@app.post("/api/scan")
def scan():
    body = request.get_json()
    if not isinstance(body, dict):
        return jsonify(error="request body must be an object"), 400
    raw_query = body.get("query")
    if not isinstance(raw_query, str) or not raw_query.strip():
        return jsonify(error="query must be a non-empty string"), 400
    if len(raw_query) > MAX_QUERY_LENGTH:
        return jsonify(error=f"query must be at most {MAX_QUERY_LENGTH} characters"), 413
    query = raw_query.strip()
    metadata = {
        "source": (64, "scanner"),
        "method": (20, "GET"),
        "user_agent": (1024, request.headers.get("User-Agent", "SQL-Sniffer-Client")[:1024]),
        "path": (2048, "/search"),
    }
    event = {}
    for key, (max_length, default) in metadata.items():
        value = body.get(key, default)
        if not isinstance(value, str) or not value.strip() or len(value) > max_length:
            return jsonify(error=f"{key} must be a non-empty string of at most {max_length} characters"), 400
        event[key] = value
    event["method"] = event["method"].upper()
    try:
        event["log_line"] = accesslog.format_line(event["method"], event["path"], query, event["user_agent"])
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    event.update(detection.detect(query))
    event["id"] = database.insert_event(event)
    return jsonify(event)


@app.post("/api/reset")
def reset():
    return jsonify(status="ok", cleared=database.clear_events())


@app.get("/api/events")
def events():
    try:
        limit = int(request.args.get("limit", "50"))
        if limit < 1:
            raise ValueError()
    except ValueError:
        return jsonify(error="limit must be a positive integer"), 400
    verdict = request.args.get("verdict")
    if verdict is not None and verdict not in database.VERDICTS:
        return jsonify(error="verdict must be Suspicious or Normal"), 400
    return jsonify(events=database.recent_events(min(limit, 500), verdict))


@app.get("/api/stats")
def stats():
    return jsonify(database.get_stats())


@app.errorhandler(detection.ModelUnavailable)
def unavailable(error):
    return jsonify(error=str(error)), 503


@app.errorhandler(database.DatabaseError)
def database_error(error):
    app.logger.error("Database operation failed: %s", error)
    return jsonify(error="event store unavailable"), 503


@app.errorhandler(HTTPException)
def http_error(error):
    if request.path == "/api" or request.path.startswith("/api/"):
        return jsonify(error=error.description), error.code
    return error


@app.get("/")
def dashboard():
    return send_from_directory(DIST, "index.html")


@app.get("/assets/<path:asset>")
def assets(asset):
    return send_from_directory(DIST / "assets", asset)


@app.get("/favicon.svg")
def favicon():
    return send_from_directory(DIST, "favicon.svg")


def main() -> None:
    try:
        port = server_port()
        database.init_db()
    except (ValueError, OSError, database.DatabaseError) as exc:
        raise SystemExit(str(exc)) from exc
    app.run(host=HOST, port=port, debug=os.getenv("FLASK_DEBUG", "").lower() in {"1", "true"},
            threaded=True)


if __name__ == "__main__":
    main()
