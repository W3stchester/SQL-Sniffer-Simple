"""Apache-style access logging + log parsing (without client IP tracking).

The live API appends a combined-log line for every request so the standalone
monitor (backend/monitor.py) has a realistic feed to tail.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote_plus

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ACCESS_LOG_PATH  # noqa: E402

_REQ_RE = re.compile(r'"([A-Z][A-Z0-9_-]*) (\S+) HTTP/\d+(?:\.\d+)?"')


def write_access_log(method: str, path: str, status: int = 200,
                     size: int = 512, user_agent: str = "-", referer: str = "-") -> str:
    ts = datetime.now(timezone.utc).strftime("%d/%b/%Y:%H:%M:%S +0000")
    line = f'- - - [{ts}] "{method} {path} HTTP/1.1" {status} {size} "{referer}" "{user_agent}"\n'
    try:
        ACCESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(ACCESS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(line)
    except OSError as e:
        print(f"[accesslog] could not write log: {e}")
    return line


def extract_request(log_line: str) -> tuple[str, str, list[str]] | None:
    """Extract the method, path and non-empty URL parameter values."""
    match = _REQ_RE.search(log_line)
    if not match:
        return None
    method, target = match.groups()
    path, _, query = target.partition("?")
    values = [
        unquote_plus(field.split("=", 1)[-1])
        for field in query.split("&")
    ]
    return method, path, [value for value in values if value.strip()]


def extract_user_agent(log_line: str) -> str | None:
    parts = log_line.split('"')
    return parts[-2] if len(parts) >= 6 else None
