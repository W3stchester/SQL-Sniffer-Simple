"""Follow a combined access log and store one result per inspected request."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import accesslog, database, detection
from config import MAX_LOG_LINE_BYTES, MONITOR_LOG_PATH


def predict_log_entry(log_line: str) -> str:
    entry = accesslog.parse_line(log_line)
    if entry is None or entry.timestamp is None:
        return "Uninspected"
    result = detection.detect_most_suspicious(entry.values)
    event = dict(
        result, method=entry.method, path=entry.path, user_agent=entry.user_agent,
        source="monitor", log_line=log_line.rstrip("\r\n"), ts=entry.timestamp,
    )
    if not database.insert_monitored_event(event):
        return "Before reset"
    return result["verdict"]


def follow(path: Path, *, from_start: bool = False, interval: float = 0.2) -> Iterator[str]:
    first = True
    position = 0
    identity = None
    pending = bytearray()
    over_limit = False
    while True:
        ready = []
        read = False
        try:
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                current = opened.st_dev, opened.st_ino
                if first:
                    position = 0 if from_start else opened.st_size
                elif identity != current or opened.st_size < position:
                    position = 0
                    pending.clear()
                    over_limit = False
                first = False
                identity = current
                stream.seek(position)
                for _ in range(64):
                    chunk = stream.readline(MAX_LOG_LINE_BYTES + 1)
                    if not chunk:
                        break
                    read = True
                    over_limit = over_limit or len(pending) + len(chunk) > MAX_LOG_LINE_BYTES
                    if not over_limit:
                        pending.extend(chunk)
                    if chunk.endswith(b"\n"):
                        if not over_limit:
                            ready.append(pending.decode("utf-8", errors="replace"))
                        pending.clear()
                        over_limit = False
                position = stream.tell()
        except FileNotFoundError:
            first = False
        except OSError as exc:
            logging.warning("Could not read %s: %s", path, exc)
        yield from ready
        if not read:
            time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=MONITOR_LOG_PATH)
    parser.add_argument("--from-start", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    try:
        detection.load_active()
        args.path.parent.mkdir(parents=True, exist_ok=True)
        args.path.touch(exist_ok=True)
        database.init_db()
    except (detection.ModelUnavailable, OSError, database.DatabaseError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Monitoring {args.path}", flush=True)
    try:
        for line in follow(args.path, from_start=args.from_start):
            try:
                verdict = predict_log_entry(line)
            except (database.DatabaseError, detection.ModelUnavailable):
                logging.exception("Could not process log record")
            else:
                print(f"{verdict:12s} | {line.strip()[:120]}", flush=True)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")


if __name__ == "__main__":
    main()
