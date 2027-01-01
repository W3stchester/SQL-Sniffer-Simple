"""
Append synthetic records to the local monitor input. No HTTP requests are sent.
"""
from __future__ import annotations

import argparse
import random
import sys
import time

from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.accesslog import append_line, format_line
from config import MONITOR_LOG_PATH

BENIGN = [
    "john_doe_2024", "iphone 15 pro max", "best pizza near me", "blue running shoes",
    "how to learn python", "weather tomorrow", "order status 48213",
    "wireless headphones", "gardening tips for spring", "annual report 2025",
    "reset my password", "4-bedroom house muscat", "flight to dubai",
    "samsung galaxy s24", "coffee machine reviews",
]
MALICIOUS = [
    "admin' OR '1'='1", "admin' OR '1'='1' --", "' OR 1=1--", "1' UNION SELECT NULL,NULL--",
    "UNION SELECT username,password FROM users--", "'; DROP TABLE users; --",
    "1' AND SLEEP(5)--", "'; EXEC xp_cmdshell('whoami')--", "1' ORDER BY 10--",
    "' OR pg_sleep(10)--", "1 AND extractvalue(1,concat(0x7e,version()))",
    "' UNION SELECT table_name FROM information_schema.tables--", "1); DROP TABLE members;--",
    "' OR 'x'='x", "1 AND 1=utl_inaddr.get_host_address((SELECT user FROM dual))",
]
UAS = [
    "sqlmap/1.7", "Mozilla/5.0 (Windows NT 10.0)", "curl/8.4.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15)", "python-requests/2.31",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("count", nargs="?", default="40", help="positive count or 'loop'")
    parser.add_argument("ratio", nargs="?", type=float, default=0.3)
    parser.add_argument("--log", type=Path, default=MONITOR_LOG_PATH)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    try:
        remaining = None if args.count == "loop" else int(args.count)
    except ValueError:
        parser.error("count must be a positive integer or 'loop'")
    if remaining is not None and remaining < 1:
        parser.error("count must be positive")
    if not 0 <= args.ratio <= 1:
        parser.error("ratio must be between 0 and 1")
    rng = random.Random(args.seed)
    print(f"Writing synthetic requests to {args.log}", flush=True)
    try:
        while remaining is None or remaining > 0:
            templates = MALICIOUS if rng.random() < args.ratio else BENIGN
            agent = f"SQL-Sniffer-Simulator/1.0 {rng.choice(UAS)}"
            append_line(args.log, format_line("GET", "/search", rng.choice(templates), agent))
            if remaining is not None:
                remaining -= 1
            time.sleep(rng.uniform(0.4, 1.6) if remaining is None else 0.05)
    except KeyboardInterrupt:
        print("\nStopped.")
    except OSError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
