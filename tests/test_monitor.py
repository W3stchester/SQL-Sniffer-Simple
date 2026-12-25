"""Check that monitor totals count requests rather than individual parameters."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import monitor


def classify(value):
    suspicious = value == "flagged value"
    return {
        "query": value,
        "prediction": int(suspicious),
        "confidence": 0.9 if suspicious else 0.1,
        "verdict": "Suspicious" if suspicious else "Normal",
        "attack_type": "Test" if suspicious else None,
    }


class MonitorAccountingTest(unittest.TestCase):
    def test_does_not_count_uninspected_requests_or_double_count_parameters(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(monitor.database, "DB_PATH", Path(directory) / "events.db"),
            patch.object(monitor.database, "_local", monitor.database.threading.local()),
            patch.object(monitor.detection, "detect", side_effect=classify),
        ):
            try:
                self.assertEqual(
                    monitor.predict_log_entry('"POST /items?q=blue+shoes HTTP/1.1"'),
                    "Normal",
                )
                self.assertEqual(
                    monitor.predict_log_entry(
                        '"PATCH /items?q=blue+shoes&q=flagged%20value HTTP/2.0"'
                    ),
                    "Suspicious",
                )
                self.assertEqual(
                    monitor.predict_log_entry('"GET /health?q=%20 HTTP/1.1"'),
                    "Uninspected",
                )
                stats = monitor.database.get_stats()
                self.assertEqual(
                    stats["totals"],
                    {"requests": 2, "attacks": 1, "normal": 1, "attack_rate": 50.0},
                )
                events = monitor.database.recent_events()
                self.assertEqual(
                    [(event["method"], event["path"], event["query"]) for event in events],
                    [("PATCH", "/items", "flagged value"), ("POST", "/items", "blue shoes")],
                )
            finally:
                if hasattr(monitor.database._local, "conn"):
                    monitor.database._local.conn.close()
