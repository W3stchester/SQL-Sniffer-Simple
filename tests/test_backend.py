from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend import accesslog, app, database, detection, monitor


class BackendTest(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.root = Path(directory)
        self.enterContext(patch.object(database, "DB_PATH", self.root / "events.db"))
        self.client = app.app.test_client()

    def test_scan_and_monitor_store_one_record_each(self):
        response = self.client.post("/api/scan", json={"query": "blue shoes", "path": "/shop?size=9"})
        self.assertEqual(response.status_code, 200)
        result = response.get_json()
        self.assertEqual(accesslog.parse_line(result["log_line"]).values, ("9", "blue shoes"))
        inbox = self.root / "monitor.log"
        self.assertFalse(inbox.exists())
        accesslog.append_line(inbox, accesslog.format_line("GET", "/shop?q=boots", "winter coats"))
        self.assertEqual(monitor.predict_log_entry(inbox.read_text(encoding="utf-8")), "Normal")
        self.assertEqual(self.client.get("/api/stats").get_json()["totals"]["requests"], 2)
        rows = self.client.get("/api/events?verdict=Normal").get_json()["events"]
        self.assertEqual({row["source"] for row in rows}, {"scanner", "monitor"})
        self.assertEqual(next(row["log_line"] for row in rows if row["id"] == result["id"]), result["log_line"])

    def test_invalid_requests_produce_json_and_no_events(self):
        for response, status in (
            (self.client.post("/api/scan", json={"query": " "}), 400),
            (self.client.post("/api/scan", json={"query": "a" * 8193}), 413),
            (self.client.post("/api/scan", json={"query": "b", "path": "other"}), 400),
            (self.client.post("/api/scan", data="{", content_type="application/json"), 400),
            (self.client.get("/api/events?verdict=bad"), 400),
            (self.client.get("/api/events?limit=0"), 400),
            (self.client.get("/api/missing"), 404),
            (self.client.get("/api/scan"), 405),
        ):
            with self.subTest(status=status, response=response):
                self.assertEqual(response.status_code, status)
                self.assertIsInstance(response.get_json()["error"], str)
        self.assertEqual(database.recent_events(), [])

    def test_unavailable_model_is_not_reported_as_ready(self):
        with patch.object(detection, "load_active", side_effect=detection.ModelUnavailable("unavailable")):
            self.assertEqual(self.client.get("/api/health").status_code, 503)
            self.assertFalse(self.client.get("/api/health").get_json()["model_loaded"])
            self.assertEqual(self.client.post("/api/scan", json={"query": "books"}).status_code, 503)
        self.assertEqual(self.client.get("/api/health").get_json()["model_loaded"], True)
        self.assertEqual(database.recent_events(), [])

    def test_boundary_bucket_matches_kpi(self):
        now = datetime(2027, 1, 1, 11, 25, tzinfo=timezone.utc)
        self.insert("2026-12-31T11:30:00Z", prediction=1)
        self.insert("2026-12-31T11:24:59Z", prediction=1)
        self.insert("2027-01-01T11:24:59Z", prediction=0)
        stats = database.get_stats(now)
        self.assertEqual(stats["last_24h"], {"attacks": 1, "normal": 1})
        self.assertEqual(sum(bucket["attacks"] for bucket in stats["timeseries"]), 1)
        self.assertEqual(stats["timeseries"][0]["bucket"], "2026-12-31T11:00:00Z")

    def test_event_at_top_of_hour_is_in_current_bucket(self):
        now = datetime(2027, 1, 1, 11, tzinfo=timezone.utc)
        self.insert("2027-01-01T11:00:00Z")
        stats = database.get_stats(now)
        self.assertEqual(stats["last_24h"]["normal"], 1)
        self.assertEqual(stats["timeseries"][-1]["normal"], 1)

    def insert(self, ts="2027-01-01T10:00:00Z", prediction=0):
        return database.insert_event(dict(
            ts=ts, query="test query", prediction=prediction, confidence=0.8 if prediction else 0.1,
            verdict="Suspicious" if prediction else "Normal",
        ))

    def test_reset_preserves_ids_and_writes_work_in_parallel(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            ids = set(pool.map(lambda _: self.insert(), range(12)))
        self.assertEqual(len(ids), 12)
        self.assertEqual(self.client.post("/api/reset").get_json()["cleared"], 12)
        self.assertGreater(self.insert(), max(ids))

    def test_reset_does_not_replay_queued_monitor_records(self):
        self.client.post("/api/reset")
        def line(date):
            return f'- - - [{date}] "GET /search?q=books HTTP/1.1" 200 - "-" "-"'

        self.assertEqual(monitor.predict_log_entry(line("01/Jan/2000:00:00:00 +0000")), "Before reset")
        self.assertEqual(monitor.predict_log_entry(line("01/Jan/2099:00:00:00 +0000")), "Normal")
        self.assertEqual(len(database.recent_events()), 1)

    def test_combined_log_parsing_and_request_bounds(self):
        encoded = accesslog.format_line("POST", "/search?ignored&q=blue+shoes", "winter coats", 'desk "quote"')
        entry = accesslog.parse_line(encoded)
        self.assertEqual(entry.values, ("blue shoes", "winter coats"))
        self.assertEqual(entry.method, "POST")
        self.assertEqual(entry.user_agent, 'desk "quote"')
        self.assertIsNotNone(entry.timestamp)
        self.assertEqual(encoded.count("\n"), 0)
        self.assertIsNone(accesslog.parse_line('"GET /search?field HTTP/1.1"'))
        query = "&".join("q=item" for _ in range(65))
        self.assertIsNone(accesslog.parse_line(f'"GET /search?{query} HTTP/1.1"'))

    def test_file_follower_handles_truncate_rotation_and_partial_line(self):
        path = self.root / "watch.log"
        path.write_bytes(b"original record\n")
        follower = monitor.follow(path, from_start=True, interval=0)
        self.addCleanup(follower.close)
        self.assertEqual(next(follower), "original record\n")
        path.write_bytes(b"new")

        def finish_line(_):
            with path.open("ab") as stream:
                stream.write(b" record\n")

        with patch.object(monitor.time, "sleep", side_effect=finish_line) as sleep:
            self.assertEqual(next(follower), "new record\n")
            sleep.assert_called_once()
        path.rename(path.with_suffix(".old"))
        path.write_bytes(b"rotated record\n")
        self.assertEqual(next(follower), "rotated record\n")


class PackagedDashboardTest(TestCase):
    def test_static_assets_and_api_share_origin(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.html").write_text("dashboard fixture", encoding="utf-8")
            with patch.object(app, "DIST", root):
                client = app.app.test_client()
                with client.get("/") as response:
                    self.assertEqual(response.data, b"dashboard fixture")
                self.assertTrue(client.get("/api/health").get_json()["model_loaded"])
