"""Exercise the offline tools through their command-line interface."""
import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BatchToolsTest(unittest.TestCase):
    def execute(self, script, source, output, *options):
        return subprocess.run(
            [sys.executable, str(ROOT / script), "--in", str(source), "--out", str(output), *options],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )

    def test_scan_preserves_positional_labels_and_skips_empty_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input.csv"
            output = Path(directory) / "output.csv"
            source.write_text(",expected\nblue running shoes,0\n,1\n", encoding="utf-8")
            result = self.execute("batch_scan.py", source, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            with output.open(encoding="utf-8-sig", newline="") as result_file:
                self.assertEqual(list(csv.reader(result_file)), [
                    ["", "expected", "Verdict"],
                    ["blue running shoes", "0", "0"],
                    ["", "1", ""],
                ])
            report = Path(directory) / "report.txt"
            result = self.execute("batch_report.py", output, report)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("TN: 1   TP: 0   FN: 0   FP: 0", report.read_text(encoding="utf-8"))

    def test_report_metrics_and_shell_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "labeled.csv"
            report = Path(directory) / "report.txt"
            source.write_text(
                "Label,Verdict\n1,1\n1,Suspicious\n0,1\n0,Normal\n0,0\n1,0\n1,\n",
                encoding="utf-8",
            )
            result = self.execute("batch_report.py", source, report)
            self.assertEqual(result.returncode, 0, result.stderr)
            content = report.read_text(encoding="utf-8")
            for line in ("TN: 2   TP: 2   FN: 1   FP: 1", "Precision: 66.67%", "Recall: 66.67%",
                         "F1: 66.67%", "Skipped rows (blank Label or Verdict): 1"):
                self.assertIn(line, content)
            source.write_text("Query,Verdict\nblue running shoes,0\n", encoding="utf-8")
            result = self.execute("batch_report.py", source, report)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No ground-truth label column", result.stderr)
            self.assertEqual(report.read_text(encoding="utf-8"), content)
