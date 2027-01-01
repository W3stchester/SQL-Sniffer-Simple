import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ml import quick_test, train_model
from ml.artifacts_store import ModelUnavailable, load_bundle
from ml.datasets import prepare_splits
from ml.experiment_config import load_single_training_config
from ml.preprocess import generate_sliding_windows, load_dataset, normalize_sql_query


class MLTest(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.train = self.write_rows("train.csv", [
            (f"{'warm summer' if index % 2 else 'cold winter'} {index}", index % 2)
            for index in range(32)
        ])
        self.selection = self.write_rows("validation.csv", [
            ("cold winter 0", 0), ("warm summer in July", 1), ("cold winter in March", 0),
        ])
        self.test = self.write_rows("eval.csv", [
            ("cold winter /* note */ 0", 0), ("warm summer in July", 1),
            ("warm summer in June", 1), ("cold winter in December", 0),
        ])

    def write_rows(self, name, rows):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Query", "Label"])
            writer.writerows(rows)
        return path

    def config(self, **overrides):
        path = self.root / "experiment.json"
        settings = {
            "dataset": {"train_path": str(self.train)},
            "split": {"n_splits": 2, "fold": "all"},
            "features": {
                "word": {"min_df": 1, "sublinear_tf": True},
                "char": {"enabled": False},
            },
            "validation": {"enabled": True, "path": str(self.selection), "threshold": 0.33},
            "evaluation": {"metrics": ["f1", "average_precision"], "primary_metric": "f1", "threshold": 0.5},
            **overrides,
        }
        path.write_text(json.dumps(settings), encoding="utf-8")
        return path

    def test_partitions_remove_train_and_selection_overlap(self):
        _, _, test = map(load_dataset, (self.train, self.selection, self.test))
        frames, report = prepare_splits(load_dataset(self.train), load_dataset(self.selection), test)
        self.assertEqual(frames[2]["Query"].tolist(), ["warm summer in June", "cold winter in December"])
        self.assertEqual(report["test"]["removed_overlap"], 2)
        self.assertEqual(report["validation"]["removed_overlap"], 1)

    def test_fractional_and_non_binary_labels_rejected(self):
        path = self.write_rows("broken.csv", [("sample", 0.9), ("sample two", 2)])
        with self.assertRaisesRegex(ValueError, "2 labels"):
            load_dataset(path)

    def test_conflicting_labels_and_same_label_duplicates(self):
        path = self.write_rows("labels.csv", [("sample", 1), ("SAMPLE", 0), ("another", 0), ("ANOTHER", 0)])
        frames, report = prepare_splits(load_dataset(path), load_dataset(self.selection), load_dataset(self.test))
        self.assertEqual(frames[0]["Query"].tolist(), ["another"])
        self.assertEqual(report["train"]["conflicting_groups"], 1)

    def test_comment_markers_in_quoted_text_are_preserved(self):
        query = "select 'notes -- draft #1' /* regular comment */ from examples"
        self.assertEqual(normalize_sql_query(query), "select 'notes -- draft #1' from examples")
        self.assertNotEqual(normalize_sql_query(query, version=1), normalize_sql_query(query))

    def test_sliding_windows_cover_tail_and_reject_gaps(self):
        self.assertEqual(generate_sliding_windows("abcdefg", 4, 2), ["abcd", "cdef", "defg"])
        with self.assertRaises(ValueError):
            generate_sliding_windows("abcdefg", 3, 4)

    def test_candidate_and_evaluate_only_use_the_same_bundle_and_references(self):
        results = self.root / "results"
        with patch.object(train_model, "RESULTS_DIR", results):
            output = train_model.run_training(
                self.train, self.test, config_path=self.config(), selection_path=self.selection,
            )
            bundle_path = output / "model.joblib"
            bundle = load_bundle(bundle_path)
            report = train_model.run_evaluate_only(self.test, bundle_path=bundle_path)
            self.assertEqual(bundle.metrics["threshold"], 0.33)
            self.assertEqual(bundle.metrics["experiment_1"]["folds"], 2)
            self.assertEqual(bundle.metrics["experiment_2_grouped"]["samples"], 2)
            self.assertEqual(bundle.metrics["headline"], report["headline"])
            with self.train.open("a", encoding="utf-8") as stream:
                stream.write("new row,0\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                train_model.run_evaluate_only(self.test, bundle_path=bundle_path)
        self.assertEqual(list(results.glob("*/model.joblib")), [bundle_path])

    def test_corrupt_bundle_has_actionable_failure(self):
        invalid = self.root / "invalid.joblib"
        invalid.write_text("invalid test artifact", encoding="utf-8")
        with self.assertRaisesRegex(ModelUnavailable, "model unavailable"):
            load_bundle(invalid)

    def test_quick_test_grid_uses_validation_threshold_and_full_cv(self):
        path = self.config(evaluation={"metrics": ["f1"], "primary_metric": "f1", "threshold": [0.45, 0.5]})
        with self.assertRaisesRegex(ValueError, "single value"):
            load_single_training_config(path)
        with patch.object(quick_test, "RESULTS_DIR", self.root / "results"):
            output = quick_test.run_quick_test(path)
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(report["split"]["folds_evaluated"], 2)
        self.assertEqual(report["summary"]["succeeded"], 2)
        self.assertEqual(report["validation"]["evaluated_rows"], 2)
        self.assertEqual(report["best_trial"]["params"]["evaluation"]["threshold"], 0.33)
        selected = load_single_training_config(output / report["best_config_json"])
        self.assertEqual(selected["threshold"], 0.33)
        self.assertEqual(selected["val_threshold"], 0.33)
        self.assertEqual(selected["selection_path"], self.selection)

    def test_quick_test_writes_invalid_status_and_fails_if_no_rank(self):
        path = self.config(classifier={"params": {"solver": "liblinear", "penalty": "elasticnet"}})
        results = self.root / "results"
        with patch.object(quick_test, "RESULTS_DIR", results), self.assertRaisesRegex(ValueError, "No trial"):
            quick_test.run_quick_test(path)
        report = json.loads(next(results.glob("*/metrics.json")).read_text(encoding="utf-8"))
        self.assertEqual(report["summary"]["invalid"], 1)
        self.assertEqual(report["summary"]["failed"], 0)
