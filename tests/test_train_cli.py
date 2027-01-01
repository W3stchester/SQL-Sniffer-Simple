"""Unit tests for ml/train_model.py CLI modes, config validation, and artifact safety.

Uses lightweight stubs when scikit-learn / pandas / joblib are not installed so
every branch of the CLI can still be verified with the Python standard library.
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class _FakeSeries:
    def __init__(self, data):
        self._data = list(data)
        self.iloc = self._ILoc(self._data)
        self.str = self._StrAccessor(self._data)

    class _ILoc:
        def __init__(self, data):
            self._data = data

        def __getitem__(self, idx):
            if isinstance(idx, int):
                return self._data[idx]
            if hasattr(idx, "__iter__"):
                return _FakeSeries([self._data[int(i)] for i in idx])
            return self._data[idx]

    class _StrAccessor:
        def __init__(self, data):
            self._data = data

        def lower(self):
            return _FakeSeries([str(x).lower() for x in self._data])

        def strip(self):
            return _FakeSeries([str(x).strip() for x in self._data])

        def replace(self, pattern, repl, regex=False):
            import re

            return _FakeSeries([re.sub(pattern, repl, str(x)) for x in self._data])

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        return np.asarray(self._data, dtype=dtype)

    def isin(self, values):
        s = set(values)
        return _FakeBoolSeries([x in s for x in self._data])

    def to_numpy(self):
        return _FakeArray(self._data)

    def value_counts(self):
        counts: dict = {}
        for x in self._data:
            counts[x] = counts.get(x, 0) + 1
        return types.SimpleNamespace(to_dict=lambda: counts)


class _FakeBoolSeries:
    def __init__(self, data):
        self._data = [bool(x) for x in data]

    def __invert__(self):
        return _FakeBoolSeries([not x for x in self._data])

    def to_numpy(self):
        return _FakeMask(self._data)


class _FakeMask:
    def __init__(self, data):
        self._data = list(data)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        return np.asarray(self._data, dtype=dtype)

    def sum(self):
        return sum(1 for x in self._data if x)


class _FakeArray:
    def __init__(self, data):
        self._data = list(data)

    def __len__(self):
        return len(self._data)

    def __iter__(self):
        return iter(self._data)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        return np.asarray(self._data, dtype=dtype)

    def __getitem__(self, key):
        if isinstance(key, _FakeMask):
            return _FakeArray([v for v, keep in zip(self._data, key._data) if keep])
        if isinstance(key, tuple) and len(key) == 2:
            rows, col = key
            if rows == slice(None):
                return [r[col] for r in self._data]
        return self._data[key]


class _FakeMatrix:
    def __init__(self, rows):
        self._rows = list(rows)
        self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def __len__(self):
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        return np.asarray(self._rows, dtype=dtype)


class _FakeDataFrame:
    def __init__(self, rows):
        self._rows = list(rows)

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, key):
        return _FakeSeries([r[key] for r in self._rows])


class _FakeVectorizer:
    """Minimal stand-in that records fit/transform calls."""

    def __init__(self, *, fail_on_fit=False, **kwargs):
        self.kwargs = kwargs
        self.fail_on_fit = fail_on_fit
        self.fit_calls: list[list[str]] = []
        self.transform_calls: list[list[str]] = []
        self.fitted = False

    def fit_transform(self, queries):
        qs = list(queries)
        self.fit_calls.append(qs)
        if self.fail_on_fit:
            raise ValueError("empty vocabulary")
        self.fitted = True
        return _FakeMatrix([[1.0 if "'" in q else 0.0, float(len(q))] for q in qs])

    def transform(self, queries):
        qs = list(queries)
        self.transform_calls.append(qs)
        return _FakeMatrix([[1.0 if "'" in q else 0.0, float(len(q))] for q in qs])


class _StrictNoFitVectorizer(_FakeVectorizer):
    def fit(self, *args, **kwargs):
        raise AssertionError("fit() must NEVER be called in --evaluate-only mode!")

    def fit_transform(self, *args, **kwargs):
        raise AssertionError("fit_transform() must NEVER be called in --evaluate-only mode!")


class _FakeClassifier:
    classes_ = [0, 1]

    def __init__(self, **params):
        self.params = params
        self.fit_calls = 0

    def fit(self, X, y):
        self.fit_calls += 1
        return self

    def get_params(self):
        return dict(self.params)

    def predict(self, X):
        return _FakeArray([1 if row[0] > 0 else 0 for row in X])

    def predict_proba(self, X):
        return _FakeArray([[0.1, 0.9] if row[0] > 0 else [0.9, 0.1] for row in X])


class _StrictNoFitClassifier(_FakeClassifier):
    def fit(self, *args, **kwargs):
        raise AssertionError("model.fit() must NEVER be called in --evaluate-only mode!")


class _FakeSplitter:
    def __init__(self, n_splits=5, shuffle=True, random_state=None):
        self.n_splits = n_splits
        self.shuffle = shuffle
        self.random_state = random_state

    def split(self, queries, labels, groups):
        n = len(queries)
        for fold in range(self.n_splits):
            test = [i for i in range(n) if i % self.n_splits == fold]
            train = [i for i in range(n) if i % self.n_splits != fold]
            yield train, test


def _fake_confusion_matrix(y_true, y_pred, labels=(0, 1)):
    yt = list(y_true)
    yp = list(y_pred)
    tn = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    return types.SimpleNamespace(ravel=lambda: (tn, fp, fn, tp))


def _fake_accuracy(y_true, y_pred):
    yt, yp = list(y_true), list(y_pred)
    return sum(1 for a, b in zip(yt, yp) if a == b) / len(yt) if yt else 0.0


def _fake_precision(y_true, y_pred, zero_division=0):
    yt, yp = list(y_true), list(y_pred)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(yt, yp) if a == 0 and b == 1)
    return tp / (tp + fp) if (tp + fp) else float(zero_division)


def _fake_recall(y_true, y_pred, zero_division=0):
    yt, yp = list(y_true), list(y_pred)
    tp = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 1)
    fn = sum(1 for a, b in zip(yt, yp) if a == 1 and b == 0)
    return tp / (tp + fn) if (tp + fn) else float(zero_division)


def _fake_f1(y_true, y_pred, zero_division=0):
    p = _fake_precision(y_true, y_pred, zero_division=zero_division)
    r = _fake_recall(y_true, y_pred, zero_division=zero_division)
    return (2 * p * r / (p + r)) if (p + r) else float(zero_division)


def _fake_load_csv(path, encoding="utf-8", encoding_errors="replace"):
    rows = []
    with open(path, encoding=encoding, errors=encoding_errors, newline="") as f:
        for row in csv.DictReader(f):
            rows.append({"Query": row["Query"], "Label": int(row["Label"])})
    return _FakeDataFrame(rows)


def _install_fake_deps():
    """Install lightweight stubs only if real scientific packages are missing."""
    try:
        import sklearn  # noqa: F401
        import pandas  # noqa: F401
        import joblib  # noqa: F401
        return False
    except ImportError:
        pass

    pd = types.ModuleType("pandas")
    pd.read_csv = _fake_load_csv
    pd.to_numeric = lambda s, errors="coerce": s
    pd.DataFrame = _FakeDataFrame

    sk = types.ModuleType("sklearn")
    sk.__version__ = "1.8.0-stub"

    sk_fe = types.ModuleType("sklearn.feature_extraction")
    sk_fet = types.ModuleType("sklearn.feature_extraction.text")

    class _BaseVec:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    sk_fet.CountVectorizer = _BaseVec
    sk_fet.TfidfVectorizer = _BaseVec

    sk_fs = types.ModuleType("sklearn.feature_selection")
    sk_fs.VarianceThreshold = lambda threshold=0.0: ("variance", threshold)

    sk_pipe = types.ModuleType("sklearn.pipeline")
    sk_pipe.FeatureUnion = lambda transformers, transformer_weights=None: (
        "union",
        transformers,
        transformer_weights,
    )
    sk_pipe.Pipeline = lambda steps: ("pipeline", steps)

    sk_lm = types.ModuleType("sklearn.linear_model")
    sk_lm.LogisticRegression = _FakeClassifier

    sk_metrics = types.ModuleType("sklearn.metrics")
    sk_metrics.accuracy_score = _fake_accuracy
    sk_metrics.precision_score = _fake_precision
    sk_metrics.recall_score = _fake_recall
    sk_metrics.f1_score = _fake_f1
    sk_metrics.confusion_matrix = _fake_confusion_matrix
    sk_metrics.roc_auc_score = lambda yt, ys: 0.95
    sk_metrics.average_precision_score = lambda yt, ys: 0.94

    sk_ms = types.ModuleType("sklearn.model_selection")
    sk_ms.StratifiedGroupKFold = _FakeSplitter

    joblib_mod = types.ModuleType("joblib")
    _store: dict[str, object] = {}

    def _dump(obj, path):
        Path(path).write_text(f"STUB:{type(obj).__name__}", encoding="utf-8")
        _store[str(path)] = obj

    def _load(path):
        return _store[str(path)]

    joblib_mod.dump = _dump
    joblib_mod.load = _load

    for name, mod in {
        "pandas": pd,
        "sklearn": sk,
        "sklearn.feature_extraction": sk_fe,
        "sklearn.feature_extraction.text": sk_fet,
        "sklearn.feature_selection": sk_fs,
        "sklearn.pipeline": sk_pipe,
        "sklearn.linear_model": sk_lm,
        "sklearn.metrics": sk_metrics,
        "sklearn.model_selection": sk_ms,
        "joblib": joblib_mod,
    }.items():
        sys.modules[name] = mod
    return True


_USING_STUBS = _install_fake_deps()
tm = importlib.import_module("ml.train_model")
qt = importlib.import_module("ml.quick_test")
prep = importlib.import_module("ml.preprocess")


def _write_csv(path: Path, rows: list[tuple[str, int]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Query", "Label"])
        writer.writerows(rows)
    return path


class TrainCliTest(unittest.TestCase):
    def test_example_config_is_valid_and_expands_cartesian_product(self):
        cfg_path = ROOT / "ml" / "config.json.example"
        cfg = qt.load_and_validate_quick_test_config(cfg_path)
        trials = qt.expand_quick_test_trials(cfg)
        # 3 C * 2 solver * 1 max_iter * 2 class_weight * 2 threshold = 24
        self.assertEqual(len(trials), 24)
        self.assertEqual(cfg["classifier"]["algorithm"], "logistic_regression")
        self.assertEqual(cfg["evaluation"]["primary_metric"], "f1")
        self.assertEqual(cfg["evaluation"]["threshold"], [0.35, 0.5])

    def test_arg_conflicts_rejected(self):
        parser = tm.build_parser()
        invalid_invocations = [
            ["--evaluate-only", "--train-dataset", "a.csv"],
            ["--evaluate-only", "--config", "c.json"],
            ["--eval-output", "out.json"],
            ["--quick-test"],
        ]
        for argv in invalid_invocations:
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit):
                    args = parser.parse_args(argv)
                    tm.validate_args(parser, args)

        # --config is valid in normal training mode
        args = parser.parse_args(["--config", "c.json"])
        tm.validate_args(parser, args)
        self.assertEqual(args.config, Path("c.json"))

        # quick_test.py has its own standalone CLI parser
        qt_args = qt.build_parser().parse_args(["--config", "c.json"])
        self.assertEqual(qt_args.config, Path("c.json"))

    def test_config_validation_catches_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cases = {
                "bad_json": "{not valid json",
                "unknown_root": json.dumps({"unknown": 1}),
                "bad_algo": json.dumps({"classifier": {"algorithm": "xgboost"}}),
                "bad_fold": json.dumps({"split": {"n_splits": 5, "fold": 5}}),
                "bad_primary": json.dumps({"evaluation": {"metrics": ["f1"], "primary_metric": "roc_auc"}}),
                "empty_list": json.dumps({"classifier": {"params": {"C": []}}}),
                "bad_ngram": json.dumps({"features": {"word": {"ngram_range": [3, 1]}}}),
                "bad_analyzer": json.dumps({"features": {"char": {"analyzer": "word"}}}),
                "thr_zero": json.dumps({"evaluation": {"threshold": 0}}),
                "thr_one": json.dumps({"evaluation": {"threshold": 1.0}}),
                "thr_gt_one": json.dumps({"evaluation": {"threshold": [0.5, 1.2]}}),
                "thr_empty": json.dumps({"evaluation": {"threshold": []}}),
                "thr_str": json.dumps({"evaluation": {"threshold": "0.5"}}),
            }
            for name, content in bad_cases.items():
                p = Path(tmp) / f"{name}.json"
                p.write_text(content, encoding="utf-8")
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        qt.load_and_validate_quick_test_config(p)

            comment_cfg = Path(tmp) / "with_comments.json"
            comment_cfg.write_text(
                '{\n  "dataset": {"train_path": "dir//train.csv"} // trailing comment\n}\n',
                encoding="utf-8",
            )
            parsed = qt.load_and_validate_quick_test_config(comment_cfg)
            self.assertEqual(parsed["dataset"]["train_path"], "dir//train.csv")

    def test_validate_trial_rejects_incompatible_combos(self):
        base = qt.expand_quick_test_trials(qt.build_default_quick_test_config())[0]

        both_off = json.loads(json.dumps(base))
        both_off["word"]["enabled"] = False
        both_off["char"]["enabled"] = False
        self.assertIsNotNone(qt.validate_trial(both_off))

        bad_solver = json.loads(json.dumps(base))
        bad_solver["classifier_params"]["solver"] = "liblinear"
        bad_solver["classifier_params"]["penalty"] = "elasticnet"
        self.assertIsNotNone(qt.validate_trial(bad_solver))

        bad_df = json.loads(json.dumps(base))
        bad_df["word"]["min_df"] = 0.8
        bad_df["word"]["max_df"] = 0.2
        self.assertIsNotNone(qt.validate_trial(bad_df))

    def test_build_vectorizer_modes(self):
        default_pipe = prep.build_vectorizer()
        self.assertIn("word", tm.describe_vectorizer())
        self.assertIn("char_wb", tm.describe_vectorizer())
        self.assertIn("VarianceThreshold", tm.describe_vectorizer())
        if _USING_STUBS:
            steps = default_pipe[1]
            self.assertEqual([s[0] for s in steps], ["features", "variance"])
            union_transformers = steps[0][1][1]
            self.assertEqual([t[0] for t in union_transformers], ["word", "char"])

            word_only = prep.build_vectorizer(
                char_config={"enabled": False},
                feature_selection_config={"enabled": False},
            )
            self.assertEqual([s[0] for s in word_only[1]], ["features"])
            self.assertEqual([t[0] for t in word_only[1][0][1][1]], ["word"])

            with self.assertRaises(ValueError):
                prep.build_vectorizer(
                    word_config={"enabled": False},
                    char_config={"enabled": False},
                )

    def test_evaluate_only_never_fits_and_preserves_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            results = root / "results"
            artifacts.mkdir()
            results.mkdir()

            train_csv = _write_csv(root / "train.csv", [("normal one", 0), ("' OR 1=1", 1)] * 5)
            eval_csv = _write_csv(
                root / "eval.csv",
                [("normal one", 0), ("new benign query", 0), ("' OR 2=2", 1), ("' UNION SELECT", 1)],
            )
            model_path = artifacts / "ML_model.pkl"
            vec_path = artifacts / "vectorizer.joblib"
            metrics_path = artifacts / "metrics.json"
            base_metrics = {
                "generated_at": "2026-01-01T00:00:00Z",
                "sklearn_version": "1.8.0",
                "model": "LogisticRegression",
                "model_params": tm.CLASSIFIER_PARAMS,
                "features": {"n_features": 2, "vectorizer": "default"},
                "datasets": {"train": {"file": "train.csv", "path": str(train_csv), "rows": 10}},
                "experiment_1": {"accuracy": 99.0, "precision": 99.0, "recall": 99.0, "f1": 99.0},
                "experiment_2_full": {"accuracy": 90.0},
                "experiment_2_unseen": {"accuracy": 88.0},
                "headline": {"accuracy": 88.0, "precision": 88.0, "recall": 88.0, "f1": 88.0},
            }
            metrics_path.write_text(json.dumps(base_metrics), encoding="utf-8")

            strict_model = _StrictNoFitClassifier()
            strict_vec = _StrictNoFitVectorizer()
            model_path.write_text("orig-model", encoding="utf-8")
            vec_path.write_text("orig-vec", encoding="utf-8")
            orig_metrics_text = metrics_path.read_text(encoding="utf-8")

            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results), \
                 mock.patch.object(tm, "TRAIN_DATASET", train_csv), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm.joblib, "load", side_effect=[strict_model, strict_vec]):
                tm.run_evaluate_only(eval_csv)

            # Original artifacts untouched
            self.assertEqual(model_path.read_text(encoding="utf-8"), "orig-model")
            self.assertEqual(vec_path.read_text(encoding="utf-8"), "orig-vec")
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), orig_metrics_text)

            test_dirs = list(results.glob("test*"))
            self.assertEqual(len(test_dirs), 1)
            out_metrics = json.loads((test_dirs[0] / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(out_metrics["experiment_1"]["accuracy"], 99.0)
            self.assertEqual(out_metrics["experiment_2_full"]["samples"], 4)
            self.assertEqual(out_metrics["experiment_2_unseen"]["samples"], 3)
            self.assertEqual(out_metrics["datasets"]["eval"]["path"], str(eval_csv))

            # Missing reference training CSV -> unavailable unseen (no fake values), still saved under results/test*
            results2 = root / "results_missing_ref"
            results2.mkdir()
            base_missing_train = dict(base_metrics)
            base_missing_train["datasets"] = {"train": {"file": "missing_train.csv", "rows": 10}}
            metrics_path.write_text(json.dumps(base_missing_train), encoding="utf-8")
            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results2), \
                 mock.patch.object(tm, "DATA_DIR", root / "empty_data"), \
                 mock.patch.object(tm, "TRAIN_DATASET", root / "empty_data" / "missing.csv"), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm.joblib, "load", side_effect=[strict_model, strict_vec]):
                tm.run_evaluate_only(eval_csv)

            test_dirs2 = list(results2.glob("test*"))
            self.assertEqual(len(test_dirs2), 1)
            out2 = json.loads((test_dirs2[0] / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(out2["experiment_2_unseen"]["status"], "unavailable")
            self.assertEqual(out2["headline"]["accuracy"], out2["experiment_2_full"]["accuracy"])

    def test_custom_train_writes_to_timestamped_results_dir_not_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            results = root / "results"
            artifacts.mkdir()
            results.mkdir()
            train_csv = _write_csv(
                root / "my_train.csv",
                [(f"normal {i}", 0) for i in range(6)] + [(f"' OR {i}={i}", 1) for i in range(6)],
            )
            eval_csv = _write_csv(
                root / "my_eval.csv",
                [("normal 0", 0), ("brand new normal", 0), ("' OR 9=9", 1)],
            )
            model_path = artifacts / "ML_model.pkl"
            vec_path = artifacts / "vectorizer.joblib"
            metrics_path = artifacts / "metrics.json"
            model_path.write_text("KEEP-MODEL", encoding="utf-8")
            vec_path.write_text("KEEP-VEC", encoding="utf-8")
            metrics_path.write_text("KEEP-METRICS", encoding="utf-8")

            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm, "build_vectorizer", side_effect=lambda **kw: _FakeVectorizer(**kw)):
                tm.run_training(train_csv, eval_csv, custom_train=True)

            # Main artifacts remain untouched
            self.assertEqual(model_path.read_text(encoding="utf-8"), "KEEP-MODEL")
            self.assertEqual(vec_path.read_text(encoding="utf-8"), "KEEP-VEC")
            self.assertEqual(metrics_path.read_text(encoding="utf-8"), "KEEP-METRICS")

            train_dirs = list(results.glob("train*"))
            self.assertEqual(len(train_dirs), 1)
            d = train_dirs[0]
            self.assertTrue((d / "ML_model.pkl").is_file())
            self.assertTrue((d / "vectorizer.joblib").is_file())
            m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(m["datasets"]["train"]["path"], str(train_csv))
            self.assertEqual(m["datasets"]["eval"]["path"], str(eval_csv))
            self.assertEqual(m["headline"]["f1"], m["experiment_2_unseen"]["f1"])

    def test_quick_test_single_fold_resilience_and_no_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            train_csv = _write_csv(
                root / "qt_train.csv",
                [(f"normal {i}", 0) for i in range(10)] + [(f"' OR {i}={i}", 1) for i in range(10)],
            )
            cfg_path = root / "exp.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "split": {"n_splits": 5, "fold": 1, "shuffle": True, "random_state": 42},
                        "classifier": {
                            "params": {
                                "C": [1.0, 4.0],
                                "solver": ["liblinear"],
                                "penalty": ["l2", "elasticnet"],
                            }
                        },
                        "features": {"word": {"enabled": [True]}},
                        "evaluation": {
                            "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"],
                            "primary_metric": "f1",
                        },
                    }
                ),
                encoding="utf-8",
            )

            created_vecs: list[_FakeVectorizer] = []

            def _make_vec(**kwargs):
                v = _FakeVectorizer(**kwargs)
                created_vecs.append(v)
                return v

            with mock.patch.object(qt, "RESULTS_DIR", results), \
                 mock.patch.object(qt, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(qt, "build_vectorizer", side_effect=_make_vec):
                qt.run_quick_test(cfg_path)

            qt_dirs = list(results.glob("qt*"))
            self.assertEqual(len(qt_dirs), 1)
            qdir = qt_dirs[0]
            self.assertTrue((qdir / "config.json").is_file())
            self.assertTrue((qdir / "results.csv").is_file())
            self.assertTrue((qdir / "metrics.json").is_file())
            # No experimental model/vectorizer files saved
            self.assertEqual(list(qdir.glob("*.pkl")), [])
            self.assertEqual(list(qdir.glob("*.joblib")), [])

            summary = json.loads((qdir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["summary"]["total_trials"], 4)
            self.assertEqual(summary["summary"]["succeeded"], 2)
            self.assertEqual(summary["summary"]["failed"], 2)
            self.assertEqual(summary["split"]["fold"], 1)
            self.assertIsNotNone(summary["best_trial"])

            # Verify vectorizer fitted only once across models sharing the same feature config (16 rows, not 20)
            self.assertEqual(len(created_vecs), 1)
            for v in created_vecs:
                self.assertEqual(len(v.fit_calls), 1)
                self.assertEqual(len(v.fit_calls[0]), 16)
                self.assertEqual(len(v.transform_calls[0]), 4)

            with (qdir / "results.csv").open(encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 4)
            statuses = [r["status"] for r in csv_rows]
            self.assertEqual(statuses.count("ok"), 2)
            self.assertEqual(statuses.count("invalid"), 2)

    def test_quick_test_full_cv_computes_mean_and_std(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            train_csv = _write_csv(
                root / "cv_train.csv",
                [(f"normal {i}", 0) for i in range(10)] + [(f"' OR {i}={i}", 1) for i in range(10)],
            )
            cfg_path = root / "cv.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "split": {"n_splits": 5, "fold": "all", "shuffle": True, "random_state": 42},
                        "classifier": {"params": {"C": [2.0], "solver": ["liblinear"]}},
                        "evaluation": {
                            "metrics": ["accuracy", "precision", "recall", "f1"],
                            "primary_metric": "f1",
                            "threshold": [0.35, 0.5],
                        },
                    }
                ),
                encoding="utf-8",
            )

            created_vecs: list[_FakeVectorizer] = []

            def _make_vec(**kwargs):
                v = _FakeVectorizer(**kwargs)
                created_vecs.append(v)
                return v

            with mock.patch.object(qt, "RESULTS_DIR", results), \
                 mock.patch.object(qt, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(qt, "build_vectorizer", side_effect=_make_vec):
                qt.run_quick_test(cfg_path)

            qdir = next(results.glob("qt*"))
            summary = json.loads((qdir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["split"]["fold"], "all")
            self.assertEqual(summary["split"]["folds_evaluated"], 5)
            self.assertEqual(summary["summary"]["total_trials"], 2)
            self.assertEqual(summary["summary"]["succeeded"], 2)
            self.assertIn("metrics_std", summary["best_trial"])
            self.assertIn("f1", summary["best_trial"]["metrics_std"])
            # fit_cache reuses the 5 fitted folds across both thresholds [0.35, 0.5]
            self.assertEqual(len(created_vecs), 5)

            with (qdir / "results.csv").open(encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual([float(r["eval_threshold"]) for r in csv_rows], [0.35, 0.5])
            for metric in ("accuracy_std", "precision_std", "recall_std", "f1_std"):
                self.assertIn(metric, csv_rows[0])
                self.assertNotEqual(csv_rows[0][metric], "")

    def test_normal_training_with_config_single_and_multi_value(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            train_csv = _write_csv(
                root / "train.csv",
                [(f"normal {i}", 0) for i in range(6)] + [(f"' OR {i}={i}", 1) for i in range(6)],
            )
            eval_csv = _write_csv(
                root / "eval.csv",
                [("normal 0", 0), ("unseen normal", 0), ("' OR 9=9", 1)],
            )
            model_path = artifacts / "ML_model.pkl"
            vec_path = artifacts / "vectorizer.joblib"
            metrics_path = artifacts / "metrics.json"

            single_cfg = root / "single.json"
            single_cfg.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "classifier": {"params": {"C": 2.5, "solver": "liblinear"}},
                        "evaluation": {"threshold": 0.35},
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm, "build_vectorizer", side_effect=lambda **kw: _FakeVectorizer(**kw)):
                tm.run_training(train_csv, eval_csv, config_path=single_cfg)

            self.assertTrue(model_path.is_file())
            self.assertTrue(vec_path.is_file())
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(m["threshold"], 0.35)
            self.assertEqual(m["model_params"]["C"], 2.5)

            multi_cfg = root / "multi.json"
            multi_cfg.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "classifier": {"params": {"C": [1.0, 4.0]}},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                tm.run_training(train_csv, eval_csv, config_path=multi_cfg)

    def test_query_groups_normalizes_operator_spacing(self):
        cases = [
            ("1=1", "1 = 1"),
            ("1!=2", "1 != 2"),
            ("1<=2", "1 <= 2"),
            ("1;--", "1 ; --"),
            ("SLEEP(5)", "sleep ( 5 )"),
            ("a/*x*/b", "a /* x */ b"),
            ("  ' OR  1=1--  ", "' or 1 = 1 --"),
        ]
        for a, b in cases:
            with self.subTest(a=a, b=b):
                res = list(tm.query_groups(_FakeSeries([a, b])))
                self.assertEqual(res[0], res[1])

    def test_validation_config_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cases = {
                "val_not_object": json.dumps({"validation": True}),
                "val_unknown_key": json.dumps({"validation": {"enabled": False, "foo": 1}}),
                "val_enabled_not_bool": json.dumps({"validation": {"enabled": "yes"}}),
                "val_unseen_not_bool": json.dumps({"validation": {"unseen_only": 1}}),
                "val_enabled_missing_path": json.dumps({"validation": {"enabled": True, "path": None}}),
                "val_enabled_empty_path": json.dumps({"validation": {"enabled": True, "path": "   "}}),
                "val_bad_path_type": json.dumps({"validation": {"enabled": False, "path": 123}}),
                "val_bad_primary_metric": json.dumps(
                    {
                        "evaluation": {"metrics": ["accuracy", "f1"], "primary_metric": "f1"},
                        "validation": {"primary_metric": "roc_auc"},
                    }
                ),
                "val_thr_zero": json.dumps({"validation": {"threshold": 0}}),
                "val_thr_gt_one": json.dumps({"validation": {"threshold": [0.4, 1.2]}}),
                "val_thr_empty": json.dumps({"validation": {"threshold": []}}),
                "val_thr_str": json.dumps({"validation": {"threshold": "0.5"}}),
            }
            for name, content in bad_cases.items():
                p = Path(tmp) / f"{name}.json"
                p.write_text(content, encoding="utf-8")
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        qt.load_and_validate_quick_test_config(p)

    def test_quick_test_independent_validation_with_cache_and_unseen_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            train_csv = _write_csv(
                root / "train.csv",
                [(f"normal {i}", 0) for i in range(10)] + [(f"' OR {i}={i}", 1) for i in range(10)],
            )
            val_csv = _write_csv(
                root / "val.csv",
                [
                    ("normal 0", 0),            # exact overlap -> excluded
                    ("' OR 1 = 1", 1),          # operator-spacing overlap with ' OR 1=1 -> excluded
                    ("brand new benign", 0),    # unseen benign
                    ("' UNION SELECT 99", 1),   # unseen attack
                ],
            )
            cfg_path = root / "val_exp.json"
            cfg_path.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "split": {"n_splits": 5, "fold": 0, "shuffle": True, "random_state": 42},
                        "classifier": {"params": {"C": [1.0], "solver": ["liblinear"]}},
                        "evaluation": {
                            "metrics": ["accuracy", "precision", "recall", "f1"],
                            "primary_metric": "f1",
                            "threshold": [0.5],
                        },
                        "validation": {
                            "enabled": True,
                            "path": str(val_csv),
                            "unseen_only": True,
                            "primary_metric": "recall",
                            "threshold": [0.35, 0.5],
                        },
                    }
                ),
                encoding="utf-8",
            )

            created_vecs: list[_FakeVectorizer] = []

            def _make_vec(**kwargs):
                v = _FakeVectorizer(**kwargs)
                created_vecs.append(v)
                return v

            with mock.patch.object(qt, "RESULTS_DIR", results), \
                 mock.patch.object(qt, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(qt, "build_vectorizer", side_effect=_make_vec):
                qt.run_quick_test(cfg_path)

            qdir = next(results.glob("qt*"))
            summary = json.loads((qdir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["summary"]["total_trials"], 2)
            self.assertEqual(summary["summary"]["succeeded"], 2)
            self.assertTrue(summary["validation"]["enabled"])
            self.assertEqual(summary["validation"]["total_rows"], 4)
            self.assertEqual(summary["validation"]["evaluated_rows"], 2)
            self.assertTrue(summary["validation"]["unseen_only"])
            self.assertEqual(summary["validation"]["primary_metric"], "recall")
            self.assertEqual(summary["validation"]["thresholds"], [0.35, 0.5])

            best = summary["best_trial"]
            self.assertIsNotNone(best)
            self.assertEqual(best["ranked_on"], "validation")
            self.assertEqual(best["primary_metric"], "recall")
            self.assertEqual(best["params"]["validation"]["threshold"], 0.35)
            self.assertEqual(best["validation_metrics"]["samples"], 2)

            # fit_cache: only 1 CV vectorizer fit + 1 full-train vectorizer fit across 2 thresholds
            self.assertEqual(len(created_vecs), 2)
            self.assertEqual(len(created_vecs[0].fit_calls[0]), 16)
            self.assertEqual(len(created_vecs[1].fit_calls[0]), 20)
            self.assertEqual(len(created_vecs[1].transform_calls[0]), 2)

            with (qdir / "results.csv").open(encoding="utf-8") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual([float(r["val_threshold"]) for r in csv_rows], [0.35, 0.5])
            for col in ("val_samples", "val_accuracy", "val_precision", "val_recall", "val_f1", "val_tn", "val_fp", "val_fn", "val_tp"):
                self.assertIn(col, csv_rows[0])
            self.assertEqual(int(csv_rows[0]["val_samples"]), 2)

            # All validation rows overlapping train -> ValueError when unseen_only is true
            overlap_csv = _write_csv(root / "val_overlap.csv", [("NORMAL 0", 0), ("' or 1 = 1", 1)])
            overlap_cfg = root / "val_overlap.json"
            overlap_cfg.write_text(
                json.dumps(
                    {
                        "dataset": {"train_path": str(train_csv)},
                        "validation": {"enabled": True, "path": str(overlap_csv), "unseen_only": True},
                    }
                ),
                encoding="utf-8",
            )
            results2 = root / "results_overlap"
            results2.mkdir()
            with mock.patch.object(qt, "RESULTS_DIR", results2), \
                 mock.patch.object(qt, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(qt, "build_vectorizer", side_effect=_make_vec):
                with self.assertRaises(ValueError):
                    qt.run_quick_test(overlap_cfg)

    def test_char_sublinear_tf_and_validation(self):
        self.assertIn("char_wb-tfidf 3-5 gram", prep.describe_vectorizer(char_config={"sublinear_tf": True}))
        self.assertIn("word-tfidf 1-2 gram", prep.describe_vectorizer(word_config={"sublinear_tf": True}))
        self.assertNotIn("tfidf", prep.describe_vectorizer())

        if _USING_STUBS:
            tf_mod = sys.modules["sklearn.feature_extraction.text"]
            with mock.patch.object(prep, "TfidfVectorizer", wraps=tf_mod.TfidfVectorizer) as tfidf_mock, \
                 mock.patch.object(prep, "CountVectorizer", wraps=tf_mod.CountVectorizer) as count_mock:
                prep.build_vectorizer(word_config={"sublinear_tf": True}, char_config={"sublinear_tf": True})
                self.assertEqual(tfidf_mock.call_count, 2)
                self.assertEqual(count_mock.call_count, 0)
                for call in tfidf_mock.call_args_list:
                    self.assertTrue(call.kwargs["sublinear_tf"])

            with mock.patch.object(prep, "TfidfVectorizer", wraps=tf_mod.TfidfVectorizer) as tfidf_mock, \
                 mock.patch.object(prep, "CountVectorizer", wraps=tf_mod.CountVectorizer) as count_mock:
                prep.build_vectorizer()
                self.assertEqual(tfidf_mock.call_count, 0)
                self.assertEqual(count_mock.call_count, 2)

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_char_tf.json"
            bad.write_text(json.dumps({"features": {"char": {"sublinear_tf": "yes"}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                qt.load_and_validate_quick_test_config(bad)

    def test_evaluate_only_reads_threshold_and_operator_spacing_unseen(self):
        class _MidProbNoFitClassifier(_StrictNoFitClassifier):
            def predict(self, X):
                raise AssertionError("run_evaluate_only should use predict_proba + threshold, not model.predict!")

            def predict_proba(self, X):
                # Borderline score 0.40 for "'" queries: >= 0.35 -> 1, < 0.50 -> 0
                return _FakeArray([[0.60, 0.40] if row[0] > 0 else [0.95, 0.05] for row in X])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            results = root / "results"
            artifacts.mkdir()
            results.mkdir()

            train_csv = _write_csv(root / "train.csv", [("normal one", 0), ("' OR 1=1", 1)] * 5)
            eval_csv = _write_csv(
                root / "eval.csv",
                [
                    ("' OR 1 = 1", 1),          # operator-spacing overlap -> excluded from unseen
                    ("new benign", 0),          # unseen benign
                    ("' UNION SELECT 2", 1),    # unseen attack (score 0.40 >= 0.35 -> TP)
                ],
            )
            model_path = artifacts / "ML_model.pkl"
            vec_path = artifacts / "vectorizer.joblib"
            metrics_path = artifacts / "metrics.json"
            model_path.write_text("m", encoding="utf-8")
            vec_path.write_text("v", encoding="utf-8")
            metrics_path.write_text(
                json.dumps(
                    {
                        "generated_at": "2026-01-01T00:00:00Z",
                        "sklearn_version": "1.8.0",
                        "model": "LogisticRegression",
                        "threshold": 0.35,
                        "datasets": {"train": {"file": "train.csv", "path": str(train_csv), "rows": 10}},
                        "experiment_1": {"accuracy": 99.0},
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm.joblib, "load", side_effect=[_MidProbNoFitClassifier(), _StrictNoFitVectorizer()]):
                tm.run_evaluate_only(eval_csv)

            out_metrics = json.loads((next(results.glob("test*")) / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(out_metrics["threshold"], 0.35)
            self.assertEqual(out_metrics["experiment_2_full"]["samples"], 3)
            self.assertEqual(out_metrics["experiment_2_unseen"]["samples"], 2)
            self.assertEqual(out_metrics["experiment_2_unseen"]["confusion_matrix"]["tp"], 1)
            self.assertEqual(out_metrics["experiment_2_unseen"]["confusion_matrix"]["fn"], 0)
            self.assertIn("operator-spacing", out_metrics["datasets"]["overlap_note"])

    def test_backend_detection_threshold_from_metrics(self):
        det = importlib.import_module("backend.detection")
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = Path(tmp) / "metrics.json"
            with mock.patch.object(det, "METRICS_PATH", metrics_path), \
                 mock.patch.object(det, "_attack_scores", return_value=[0.40]):
                # Missing metrics.json -> fallback 0.5 -> 0.40 is Normal
                det.reload_threshold()
                self.assertEqual(det.get_threshold(), 0.5)
                res_default = det.detect("test")
                self.assertEqual(res_default["prediction"], 0)
                self.assertEqual(res_default["verdict"], "Normal")

                # metrics.json sets threshold 0.35 -> 0.40 is Suspicious
                metrics_path.write_text(json.dumps({"threshold": 0.35}), encoding="utf-8")
                det.reload_threshold()
                self.assertEqual(det.get_threshold(), 0.35)
                res_custom = det.detect("test")
                self.assertEqual(res_custom["prediction"], 1)
                self.assertEqual(res_custom["verdict"], "Suspicious")

                # Invalid threshold falls back to 0.5
                metrics_path.write_text(json.dumps({"threshold": 1.5}), encoding="utf-8")
                det.reload_threshold()
                self.assertEqual(det.get_threshold(), 0.5)
            det.reload_threshold()

    def test_quick_test_progress_bar_and_duration(self):
        import io

        self.assertEqual(qt._format_duration(None), "--:--")
        self.assertEqual(qt._format_duration(12.4), "12s")
        self.assertEqual(qt._format_duration(135), "2m 15s")
        self.assertEqual(qt._format_duration(3720), "1h 02m")

        buf = io.StringIO()
        buf.isatty = lambda: True  # type: ignore[method-assign]
        with mock.patch.object(sys, "stdout", buf):
            tracker = qt._ProgressTracker(total_trials=2, total_models=1, width=10)
            tracker.start_trials()
            tracker.set_stage("trial 1/2: fitting fold 1/1 (model 1/1)")
            tracker.models_fitted = 1
            tracker.complete_trial("ok", "  [1/2] OK")
            tracker.set_stage("trial 2/2: scoring cached model (thr=0.5)")
            tracker.complete_trial("ok", "  [2/2] OK [cached]")
            tracker.finish()
        out = buf.getvalue()
        self.assertIn("fitting fold 1/1", out)
        self.assertIn("50% (1/2)", out)
        self.assertIn("models=1/1", out)
        self.assertIn("█", out)

    def test_normalize_sql_query_rules(self):
        # Single-pass URL percent-decoding without turning '+' into space
        self.assertEqual(prep.normalize_sql_query("%27%20OR%201%3D1"), "' OR 1=1")
        self.assertEqual(prep.normalize_sql_query("a+b"), "a+b")
        # Split SQL keywords rejoined across closed block comments
        self.assertEqual(prep.normalize_sql_query("UnI/*Fk**/ON"), "UnION")
        self.assertEqual(prep.normalize_sql_query("wher/*" + ("x" * 600) + "*/e"), "where")
        # Non-keyword closed comments become a single space
        self.assertEqual(prep.normalize_sql_query("AND/**/1=1"), "AND 1=1")
        self.assertEqual(prep.normalize_sql_query("UNION/*x*/SELECT"), "UNION SELECT")
        # Line, hash, and unclosed block comments keep marker and strip trailing padding
        self.assertEqual(prep.normalize_sql_query("1-- trailing padding"), "1--")
        self.assertEqual(prep.normalize_sql_query("1# trailing padding"), "1#")
        self.assertEqual(prep.normalize_sql_query("1/* unclosed padding"), "1/*")
        # Comment-only non-empty input preserves placeholder
        self.assertEqual(prep.normalize_sql_query("/*only*/"), "/* */")
        # Control and non-breaking whitespace normalized and collapsed
        self.assertEqual(prep.normalize_sql_query("a\x0b\x0c\xa0\t\n  b"), "a b")

    def test_generate_sliding_windows_coverage(self):
        self.assertEqual(prep.generate_sliding_windows("short", 200, 100), ["short"])
        exact = "a" * 200
        self.assertEqual(prep.generate_sliding_windows(exact, 200, 100), [exact])
        w400 = prep.generate_sliding_windows("x" * 400, 200, 100)
        self.assertEqual(len(w400), 3)
        self.assertTrue(all(len(w) == 200 for w in w400))

        tail_attack = " ' OR 1=1 --"
        padded = ("benign " * 80) + tail_attack
        wins = prep.generate_sliding_windows(padded, 200, 100)
        self.assertTrue(wins[-1].endswith(tail_attack))
        self.assertEqual(len(wins[-1]), 200)

        w250 = prep.generate_sliding_windows("".join(str(i % 10) for i in range(250)), 200, 100)
        self.assertEqual(len(w250), 2)
        self.assertEqual(w250[0], "".join(str(i % 10) for i in range(200)))
        self.assertEqual(w250[1], "".join(str(i % 10) for i in range(50, 250)))

        with self.assertRaises(ValueError):
            prep.generate_sliding_windows("abc", 0, 10)
        with self.assertRaises(ValueError):
            prep.generate_sliding_windows("abc", 20, 0)

    def test_sliding_window_max_pooling_and_config_persistence(self):
        class _TailVec(_StrictNoFitVectorizer):
            def transform(self, queries):
                qs = list(queries)
                self.transform_calls.append(qs)
                return _FakeMatrix(
                    [[1.0 if "UNION SELECT" in q.upper() else 0.0, float(len(q))] for q in qs]
                )

        class _TailClf(_StrictNoFitClassifier):
            def predict(self, X):
                raise AssertionError("Should use predict_proba + threshold")

            def predict_proba(self, X):
                # Simulates good-word dilution: long queries (>200 chars) score low (0.05),
                # while a <=200-char window containing the attack scores high (0.90).
                return _FakeArray(
                    [[0.10, 0.90] if (row[0] > 0 and row[1] <= 200) else [0.95, 0.05] for row in X]
                )

        v2_cfg_path = ROOT / "ml" / "config_final_v2_robust.json"
        single = qt.load_single_training_config(v2_cfg_path)
        self.assertTrue(single["preprocessing"]["normalize_sql"])
        self.assertEqual(
            single["inference"]["sliding_window"],
            {"enabled": True, "window_size": 200, "stride": 100},
        )
        self.assertEqual(single["threshold"], 0.35)

        det = importlib.import_module("backend.detection")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = root / "artifacts"
            results = root / "results"
            artifacts.mkdir()
            results.mkdir()
            train_csv = _write_csv(
                root / "train.csv",
                [(f"normal {i}", 0) for i in range(6)] + [(f"' OR {i}={i}", 1) for i in range(6)],
            )
            padded_attack = ("safe benign text " * 20) + "UnI/*Fk**/ON SELECT 1,2"
            eval_csv = _write_csv(
                root / "eval.csv",
                [("normal 0", 0), ("new benign text", 0), (padded_attack, 1)],
            )
            model_path = artifacts / "ML_model.pkl"
            vec_path = artifacts / "vectorizer.joblib"
            metrics_path = artifacts / "metrics.json"

            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results), \
                 mock.patch.object(qt, "_resolve_path", return_value=train_csv), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm, "build_vectorizer", side_effect=lambda **kw: _FakeVectorizer(**kw)):
                tm.run_training(train_csv, eval_csv, custom_train=False, config_path=v2_cfg_path)

            saved_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_metrics["threshold"], 0.35)
            self.assertEqual(saved_metrics["preprocessing"], {"normalize_sql": True})
            self.assertEqual(
                saved_metrics["inference"],
                {"sliding_window": {"enabled": True, "window_size": 200, "stride": 100}},
            )
            self.assertTrue(saved_metrics["features"]["vectorizer"].startswith("sql_norm -> "))

            # run_evaluate_only loads preprocessing & inference and catches the tail-padded attack
            with mock.patch.object(tm, "MODEL_PATH", model_path), \
                 mock.patch.object(tm, "VECTORIZER_PATH", vec_path), \
                 mock.patch.object(tm, "METRICS_PATH", metrics_path), \
                 mock.patch.object(tm, "RESULTS_DIR", results), \
                 mock.patch.object(tm, "load_dataset", side_effect=_fake_load_csv), \
                 mock.patch.object(tm.joblib, "load", side_effect=[_TailClf(), _TailVec()]):
                tm.run_evaluate_only(eval_csv)

            eval_out = json.loads((next(results.glob("test*")) / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(eval_out["preprocessing"], {"normalize_sql": True})
            self.assertEqual(eval_out["inference"]["sliding_window"]["enabled"], True)
            self.assertEqual(eval_out["experiment_2_unseen"]["confusion_matrix"]["tp"], 1)
            self.assertEqual(eval_out["experiment_2_unseen"]["confusion_matrix"]["fn"], 0)

            # backend.detection reads metrics.json and catches the obfuscated tail-padded attack
            with mock.patch.object(det, "METRICS_PATH", metrics_path), \
                 mock.patch.object(det, "_load", return_value=(_TailClf(), _TailVec())):
                det.reload_threshold()
                self.assertEqual(det.get_threshold(), 0.35)
                res = det.detect(padded_attack)
                self.assertEqual(res["prediction"], 1)
                self.assertEqual(res["verdict"], "Suspicious")
                self.assertEqual(res["confidence"], 0.9)
                self.assertEqual(res["attack_type"], "Union-based")
            det.reload_threshold()

            self.assertEqual(det.classify_attack_type("UnI/*Fk**/ON sElECT"), "Union-based")

    def test_preprocessing_and_inference_config_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_cases = {
                "prep_not_bool": json.dumps({"preprocessing": {"normalize_sql": "yes"}}),
                "prep_unknown_key": json.dumps({"preprocessing": {"unknown": True}}),
                "inf_not_object": json.dumps({"inference": True}),
                "inf_unknown_key": json.dumps({"inference": {"extra": 1}}),
                "sw_unknown_key": json.dumps({"inference": {"sliding_window": {"step": 50}}}),
                "sw_enabled_not_bool": json.dumps({"inference": {"sliding_window": {"enabled": "true"}}}),
                "sw_window_too_small": json.dumps({"inference": {"sliding_window": {"window_size": 10}}}),
                "sw_stride_zero": json.dumps({"inference": {"sliding_window": {"stride": 0}}}),
            }
            for name, content in bad_cases.items():
                p = Path(tmp) / f"{name}.json"
                p.write_text(content, encoding="utf-8")
                with self.subTest(case=name):
                    with self.assertRaises(ValueError):
                        qt.load_and_validate_quick_test_config(p)

            bad_stride_cfg = Path(tmp) / "bad_stride.json"
            bad_stride_cfg.write_text(
                json.dumps(
                    {
                        "inference": {
                            "sliding_window": {
                                "enabled": True,
                                "window_size": 100,
                                "stride": 150,
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                qt.load_single_training_config(bad_stride_cfg)

            base = qt.expand_quick_test_trials(qt.build_default_quick_test_config())[0]
            base["inference"] = {"sliding_window": {"enabled": True, "window_size": 100, "stride": 150}}
            self.assertIsNotNone(qt.validate_trial(base))


if __name__ == "__main__":
    unittest.main()