"""Train a candidate, evaluate a saved bundle, or explicitly activate a candidate."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import ACTIVE_BUNDLE, DATA_DIR, EVAL_DATASET, ML_DIR, RESULTS_DIR, TRAIN_DATASET
from ml.artifacts_store import ModelUnavailable, file_digest, load_bundle, save_bundle
from ml.datasets import SELECTION_DATASET, dataset_reference, exclude_seen, grouped_rows, query_groups
from ml.evaluation import score_metrics, timestamp_tag, utc_now_iso
from ml.experiment_config import load_single_training_config
from ml.inference import inference_config, predict_labels, preprocessing_config, read_threshold, score_queries
from ml.preprocess import build_vectorizer, describe_vectorizer, load_dataset, normalize_queries

DEFAULT_CONFIG = ML_DIR / "config_final_v2_robust.json"
METRICS = ["accuracy", "precision", "recall", "f1"]


def _fit(frame, vectorizer_options, params, settings):
    vectorizer = build_vectorizer(**vectorizer_options)
    queries = frame["Query"]
    if settings["preprocessing"]["normalize_sql"]:
        queries = normalize_queries(queries, version=settings["normalization_version"])
    features = vectorizer.fit_transform(queries)
    return LogisticRegression(**params).fit(features, frame["Label"]), vectorizer


def _score_rows(frame, model, vectorizer, settings):
    scores = []
    normalize = preprocessing_config(settings.get("preprocessing"))["normalize_sql"]
    windows = inference_config(settings.get("inference"))["sliding_window"]
    for start in range(0, len(frame), 4096):
        batch, _, _ = score_queries(
            model, vectorizer, frame["Query"].iloc[start:start + 4096],
            normalize_sql=normalize, sliding_window=windows,
            normalization_version=settings.get("normalization_version", 1),
        )
        scores.extend(batch)
    return pd.Series(scores, index=frame.index, dtype=float)


def _metrics(frame, scores, settings, requested):
    if frame.empty:
        return {"status": "unavailable", "reason": "no rows after filtering", "samples": 0}
    metrics = sorted(set(METRICS).union(requested or []))
    selected = scores.loc[frame.index]
    return score_metrics(
        frame["Label"], predict_labels(selected, None, read_threshold(settings)), selected, metrics,
    )


def _holdout(train, options, params, settings, split, requested):
    labels = train["Label"]
    groups = query_groups(train["Query"], normalization_version=settings["normalization_version"])
    kwargs = {key: split[key] for key in ("n_splits", "shuffle")}
    if split["shuffle"]:
        kwargs["random_state"] = split["random_state"]
    results = []
    for index, (fit, test) in enumerate(StratifiedGroupKFold(**kwargs).split(train, labels, groups)):
        if split["fold"] not in ("all", index):
            continue
        model, vectorizer = _fit(train.iloc[fit], options, params, settings)
        holdout = train.iloc[test]
        results.append(_metrics(holdout, _score_rows(holdout, model, vectorizer, settings), settings, requested))
    if len(results) == 1:
        return results[0]
    averaged = {
        metric: statistics.mean(values) if (
            values := [result[metric] for result in results if result.get(metric) is not None]
        ) else None
        for metric in set(METRICS).union(requested)
    }
    return {
        **averaged, "folds": len(results), "samples": sum(result["samples"] for result in results),
        "confusion_matrix": {
            label: sum(result["confusion_matrix"][label] for result in results)
            for label in ("tn", "fp", "fn", "tp")
        },
    }


def _evaluate(frame, model, vectorizer, settings, references, requested=None):
    scores = _score_rows(frame, model, vectorizer, settings)
    full = _metrics(frame, scores, settings, requested)
    version = settings.get("normalization_version", 1)
    unseen = exclude_seen(frame, references, normalization_version=version)
    rows = _metrics(unseen, scores, settings, requested)
    grouped, data_report = grouped_rows(unseen, normalization_version=version)
    unique = _metrics(grouped, scores, settings, requested)
    return full, rows, {**unique, "quality": data_report}


def run_training(train_path=None, eval_path=EVAL_DATASET, *, config_path=DEFAULT_CONFIG, selection_path=None):
    config = load_single_training_config(config_path)
    train_path = train_path or config["train_path"]
    selection_path = selection_path or config.get("selection_path") or SELECTION_DATASET
    raw_train = load_dataset(train_path)
    selection = load_dataset(selection_path)
    test = load_dataset(eval_path)
    threshold = config.get("val_threshold", config["threshold"])
    settings = {
        "threshold": threshold, "normalization_version": 2,
        "preprocessing": config["preprocessing"], "inference": config["inference"],
    }
    options = {f"{key}_config": config[key] for key in ("word", "char", "combination", "feature_selection")}
    params = config["classifier_params"]
    requested = config["metrics"]
    train, quality = grouped_rows(raw_train, normalization_version=settings["normalization_version"])
    holdout = _holdout(train, options, params, settings, config["split"], requested)
    model, vectorizer = _fit(train, options, params, settings)
    selection_clean = exclude_seen(selection, [raw_train], normalization_version=settings["normalization_version"])
    selection_grouped, selection_quality = grouped_rows(selection_clean, normalization_version=settings["normalization_version"])
    full, unseen, grouped = _evaluate(test, model, vectorizer, settings, [raw_train, selection], requested)
    metrics = {
        **settings, "generated_at": utc_now_iso(), "sklearn_version": sklearn_version,
        "model": type(model).__name__, "model_params": model.get_params(),
        "features": {
            "n_features": model.n_features_in_,
            "vectorizer": describe_vectorizer(
                word_config=options["word_config"], char_config=options["char_config"],
                feature_selection_config=options["feature_selection_config"],
                preprocessing_config=settings["preprocessing"],
            ),
        },
        "config": {**options, "split": config["split"], "metrics": requested},
        "datasets": {
            "train": {**dataset_reference(train_path, len(train)), "quality": quality},
            "selection": {**dataset_reference(selection_path, len(selection)), "quality": selection_quality},
            "eval": dataset_reference(eval_path, len(test)),
        },
        "evaluation_scope": "query-disjoint from training and selection datasets; group-weighted headline",
        "experiment_1": holdout,
        "validation": _metrics(
            selection_grouped, _score_rows(selection_grouped, model, vectorizer, settings), settings, requested,
        ),
        "experiment_2_full": full, "experiment_2_unseen": unseen, "experiment_2_grouped": grouped,
        "headline": {key: grouped[key] for key in METRICS} if "accuracy" in grouped else None,
    }
    output = RESULTS_DIR / f"train{timestamp_tag()}"
    save_bundle(output / "model.joblib", model, vectorizer, metrics)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Candidate saved: {output / 'model.joblib'}")
    return output


def _reference(explicit, metadata, default):
    recorded = metadata.get("path")
    hinted = [Path(recorded)] if recorded else []
    if metadata.get("file"):
        hinted.append(DATA_DIR / metadata["file"])
    paths = [explicit] if explicit else [*hinted, default]
    for path in paths:
        if path is not None and path.is_file():
            if metadata.get("sha256") and file_digest(path) != metadata["sha256"]:
                continue
            return path
    raise ValueError("reference dataset missing or different from the model's recorded digest")


def run_evaluate_only(eval_path, *, bundle_path=None, train_path=None, selection_path=None):
    bundle = load_bundle(bundle_path)
    settings = bundle.metrics
    datasets = settings.get("datasets", {})
    train_path = _reference(train_path, datasets.get("train", {}), TRAIN_DATASET)
    selection_path = _reference(selection_path, datasets.get("selection", {}), SELECTION_DATASET)
    train, selection, test = map(load_dataset, (train_path, selection_path, eval_path))
    full, unseen, grouped = _evaluate(test, bundle.model, bundle.vectorizer, settings, [train, selection])
    report = {
        "generated_at": utc_now_iso(), "threshold": read_threshold(settings),
        "normalization_version": settings.get("normalization_version", 1),
        "evaluated_model": settings.get("generated_at"),
        "datasets": {name: dataset_reference(path, len(frame)) for name, path, frame in (
            ("train", train_path, train), ("selection", selection_path, selection), ("eval", eval_path, test)
        )},
        "experiment_2_full": full, "experiment_2_unseen": unseen, "experiment_2_grouped": grouped,
        "headline": {key: grouped[key] for key in METRICS} if "accuracy" in grouped else None,
    }
    output = RESULTS_DIR / f"test{timestamp_tag()}" / "metrics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Evaluation saved: {output}")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--activate", type=Path, metavar="BUNDLE")
    parser.add_argument("--bundle", type=Path, help="candidate bundle to evaluate")
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--selection-dataset", type=Path)
    parser.add_argument("--eval-dataset", type=Path, default=EVAL_DATASET)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args(argv)
    if args.bundle and not args.evaluate_only:
        parser.error("--bundle requires --evaluate-only")
    if args.config and (args.evaluate_only or args.activate):
        parser.error("--config is only used during training")
    try:
        if args.activate:
            bundle = load_bundle(args.activate)
            save_bundle(ACTIVE_BUNDLE, bundle.model, bundle.vectorizer, bundle.metrics)
            print(f"Activated {args.activate}")
        elif args.evaluate_only:
            run_evaluate_only(
                args.eval_dataset, bundle_path=args.bundle, train_path=args.train_dataset,
                selection_path=args.selection_dataset,
            )
        else:
            run_training(args.train_dataset, args.eval_dataset, config_path=args.config or DEFAULT_CONFIG,
                         selection_path=args.selection_dataset)
    except (OSError, ValueError, ModelUnavailable) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
