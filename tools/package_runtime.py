"""Package the built dashboard and trusted baseline model without training data."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runtime" / "sql-sniffer-runtime.zip")
    args = parser.parse_args()
    if not (ROOT / "frontend/dist/index.html").is_file():
        parser.error("run npm run build first")
    files = [
        ROOT / name for name in (
            ".env.example", "config.py", "backend/requirements.txt",
            "ml/inference.py", "ml/preprocess.py", "ml/artifacts_store.py",
            "ml/artifacts/ML_model.pkl", "ml/artifacts/vectorizer.joblib",
            "ml/artifacts/metrics.json", "ml/artifacts/manifest.json",
        )
    ]
    files += sorted((ROOT / "backend").glob("*.py"))
    files += sorted(path for path in (ROOT / "frontend/dist").rglob("*") if path.is_file())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, file.relative_to(ROOT))
    print(args.output)


if __name__ == "__main__":
    main()
