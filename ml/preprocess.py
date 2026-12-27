from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import FeatureUnion, Pipeline

# Words/identifiers OR any single non-word, non-space character (', ", -, =, ;, (, )...).
SQL_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a {Query,Label} CSV robustly (datasets contain non-UTF-8 bytes)."""
    df = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
    # Normalise column names (datasets use 'Query','Label').
    cols = {c.lower().strip(): c for c in df.columns}
    qcol = cols.get("query", df.columns[0])
    lcol = cols.get("label", df.columns[-1])
    df = df[[qcol, lcol]].rename(columns={qcol: "Query", lcol: "Label"})
    df["Query"] = df["Query"].astype(str)
    df = df.dropna(subset=["Query", "Label"])
    df = df[df["Query"].str.strip() != ""]
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce")
    df = df.dropna(subset=["Label"])
    df["Label"] = df["Label"].astype(int)
    return df.reset_index(drop=True)


def build_vectorizer() -> Pipeline:
    """Construct the (unfitted) feature pipeline."""
    word_vec = CountVectorizer(
        lowercase=True,
        token_pattern=SQL_TOKEN_PATTERN,
        ngram_range=(1, 2),
        min_df=2,
        max_features=50_000,
    )
    char_vec = CountVectorizer(
        lowercase=True,
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=3,
        max_features=60_000,
    )
    features = FeatureUnion([("word", word_vec), ("char", char_vec)])
    selector = VarianceThreshold(threshold=0.0)
    return Pipeline([("features", features), ("variance", selector)])
