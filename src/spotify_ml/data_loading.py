from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from spotify_ml.config import DATA_PATH


def _parse_artists(value) -> list[str]:
    if isinstance(value, list):
        return [str(v) for v in value]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if not isinstance(value, str):
        return [str(value)]

    raw = value.strip()
    if not raw:
        return []

    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple, set)):
            return [str(v) for v in parsed]
        return [str(parsed)]
    except (ValueError, SyntaxError):
        # Fallback for non-Python formats such as "artist1, artist2"
        if "," in raw:
            return [part.strip() for part in raw.split(",") if part.strip()]
        return [raw]


def load_and_clean_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """
    Load dataset and apply *minimal* cleaning:
    - parse artists column into list
    - fill NaNs for numeric columns
    - leave deduplication decisions to the downstream pipeline (build_index)
    """
    path = Path(data_path) if data_path else DATA_PATH
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)

    if "artists" in df.columns:
        df["artists"] = df["artists"].apply(_parse_artists)
    else:
        df["artists"] = [[] for _ in range(len(df))]

    numeric_cols = df.select_dtypes(include=np.number).columns
    if len(numeric_cols) > 0:
        df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

    return df
