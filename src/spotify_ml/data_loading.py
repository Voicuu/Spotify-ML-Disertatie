from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from spotify_ml.config import DATA_PATH


def load_and_clean_data(data_path: str | Path | None = None) -> pd.DataFrame:
    path = Path(data_path) if data_path else DATA_PATH
    df = pd.read_csv(path)
    df = df.drop(["explicit", "id", "mode", "release_date"], axis=1, errors="ignore")

    # Drop duplicates based on 'artists' and 'name'
    df = df.drop_duplicates(subset=["artists", "name"], keep="first")

    # Fill NaN values for numeric columns only
    numeric_cols = df.select_dtypes(include=np.number).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

    # Convert the string representation of lists into actual lists
    df["artists"] = df["artists"].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else x
    )

    return df
