from __future__ import annotations

import numpy as np # type: ignore
import pandas as pd # type: ignore

from sklearn.compose import ColumnTransformer # type: ignore
from sklearn.pipeline import Pipeline # type: ignore
from sklearn.preprocessing import OneHotEncoder, StandardScaler, normalize, FunctionTransformer # type: ignore

from .schema import (
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    DURATION_COL,
    NUMERIC_FEATURE_WEIGHTS,
)

def _add_duration_mins(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["duration_mins"] = df[DURATION_COL] / 60000.0
    return df


def _apply_numeric_weights(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return X * weights


def _numeric_weight_vector(numeric_cols: list[str]) -> np.ndarray:
    return np.array([float(NUMERIC_FEATURE_WEIGHTS.get(col, 1.0)) for col in numeric_cols], dtype=np.float32)


def build_preprocessor() -> ColumnTransformer:
    numeric_cols = NUMERIC_FEATURES + ["duration_mins"]
    numeric_weights = _numeric_weight_vector(numeric_cols)

    numeric_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "weight",
                FunctionTransformer(
                    _apply_numeric_weights,
                    kw_args={"weights": numeric_weights},
                    validate=False,
                ),
            ),
        ]
    )
    cat_pipe = Pipeline(
        steps=[("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    )

    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return pre

def make_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    df2 = _add_duration_mins(df)

    needed = set(NUMERIC_FEATURES + ["duration_mins"] + CATEGORICAL_FEATURES + BINARY_FEATURES)
    missing = [c for c in needed if c not in df2.columns]
    if missing:
        raise ValueError(f"Missing required columns for recommender: {missing}")

    # păstrează ordinea deterministă (important pt reproducibilitate)
    cols = NUMERIC_FEATURES + ["duration_mins"] + CATEGORICAL_FEATURES + BINARY_FEATURES
    return df2[cols].copy()

def fit_transform_vectors(df: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    feat_df = make_feature_frame(df)
    X = preprocessor.fit_transform(feat_df)
    X = np.asarray(X, dtype=np.float32)
    X = normalize(X, norm="l2").astype(np.float32)  # cosine via dot-product
    return X

def transform_vectors(df: pd.DataFrame, preprocessor: ColumnTransformer) -> np.ndarray:
    feat_df = make_feature_frame(df)
    X = preprocessor.transform(feat_df)
    X = np.asarray(X, dtype=np.float32)
    X = normalize(X, norm="l2").astype(np.float32)
    return X
