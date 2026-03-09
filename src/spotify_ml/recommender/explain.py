from __future__ import annotations

import pandas as pd # type: ignore

from .schema import NUMERIC_FEATURES


def explain_recommendation(
    query_row: pd.Series,
    rec_row: pd.Series,
    top_n: int = 3,
    feature_scales: dict[str, float] | None = None,
) -> list[str]:
    diffs = []
    scales = feature_scales or {}
    for f in NUMERIC_FEATURES:
        if f in query_row and f in rec_row and pd.notna(query_row[f]) and pd.notna(rec_row[f]):
            scale = float(scales.get(f, 1.0))
            delta = abs(float(query_row[f]) - float(rec_row[f])) / max(scale, 1e-9)
            diffs.append((f, delta))

    # Rank by normalized closeness and return only feature names for a cleaner UI.
    diffs.sort(key=lambda x: x[1])
    best = diffs[:top_n]
    return [f for f, _ in best]
