from __future__ import annotations

NUMERIC_FEATURES = [
    "acousticness",
    "danceability",
    "energy",
    "instrumentalness",
    "liveness",
    "loudness",
    "speechiness",
    "tempo",
    "valence",
]

DURATION_COL = "duration_ms"

# Tuned to avoid raw-tempo/loudness dominance in neighborhood retrieval.
NUMERIC_FEATURE_WEIGHTS = {
    "acousticness": 1.00,
    "danceability": 1.00,
    "energy": 1.00,
    "instrumentalness": 0.95,
    "liveness": 0.95,
    "loudness": 0.70,
    "speechiness": 0.95,
    "tempo": 0.55,
    "valence": 1.00,
    "duration_mins": 0.80,
}

CATEGORICAL_FEATURES = ["key"]  # 0..11
BINARY_FEATURES = ["mode", "explicit"]

META_COLS = ["id", "name", "artists", "year", "popularity", "release_date"]
