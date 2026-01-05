from __future__ import annotations

from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = Path(os.getenv("SPOTIFY_ML_DATA_PATH", PROJECT_ROOT / "data.csv"))
MODEL_DIR = Path(
    os.getenv("SPOTIFY_ML_MODEL_DIR", PROJECT_ROOT / "trained_models")
)
VISUALIZATION_DIR = Path(
    os.getenv("SPOTIFY_ML_VIS_DIR", PROJECT_ROOT / "visualizations")
)
