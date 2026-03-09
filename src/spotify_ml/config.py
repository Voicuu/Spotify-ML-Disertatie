from __future__ import annotations
from pathlib import Path
import os

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv_if_present() -> None:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_if_present()

DATA_PATH = Path(os.getenv("SPOTIFY_ML_DATA_PATH", PROJECT_ROOT / "data" / "data.csv"))
ARTIFACTS_DIR = Path(os.getenv("SPOTIFY_ML_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
RECOMMENDER_DIR = ARTIFACTS_DIR / "recommender"


def get_spotify_api_settings() -> tuple[str, str, float]:
    client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
    timeout = float(os.getenv("SPOTIFY_API_TIMEOUT_SEC", "5.0"))
    return client_id, client_secret, timeout
