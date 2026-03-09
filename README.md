# Spotify ML Recommender

Content-based recommender system for Spotify tracks, built for dissertation experiments.
It uses `data/data.csv` audio features and supports:

- cosine similarity retrieval
- optional ANN acceleration (HNSW)
- MMR diversity reranking
- recommendation explanations
- UMAP/PCA map exploration
- offline evaluation + ablation (CLI)
- optional Spotify cover artwork in UI

## 1. Setup (Poetry)

```bash
poetry install
poetry run spotify-ml build-index
```

If code/model settings changed (feature weights, preprocessing), rebuild with:

```bash
poetry run spotify-ml build-index --force
```

Optional `.env` in project root (`.env.example` available):

```env
SPOTIFY_ML_DATA_PATH=./data/data.csv
SPOTIFY_ML_ARTIFACTS_DIR=./artifacts
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
SPOTIFY_API_TIMEOUT_SEC=5.0
```

Quick local commands (copy/paste):

```bash
# 1) install + build artifacts
poetry install
poetry run spotify-ml build-index --force

# 2) run app
poetry run streamlit run app.py
```

## 2. Run Streamlit App

```bash
poetry run streamlit run app.py
```

The app opens on `http://localhost:8501`.
In UI:
- `Recommend` tab: seed track + ranked recommendations
- `Music Map` tab: UMAP/PCA embedding view
- build UMAP from sidebar (`System -> Maintenance -> Build UMAP`)

## 3. CLI Usage

Build or refresh artifacts:

```bash
poetry run spotify-ml build-index
poetry run spotify-ml build-index --force --no-umap
poetry run spotify-ml build-index --force --no-ann
```

Search tracks:

```bash
poetry run spotify-ml search "radiohead" --limit 10
poetry run spotify-ml search "karma" --scope track
poetry run spotify-ml search "radiohead" --scope artist
```

Recommend by id:

```bash
poetry run spotify-ml recommend --id 6habFhsOp2NvshLv26DqMb --k 10
```

Recommend by query (auto-resolve id from search results):

```bash
poetry run spotify-ml recommend --query "the weeknd" --pick 1 --k 12 --prefer-popular
poetry run spotify-ml recommend --query "radiohead" --query-scope artist --pick 2
```

Offline evaluation:

```bash
poetry run spotify-ml eval --n-queries 300 --k 10
poetry run spotify-ml eval --n-queries 300 --k 10 --with-implicit-ground-truth --year-window 3
poetry run spotify-ml ablation --n-queries 300 --k 10
poetry run spotify-ml baselines --n-queries 300 --k 10 --year-window 3
```

Run automated checks:

```bash
poetry run python -m unittest discover -s tests -p "test_*.py"
```

## 4. Docker Compose

Recommended Docker workflows:

```bash
# first run
docker compose run --rm build-index
docker compose up -d --build app

# rebuild artifacts
docker compose run --rm build-index --force

# rebuild artifacts without UMAP
docker compose run --rm build-index --force --no-umap

# after code changes (refresh container code)
docker compose up -d --build --force-recreate app

# full reset if UI seems old/stuck
docker compose down --remove-orphans
docker compose up -d --build --force-recreate app
```

For album artwork in Docker UI, define Spotify API env vars in `.env` (same folder as `docker-compose.yml`):

```env
SPOTIFY_CLIENT_ID=your_client_id
SPOTIFY_CLIENT_SECRET=your_client_secret
SPOTIFY_API_TIMEOUT_SEC=5.0
```

Services available in `docker-compose.yml`:
- `app` -> Streamlit UI
- `build-index` -> artifact generation
- `ablation` -> offline variant comparison

Notes:
- After code changes, use `docker compose up -d --build --force-recreate app` so the container includes latest code.
- `build-index` now accepts CLI flags directly (e.g. `--force`, `--no-umap`, `--no-ann`).
- Check app logs with: `docker compose logs -f app`

## 5. Dataset and Artifacts

- Dataset: `data/data.csv`
- Artifacts output: `artifacts/recommender/`
- Env vars:
  - `SPOTIFY_ML_DATA_PATH`
  - `SPOTIFY_ML_ARTIFACTS_DIR`
  - `SPOTIFY_CLIENT_ID` (optional, for album artwork in UI)
  - `SPOTIFY_CLIENT_SECRET` (optional, for album artwork in UI)
  - `SPOTIFY_API_TIMEOUT_SEC` (optional, default `5.0`)
