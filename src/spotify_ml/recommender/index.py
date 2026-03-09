from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.decomposition import PCA

from spotify_ml.data_loading import load_and_clean_data
from spotify_ml.config import RECOMMENDER_DIR

from .features import build_preprocessor, fit_transform_vectors
from .schema import NUMERIC_FEATURES, NUMERIC_FEATURE_WEIGHTS
from .search import normalize_text


@dataclass
class RecommenderArtifacts:
    X: np.ndarray
    meta: pd.DataFrame
    id_to_idx: dict[str, int]
    preprocessor: object
    pca_2d: pd.DataFrame
    umap_2d: pd.DataFrame | None
    ann_path: Path | None


def _artists_to_str(val) -> str:
    if isinstance(val, (list, tuple, set, np.ndarray)):
        return ", ".join(map(str, val))
    if isinstance(val, str):
        raw = val.strip()
        if raw.startswith("[") and raw.endswith("]"):
            try:
                parsed = ast.literal_eval(raw)
                if isinstance(parsed, (list, tuple, set)):
                    return ", ".join(map(str, parsed))
            except Exception:
                pass
    return str(val)


def _build_search_text(meta: pd.DataFrame) -> pd.Series:
    name_col = meta["name_norm"].astype(str).fillna("") if "name_norm" in meta.columns else ""
    artists = meta["artists_norm"].astype(str).fillna("") if "artists_norm" in meta.columns else ""
    return (name_col + " " + artists).astype(str).str.strip()


def _prepare_meta(df: pd.DataFrame) -> pd.DataFrame:
    meta = df.copy()
    if "artists" in meta.columns:
        meta["artists_str"] = meta["artists"].apply(_artists_to_str).astype(str)
    else:
        meta["artists"] = [[] for _ in range(len(meta))]
        meta["artists_str"] = ""
    if "name" not in meta.columns:
        meta["name"] = ""
    meta["name_norm"] = meta["name"].astype(str).map(normalize_text)
    meta["artists_norm"] = meta["artists_str"].astype(str).map(normalize_text)
    meta["search_text"] = _build_search_text(meta)
    return meta


def _needs_meta_refresh(meta: pd.DataFrame) -> bool:
    needed_cols = {"artists_str", "search_text", "name_norm", "artists_norm"}
    if not needed_cols.issubset(meta.columns):
        return True
    if "artists_str" in meta.columns:
        s = meta["artists_str"].astype(str)
        if s.str.startswith("[").any():
            return True
    return False


def _load_build_info(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def artifacts_need_rebuild(dir_path: Path | None = None) -> tuple[bool, str]:
    dir_path = dir_path or RECOMMENDER_DIR
    required = [
        dir_path / "preprocessor.joblib",
        dir_path / "X.npy",
        dir_path / "meta.parquet",
        dir_path / "id_to_idx.json",
        dir_path / "pca_2d.parquet",
        dir_path / "build_info.json",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return True, f"missing files: {', '.join(missing)}"

    info = _load_build_info(dir_path / "build_info.json")
    artifact_version = int(info.get("artifacts_version", 0)) if info else 0
    if artifact_version < 3:
        return True, f"outdated version: {artifact_version} < 3"
    if info.get("numeric_feature_weights") != NUMERIC_FEATURE_WEIGHTS:
        return True, "feature weights changed"
    return False, ""


def build_index(
    data_path: str | Path | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    build_umap: bool = True,
    build_ann: bool = True,
) -> Path:
    """
    Build (and cache) all artifacts needed for fast recommendations.
    """
    out_dir = out_dir or RECOMMENDER_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_path = out_dir / "preprocessor.joblib"
    x_path = out_dir / "X.npy"
    meta_path = out_dir / "meta.parquet"
    map_path = out_dir / "id_to_idx.json"

    pca_path = out_dir / "pca_2d.parquet"
    umap_path = out_dir / "umap_2d.parquet"
    ann_path = out_dir / "hnsw_cosine.index"

    info_path = out_dir / "build_info.json"
    existing_info = _load_build_info(info_path)

    must_have = [pre_path, x_path, meta_path, map_path, pca_path, info_path]
    base_ready = all(p.exists() for p in must_have)
    same_weights = existing_info.get("numeric_feature_weights") == NUMERIC_FEATURE_WEIGHTS
    artifact_version = int(existing_info.get("artifacts_version", 0)) if existing_info else 0
    needs_base = force or not base_ready or not same_weights or artifact_version < 3
    needs_umap = bool(build_umap and (force or not umap_path.exists()))
    needs_ann = bool(build_ann and (force or not ann_path.exists()))

    if not any([needs_base, needs_umap, needs_ann]):
        return out_dir

    pca_var_ratio: list[float] = []
    if needs_base:
        df = load_and_clean_data(data_path)

        if "id" not in df.columns:
            raise ValueError("Dataset must contain 'id' column for recommender.")

        # Determinism + uniqueness by id
        df["id"] = df["id"].astype(str)
        df = df.drop_duplicates(subset=["id"], keep="first").reset_index(drop=True)

        # Build meta with search helpers
        meta = _prepare_meta(df)

        # Fit preprocessor + vectors
        pre = build_preprocessor()
        X = fit_transform_vectors(meta, pre)

        # id -> idx
        id_to_idx = {str(track_id): int(i) for i, track_id in enumerate(meta["id"].astype(str).tolist())}

        # PCA 2D
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X)
        pca_var_ratio = [float(x) for x in pca.explained_variance_ratio_]
        pca_2d = pd.DataFrame(
            {"id": meta["id"].astype(str), "x": coords[:, 0].astype(float), "y": coords[:, 1].astype(float)}
        )

        # Persist base artifacts
        joblib.dump(pre, pre_path)
        np.save(x_path, X)
        meta.to_parquet(meta_path, index=False)
        map_path.write_text(json.dumps(id_to_idx))
        pca_2d.to_parquet(pca_path, index=False)
    else:
        meta = pd.read_parquet(meta_path)
        if _needs_meta_refresh(meta):
            meta = _prepare_meta(meta)
            meta.to_parquet(meta_path, index=False)
        X = np.load(x_path)
        pca_var_ratio = [
            float(x) for x in existing_info.get("pca_explained_variance_ratio", [])
        ]

    # UMAP 2D (optional)
    if needs_umap:
        try:
            from umap import UMAP  # type: ignore

            umap = UMAP(
                n_components=2,
                n_neighbors=30,
                min_dist=0.10,
                metric="cosine",
                random_state=42,
            )
            u = umap.fit_transform(X)
            umap_2d = pd.DataFrame(
                {"id": meta["id"].astype(str), "x": u[:, 0].astype(float), "y": u[:, 1].astype(float)}
            )
            umap_2d.to_parquet(umap_path, index=False)
        except Exception:
            # Keep pipeline working even if umap isn't available.
            pass

    # ANN index (optional)
    if needs_ann:
        try:
            from .ann import build_hnsw_index

            build_hnsw_index(X, ann_path)
        except Exception:
            pass

    umap_done = umap_path.exists()
    ann_done = ann_path.exists()

    info_path.write_text(
        json.dumps(
            {
                "n_tracks": int(len(meta)),
                "vector_dim": int(X.shape[1]),
                "pca_explained_variance_ratio": pca_var_ratio,
                "features_used_numeric": NUMERIC_FEATURES + ["duration_mins"],
                "numeric_feature_weights": NUMERIC_FEATURE_WEIGHTS,
                "artifacts_version": 3,
                "umap_built": bool(umap_done),
                "ann_built": bool(ann_done),
            },
            indent=2,
        )
    )

    return out_dir


def load_index(dir_path: Path | None = None) -> RecommenderArtifacts:
    dir_path = dir_path or RECOMMENDER_DIR
    needs_rebuild, reason = artifacts_need_rebuild(dir_path)
    if needs_rebuild:
        raise RuntimeError(
            f"Recommender artifacts need rebuild ({reason}). "
            "Run: poetry run spotify-ml build-index --force"
        )

    pre = joblib.load(dir_path / "preprocessor.joblib")
    X = np.load(dir_path / "X.npy")
    meta = pd.read_parquet(dir_path / "meta.parquet")
    if _needs_meta_refresh(meta):
        meta = _prepare_meta(meta)
        meta.to_parquet(dir_path / "meta.parquet", index=False)

    id_to_idx_raw = json.loads((dir_path / "id_to_idx.json").read_text())
    id_to_idx = {str(k): int(v) for k, v in id_to_idx_raw.items()}
    pca_2d = pd.read_parquet(dir_path / "pca_2d.parquet")

    umap_path = dir_path / "umap_2d.parquet"
    umap_2d = pd.read_parquet(umap_path) if umap_path.exists() else None

    ann_path = dir_path / "hnsw_cosine.index"
    ann_path_val = ann_path if ann_path.exists() else None

    return RecommenderArtifacts(
        X=X,
        meta=meta,
        id_to_idx=id_to_idx,
        preprocessor=pre,
        pca_2d=pca_2d,
        umap_2d=umap_2d,
        ann_path=ann_path_val,
    )
