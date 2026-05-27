# src/spotify_ml/recommender/recommend.py

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .index import RecommenderArtifacts

logger = logging.getLogger(__name__)


@dataclass
class RecommendConfig:
    k: int = 10
    candidate_pool: int = 300
    exclude_same_artist: bool = True
    year_min: int | None = None
    year_max: int | None = None

    prefer_popular: bool = True
    popularity_weight: float = 0.15

    mmr_diversity: bool = True
    mmr_lambda: float = 0.82  # higher = more relevance, lower = more diversity

    use_ann: bool = True  # use ANN if available

    # Perceptual deduplication: collapse tracks with the same normalized
    # (name, artists) signature (e.g., remasters, live versions, deluxe re-releases).
    # Disabled by default to preserve historical evaluation numbers and to keep
    # the implicit ground-truth metrics (Hit Rate, nDCG) comparable across runs.
    # Enable explicitly when running in production / interactive mode.
    dedupe_by_name_artist: bool = False


def _sanitize_cfg(cfg: RecommendConfig, n_tracks: int) -> RecommendConfig:
    k = max(1, int(cfg.k))
    max_candidates = max(1, int(n_tracks) - 1)
    candidate_pool = min(max(k, int(cfg.candidate_pool)), max_candidates)

    year_min = cfg.year_min
    year_max = cfg.year_max
    if year_min is not None and year_max is not None and year_min > year_max:
        year_min, year_max = year_max, year_min

    return RecommendConfig(
        k=k,
        candidate_pool=candidate_pool,
        exclude_same_artist=bool(cfg.exclude_same_artist),
        year_min=year_min,
        year_max=year_max,
        prefer_popular=bool(cfg.prefer_popular),
        popularity_weight=float(np.clip(float(cfg.popularity_weight), 0.0, 1.0)),
        mmr_diversity=bool(cfg.mmr_diversity),
        mmr_lambda=float(np.clip(float(cfg.mmr_lambda), 0.05, 0.99)),
        use_ann=bool(cfg.use_ann),
    )


def _artist_set(artists_val) -> set[str]:
    if artists_val is None or (isinstance(artists_val, float) and np.isnan(artists_val)):
        return set()
    if isinstance(artists_val, (list, tuple, set, np.ndarray)):
        return {str(v) for v in artists_val}
    return {str(artists_val)}


# Suffixes commonly appended to track names that mark a different release
# of the same underlying song (remaster, live, deluxe, etc.). They are
# stripped before computing the deduplication signature so that
# "Bohemian Rhapsody" and "Bohemian Rhapsody - Remastered 2011" collapse
# into a single recommendation.
_DEDUPE_NOISE_TOKENS = (
    "remaster",
    "remastered",
    "remasterizat",
    "live",
    "acoustic",
    "deluxe",
    "edition",
    "version",
    "edit",
    "radio",
    "mix",
    "mono",
    "stereo",
    "anniversary",
    "bonus",
    "demo",
    "explicit",
)


def _normalize_track_name(name: str | None) -> str:
    """Normalize a track name for perceptual deduplication.

    Steps:
    - Unicode NFKD normalization + accent strip
    - Lowercase
    - Drop content inside () and []
    - Drop substrings after " - " that contain known noise tokens
    - Remove non-alphanumeric characters
    - Collapse whitespace
    """
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = str(name)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    # Trailing " - foo" segments that look like remaster/live/etc.
    parts = re.split(r"\s*-\s*", text)
    if len(parts) > 1:
        kept = [parts[0]]
        for seg in parts[1:]:
            if not any(tok in seg for tok in _DEDUPE_NOISE_TOKENS):
                kept.append(seg)
        text = " ".join(kept)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _normalize_artists(artists_val) -> tuple[str, ...]:
    """Return a stable, normalized signature of the artists list."""
    s = _artist_set(artists_val)
    norm = []
    for a in s:
        a_norm = unicodedata.normalize("NFKD", str(a))
        a_norm = "".join(ch for ch in a_norm if not unicodedata.combining(ch)).lower()
        a_norm = re.sub(r"[^a-z0-9]+", " ", a_norm).strip()
        if a_norm:
            norm.append(a_norm)
    return tuple(sorted(set(norm)))


def _dedupe_signature(meta_row: pd.Series) -> tuple[str, tuple[str, ...]]:
    """Build the (name, artists) signature used for perceptual deduplication."""
    return (
        _normalize_track_name(meta_row.get("name")),
        _normalize_artists(meta_row.get("artists")),
    )


def _passes_filters(meta_row: pd.Series, cfg: RecommendConfig, query_artists: set[str]) -> bool:
    if cfg.exclude_same_artist:
        cand_artists = _artist_set(meta_row.get("artists"))
        if cand_artists.intersection(query_artists):
            return False

    y = meta_row.get("year")
    if cfg.year_min is not None and pd.notna(y) and int(y) < cfg.year_min:
        return False
    if cfg.year_max is not None and pd.notna(y) and int(y) > cfg.year_max:
        return False

    return True


def _mmr_rerank(
    X: np.ndarray,
    candidate_idxs: np.ndarray,
    sims_to_query: np.ndarray,
    k: int,
    lamb: float,
) -> list[int]:
    """
    Maximal Marginal Relevance (MMR) rerank.
    """
    selected: list[int] = []
    candidates = candidate_idxs.tolist()
    cand_vecs = X[candidate_idxs]  # (C, d)
    pos = {idx: i for i, idx in enumerate(candidate_idxs.tolist())}

    while len(selected) < k and candidates:
        if not selected:
            i_best = int(np.argmax(sims_to_query))
            best_idx = int(candidate_idxs[i_best])
            selected.append(best_idx)
            candidates.remove(best_idx)
            continue

        sel_vecs = X[np.array(selected, dtype=int)]  # (S, d)

        best_idx = None
        best_score = -1e9

        for idx in candidates:
            i = pos[idx]
            rel = float(sims_to_query[i])
            div = float(np.max(sel_vecs @ cand_vecs[i]))  # similarity to selected
            score = lamb * rel - (1.0 - lamb) * div

            if score > best_score:
                best_score = score
                best_idx = idx

        selected.append(int(best_idx))
        candidates.remove(int(best_idx))

    return selected


def _get_candidates_bruteforce(art: RecommenderArtifacts, q_vec: np.ndarray, q_idx: int, C: int) -> np.ndarray:
    sims = art.X @ q_vec
    sims[q_idx] = -1.0
    cand_idxs = np.argpartition(-sims, C - 1)[:C]
    cand_idxs = cand_idxs[np.argsort(-sims[cand_idxs])]
    return cand_idxs


def _get_candidates_ann(art: RecommenderArtifacts, q_vec: np.ndarray, q_idx: int, C: int) -> np.ndarray:
    if art.ann_path is None:
        return np.array([], dtype=int)

    # lazy-load index
    from .ann import load_hnsw_index

    dim = int(art.X.shape[1])
    index = load_hnsw_index(art.ann_path, dim=dim, ef_search=max(150, C + 50))
    k_query = min(max(C + 20, C + 1), len(art.X))
    labels, _dist = index.knn_query(q_vec.reshape(1, -1), k=k_query)

    cand_idxs = labels[0].astype(int)
    cand_idxs = cand_idxs[cand_idxs != q_idx]
    return cand_idxs[:C]


def _merge_candidates(primary: np.ndarray, fallback: np.ndarray, limit: int) -> np.ndarray:
    seen: set[int] = set()
    merged: list[int] = []
    for arr in (primary, fallback):
        for idx in arr.astype(int).tolist():
            if idx in seen:
                continue
            seen.add(idx)
            merged.append(idx)
            if len(merged) >= limit:
                return np.array(merged, dtype=int)
    return np.array(merged, dtype=int)


def recommend_by_id(art: RecommenderArtifacts, track_id: str, cfg: RecommendConfig) -> pd.DataFrame:
    try:
        track_id = str(track_id)
        if track_id not in art.id_to_idx:
            logger.warning("Track id not found in index: %s", track_id)
            return pd.DataFrame()

        cfg = _sanitize_cfg(cfg, n_tracks=len(art.X))

        q_idx = int(art.id_to_idx[track_id])
        q_vec = art.X[q_idx]
        meta = art.meta

        query_artists = _artist_set(meta.iloc[q_idx].get("artists"))
        query_signature = _dedupe_signature(meta.iloc[q_idx])

        C = min(int(cfg.candidate_pool), len(art.X) - 1)
        if C <= 0:
            return pd.DataFrame()

        # Candidate retrieval (ANN if available + enabled)
        if cfg.use_ann and art.ann_path is not None:
            ann_idxs = _get_candidates_ann(art, q_vec, q_idx, C)
            brute_idxs = _get_candidates_bruteforce(art, q_vec, q_idx, C)
            cand_idxs = _merge_candidates(ann_idxs, brute_idxs, limit=C)
        else:
            cand_idxs = _get_candidates_bruteforce(art, q_vec, q_idx, C)

        if cand_idxs.size == 0:
            return pd.DataFrame()

        # Compute sims for those candidates
        sims = (art.X[cand_idxs] @ q_vec).astype(float)

        # Filter + (optional) perceptual deduplication
        # When enabled, the dedupe step collapses tracks that share the same
        # normalized (name, artists) signature with the query or with an
        # already-kept candidate. This removes remasters / live versions /
        # deluxe re-releases from the final pool before MMR runs.
        # Disabled by default — see RecommendConfig.dedupe_by_name_artist.
        filtered = []
        filtered_sims = []
        seen_signatures: set[tuple[str, tuple[str, ...]]] = set()
        if cfg.dedupe_by_name_artist and query_signature[0]:
            seen_signatures.add(query_signature)

        for idx, sim in zip(cand_idxs.tolist(), sims.tolist()):
            row = meta.iloc[int(idx)]
            if not _passes_filters(row, cfg, query_artists):
                continue
            if cfg.dedupe_by_name_artist:
                sig = _dedupe_signature(row)
                if sig[0] and sig in seen_signatures:
                    continue
                seen_signatures.add(sig)
            filtered.append(int(idx))
            filtered_sims.append(float(sim))
            if len(filtered) >= C:
                break

        if not filtered:
            return pd.DataFrame()

        filtered_idxs = np.array(filtered, dtype=int)
        filtered_sims = np.array(filtered_sims, dtype=float)
        k_eff = min(int(cfg.k), len(filtered_idxs))

        # Pick K
        if cfg.mmr_diversity:
            chosen = _mmr_rerank(
                X=art.X,
                candidate_idxs=filtered_idxs,
                sims_to_query=filtered_sims,
                k=k_eff,
                lamb=float(cfg.mmr_lambda),
            )
            chosen = np.array(chosen, dtype=int)
        else:
            chosen = filtered_idxs[:k_eff]

        # Output
        recs = meta.iloc[chosen].copy()
        if "artists_str" not in recs.columns and "artists" in recs.columns:
            recs["artists_str"] = recs["artists"].apply(
                lambda a: ", ".join(map(str, a)) if isinstance(a, (list, tuple, set)) else str(a)
            )
        # similarity vs query
        recs["similarity"] = (art.X[chosen] @ q_vec).astype(float)

        # Popularity rerank (light)
        if cfg.prefer_popular and "popularity" in recs.columns:
            pop = recs["popularity"].fillna(0).astype(float)
            pop_norm = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)
            recs["final_score"] = (1.0 - cfg.popularity_weight) * recs["similarity"] + cfg.popularity_weight * pop_norm
            recs = recs.sort_values("final_score", ascending=False)
        else:
            recs["final_score"] = recs["similarity"]

        cols = [
            c
            for c in ["id", "name", "artists_str", "artists", "year", "popularity", "similarity", "final_score"]
            if c in recs.columns
        ]
        return recs[cols].reset_index(drop=True)
    except Exception:
        logger.exception("Recommendation failed for track_id=%s", track_id)
        return pd.DataFrame()
