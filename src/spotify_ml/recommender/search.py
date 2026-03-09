from __future__ import annotations

import numpy as np
import pandas as pd


def normalize_text(value: str) -> str:
    s = str(value or "").lower()
    s = "".join(ch if ch.isalnum() or ch.isspace() else " " for ch in s)
    return " ".join(s.split())


def _ensure_search_columns(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta.copy()
    if "name_norm" not in out.columns:
        out["name_norm"] = out["name"].astype(str).map(normalize_text) if "name" in out.columns else ""
    if "artists_norm" not in out.columns:
        out["artists_norm"] = out["artists_str"].astype(str).map(normalize_text) if "artists_str" in out.columns else ""
    if "search_text" not in out.columns:
        out["search_text"] = (out["name_norm"] + " " + out["artists_norm"]).str.strip()
    return out


def search_tracks(
    meta: pd.DataFrame,
    query: str,
    limit: int = 40,
    scope: str = "both",
) -> pd.DataFrame:
    limit = max(1, int(limit))
    scope = str(scope).lower()
    if scope not in {"both", "track", "artist"}:
        scope = "both"

    m = _ensure_search_columns(meta)
    q = normalize_text(query)
    if not q:
        out = m.copy()
        if "popularity" in out.columns:
            out = out.sort_values("popularity", ascending=False)
        return out.head(limit)

    tokens = [t for t in q.split() if len(t) >= 2]
    if not tokens:
        tokens = [q]

    name = m["name_norm"].astype(str)
    artists = m["artists_norm"].astype(str)
    all_txt = m["search_text"].astype(str)

    if len(q) <= 2:
        short_mask = name.str.startswith(q, na=False) | artists.str.startswith(q, na=False)
        out = m.loc[short_mask].copy()
        if out.empty:
            return out
        if "popularity" in out.columns:
            out = out.sort_values("popularity", ascending=False)
        return out.head(limit)

    score = np.zeros(len(m), dtype=np.float32)
    mask = np.zeros(len(m), dtype=bool)
    all_tokens_in_name = np.logical_and.reduce(
        [name.str.contains(t, regex=False, na=False).to_numpy(dtype=bool) for t in tokens]
    )
    all_tokens_in_artist = np.logical_and.reduce(
        [artists.str.contains(t, regex=False, na=False).to_numpy(dtype=bool) for t in tokens]
    )
    all_tokens_in_all = np.logical_and.reduce(
        [all_txt.str.contains(t, regex=False, na=False).to_numpy(dtype=bool) for t in tokens]
    )

    if scope in {"both", "track"}:
        exact_name = name.eq(q)
        starts_name = name.str.startswith(q, na=False)
        phrase_name = name.str.contains(q, regex=False, na=False)
        score += exact_name.to_numpy(dtype=np.float32) * 120.0
        score += starts_name.to_numpy(dtype=np.float32) * 55.0
        score += phrase_name.to_numpy(dtype=np.float32) * 35.0
        for t in tokens:
            score += name.str.contains(t, regex=False, na=False).to_numpy(dtype=np.float32) * 8.0
        mask |= phrase_name.to_numpy(dtype=bool)
        mask |= all_tokens_in_name

    if scope in {"both", "artist"}:
        exact_artist = artists.eq(q)
        starts_artist = artists.str.startswith(q, na=False)
        phrase_artist = artists.str.contains(q, regex=False, na=False)
        score += exact_artist.to_numpy(dtype=np.float32) * 120.0
        score += starts_artist.to_numpy(dtype=np.float32) * 55.0
        score += phrase_artist.to_numpy(dtype=np.float32) * 35.0
        for t in tokens:
            score += artists.str.contains(t, regex=False, na=False).to_numpy(dtype=np.float32) * 8.0
        mask |= phrase_artist.to_numpy(dtype=bool)
        mask |= all_tokens_in_artist

    phrase_all = all_txt.str.contains(q, regex=False, na=False).to_numpy(dtype=bool)
    score += phrase_all.astype(np.float32) * 10.0
    mask |= phrase_all
    for t in tokens:
        tmask = all_txt.str.contains(t, regex=False, na=False).to_numpy(dtype=bool)
        score += tmask.astype(np.float32) * 3.0
        mask |= tmask

    min_score = 20.0 if len(q) >= 4 else 12.0
    mask &= score >= min_score

    # Keep results intuitive: for multi-token queries, require strong textual coverage.
    if len(tokens) >= 2:
        if scope == "track":
            mask &= all_tokens_in_name | name.str.contains(q, regex=False, na=False).to_numpy(dtype=bool)
        elif scope == "artist":
            mask &= all_tokens_in_artist | artists.str.contains(q, regex=False, na=False).to_numpy(dtype=bool)
        else:
            mask &= all_tokens_in_all | all_txt.str.contains(q, regex=False, na=False).to_numpy(dtype=bool)

    if not mask.any():
        return m.head(0).copy()

    out = m.loc[mask].copy()
    out["_score"] = score[mask]
    sort_cols = ["_score"]
    ascending = [False]
    if "popularity" in out.columns:
        sort_cols.append("popularity")
        ascending.append(False)
    out = out.sort_values(sort_cols, ascending=ascending)
    out = out.drop(columns=["_score"], errors="ignore")
    return out.head(limit)
