from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from spotify_ml.config import (
    RECOMMENDER_DIR,
    get_spotify_api_settings,
)
from spotify_ml.recommender.explain import explain_recommendation
from spotify_ml.recommender.index import artifacts_need_rebuild, build_index, load_index
from spotify_ml.recommender.recommend import RecommendConfig, recommend_by_id
from spotify_ml.recommender.search import search_tracks
from spotify_ml.recommender.schema import NUMERIC_FEATURES
from spotify_ml.spotify_api import fetch_track_image_url


@st.cache_resource
def get_recommender_artifacts():
    # Keep startup fast: ensure base + ANN are available.
    build_index(force=False, build_umap=False, build_ann=True)
    return load_index()


def get_track_cover_url(
    track_id: str,
    track_name: str,
    artist_name: str,
    client_id: str,
    client_secret: str,
    timeout: float,
) -> str | None:
    cache = st.session_state.setdefault("_spotify_cover_cache", {})
    cache_key = f"{client_id}:{client_secret}:{track_id}:{track_name}:{artist_name}"
    if cache_key in cache:
        return cache[cache_key]
    url = fetch_track_image_url(
        track_id=track_id,
        track_name=track_name,
        artist_name=artist_name,
        client_id=client_id,
        client_secret=client_secret,
        timeout=timeout,
    )
    if url:
        cache[cache_key] = url
    return url


def _inject_css() -> None:
    st.markdown(
        """
<style>
    .stApp {
        background:
          radial-gradient(circle at 8% 8%, #e8f8ef 0%, transparent 25%),
          radial-gradient(circle at 92% 12%, #e8f1ff 0%, transparent 20%),
          #f7f9fc;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.6rem;
    }
    div[data-testid="stMetric"] {
        border: 1px solid #d8e5ee;
        border-radius: 12px;
        background: rgba(255, 255, 255, 0.85);
        padding: 0.45rem 0.9rem;
    }
</style>
""",
        unsafe_allow_html=True,
    )


def _feature_stats(meta: pd.DataFrame) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    stds: dict[str, float] = {}
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    for f in NUMERIC_FEATURES:
        if f not in meta.columns:
            continue
        s = pd.to_numeric(meta[f], errors="coerce").dropna()
        if s.empty:
            stds[f], mins[f], maxs[f] = 1.0, 0.0, 1.0
            continue
        std = float(s.std(ddof=0))
        stds[f] = std if std > 1e-9 else 1.0
        mins[f] = float(s.min())
        maxs[f] = float(s.max())
    return stds, mins, maxs


def _norm(v: float, vmin: float, vmax: float) -> float:
    return float((v - vmin) / max(vmax - vmin, 1e-9))


def _make_label(row: pd.Series) -> str:
    year = row.get("year")
    pop = row.get("popularity")
    year_s = str(int(year)) if pd.notna(year) else "?"
    pop_s = str(int(pop)) if pd.notna(pop) else "?"
    return f"{row.get('name', '')} - {row.get('artists_str', '')} ({year_s})"


def _style_to_cfg(style: str) -> dict:
    if style == "Diverse Discovery":
        return {"candidate_pool": 1400, "exclude_same_artist": True, "mmr_diversity": True, "mmr_lambda": 0.70, "prefer_popular": False, "popularity_weight": 0.00, "use_ann": True}
    if style == "Mainstream / Hits":
        return {"candidate_pool": 800, "exclude_same_artist": False, "mmr_diversity": False, "mmr_lambda": 0.82, "prefer_popular": True, "popularity_weight": 0.28, "use_ann": True}
    if style == "Deep Cut":
        return {"candidate_pool": 1800, "exclude_same_artist": True, "mmr_diversity": True, "mmr_lambda": 0.66, "prefer_popular": False, "popularity_weight": 0.00, "use_ann": True}
    if style == "Balanced":
        return {"candidate_pool": 900, "exclude_same_artist": True, "mmr_diversity": True, "mmr_lambda": 0.80, "prefer_popular": True, "popularity_weight": 0.10, "use_ann": True}
    return {}


def _style_description(style: str) -> str:
    if style == "Balanced":
        return "Good mix between relevance, diversity, and popularity."
    if style == "Diverse Discovery":
        return "Prioritizes variety and avoids recommendations that are too similar."
    if style == "Mainstream / Hits":
        return "Favorizes popular tracks that are easy to recognize."
    if style == "Deep Cut":
        return "Seeks out niche tracks with less mainstream appeal. May be less similar but more surprising to explore."
    if style == "Custom":
        return "Control complet asupra algoritmului."
    return ""


def _radar_plot_norm(query_row: pd.Series, rec_row: pd.Series, mins: dict[str, float], maxs: dict[str, float]) -> go.Figure:
    q_vals = []
    r_vals = []
    for f in NUMERIC_FEATURES:
        qv = float(query_row.get(f, 0.0))
        rv = float(rec_row.get(f, 0.0))
        q_vals.append(_norm(qv, mins.get(f, 0.0), maxs.get(f, 1.0)))
        r_vals.append(_norm(rv, mins.get(f, 0.0), maxs.get(f, 1.0)))

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(r=q_vals, theta=NUMERIC_FEATURES, fill="toself", name="Query"))
    fig.add_trace(go.Scatterpolar(r=r_vals, theta=NUMERIC_FEATURES, fill="toself", name="Top rec"))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        margin=dict(l=20, r=20, t=35, b=20),
    )
    return fig


def _scores_chart(recs: pd.DataFrame) -> go.Figure:
    view = recs.copy().head(12).reset_index(drop=True)
    rank = (view.index + 1).astype(str)
    name = view["name"].astype(str).str.slice(0, 24)
    artist = view.get("artists_str", "").astype(str).str.slice(0, 18)
    # Keep labels unique to avoid stacked bars when names repeat (e.g., same title multiple rows).
    view["label"] = rank + ". " + name + " - " + artist
    fig = px.bar(
        view,
        x="final_score",
        y="label",
        orientation="h",
        color="similarity",
        color_continuous_scale="Viridis",
    )
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10), yaxis_title=None, xaxis_title="Final Score")
    return fig


def _feature_profile(
    meta: pd.DataFrame,
    id_to_idx: dict[str, int],
    qid: str,
    recs: pd.DataFrame,
    stds: dict[str, float],
) -> pd.DataFrame:
    if recs.empty:
        return pd.DataFrame(columns=["feature", "mean_delta_norm", "match_score"])
    q_row = meta.iloc[id_to_idx[qid]]

    rows = []
    for f in NUMERIC_FEATURES:
        if f not in q_row:
            continue
        deltas: list[float] = []
        for rid in recs["id"].astype(str).head(10).tolist():
            idx = id_to_idx.get(rid)
            if idx is None:
                continue
            r = meta.iloc[idx]
            if pd.notna(q_row.get(f)) and pd.notna(r.get(f)):
                d = abs(float(q_row.get(f)) - float(r.get(f))) / max(stds.get(f, 1.0), 1e-9)
                deltas.append(float(d))
        if deltas:
            mean_d = float(pd.Series(deltas).mean())
            rows.append({"feature": f, "mean_delta_norm": mean_d, "match_score": 1.0 / (1.0 + mean_d)})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["feature", "mean_delta_norm", "match_score"])
    return out.sort_values("mean_delta_norm", ascending=True)


def _recs_with_reasons(
    meta: pd.DataFrame,
    id_to_idx: dict[str, int],
    qid: str,
    recs: pd.DataFrame,
    stds: dict[str, float],
) -> pd.DataFrame:
    if recs.empty:
        return recs
    q_row = meta.iloc[id_to_idx[qid]]
    enriched = recs.copy()
    reasons: list[str] = []
    for rid in enriched["id"].astype(str).tolist():
        idx = id_to_idx.get(rid)
        if idx is None:
            reasons.append("")
            continue
        reason = explain_recommendation(q_row, meta.iloc[idx], top_n=3, feature_scales=stds)
        reasons.append(", ".join(reason))
    enriched["reasons"] = reasons
    return enriched


def _refresh_with_build(build_umap: bool, force: bool, message: str) -> None:
    with st.spinner(message):
        build_index(force=force, build_umap=build_umap, build_ann=True)
    get_recommender_artifacts.clear()
    st.success("Done. Reloading artifacts...")
    st.rerun()


def _music_map(art, selected_id: str, recs: pd.DataFrame) -> None:
    st.caption("Orange = selected track, blue = recommendations, gray = rest of catalog.")
    options = ["PCA"]
    if art.umap_2d is not None:
        options.insert(0, "UMAP")
    projection = st.radio(
        "Projection",
        options,
        horizontal=True,
        help="UMAP separates local neighborhoods better; PCA is faster and deterministic.",
    )
    background_n = st.slider(
        "Background points",
        3000,
        30000,
        12000,
        step=1000,
        help="How many catalog points to draw for context.",
    )

    if projection == "UMAP" and art.umap_2d is not None:
        embed = art.umap_2d.copy()
        subtitle = "UMAP projection"
    else:
        embed = art.pca_2d.copy()
        subtitle = "PCA projection"
    st.caption(subtitle)

    plot_df = embed.merge(art.meta[["id", "name", "artists_str"]], on="id", how="left")
    bg = plot_df.sample(min(background_n, len(plot_df)), random_state=42).copy()
    bg["kind"] = "dataset"

    hi_ids = [selected_id]
    if not recs.empty:
        hi_ids.extend(recs["id"].astype(str).tolist())
    hi = plot_df[plot_df["id"].astype(str).isin(hi_ids)].copy()
    hi["kind"] = hi["id"].astype(str).map(lambda tid: "query" if tid == selected_id else "recommendation")

    viz = pd.concat([bg, hi], ignore_index=True)
    fig = px.scatter(
        viz,
        x="x",
        y="y",
        color="kind",
        hover_data=["name", "artists_str", "id"],
        color_discrete_map={"dataset": "#8da9bc", "query": "#ff6b35", "recommendation": "#2a70ff"},
        opacity=0.72,
    )
    fig.update_traces(marker=dict(size=6), selector=dict(mode="markers"))
    fig.update_layout(margin=dict(l=20, r=20, t=20, b=20))
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(layout="wide", page_title="Spotify Recommender", page_icon="🎧")
    _inject_css()

    st.title("Spotify Track Recommender")

    try:
        with st.spinner("Loading artifacts..."):
            art = get_recommender_artifacts()
    except Exception as exc:
        st.error(f"Could not load recommender artifacts: {exc}")
        if st.button("Force rebuild artifacts and retry"):
            _refresh_with_build(build_umap=False, force=True, message="Rebuilding artifacts...")
        return
    meta = art.meta
    stds, mins, maxs = _feature_stats(meta)

    needs_rebuild, rebuild_reason = artifacts_need_rebuild(RECOMMENDER_DIR)
    st.sidebar.header("1) Find A Track")
    st.sidebar.text_input("Track or artist", key="search_query", placeholder="radiohead / weeknd / chopin")
    scope_label = st.sidebar.selectbox(
        "Search in",
        ["Track + Artist", "Track only", "Artist only"],
        key="search_scope_label",
        help="Limit matching to track names, artist names, or both.",
    )
    with st.sidebar.expander("Search options", expanded=False):
        limit = st.slider("Results in dropdown", 10, 120, 25, step=5)
    scope_map = {"Track + Artist": "both", "Track only": "track", "Artist only": "artist"}
    search_scope = scope_map.get(scope_label, "both")
    hits = search_tracks(
        meta,
        st.session_state.get("search_query", ""),
        limit=limit,
        scope=search_scope,
    )

    if hits.empty:
        st.warning("No tracks found. Try another query.")
        return

    hits = hits.copy()
    hits["label"] = hits.apply(_make_label, axis=1)
    selected_i = st.sidebar.selectbox(
        "Choose seed track",
        options=list(range(len(hits))),
        format_func=lambda i: hits.iloc[int(i)]["label"],
    )
    selected_id = str(hits.iloc[int(selected_i)]["id"])
    selected_idx = art.id_to_idx.get(selected_id)
    if selected_idx is None:
        st.error("Selected track is missing from index. Rebuild artifacts and try again.")
        return
    selected_row = meta.iloc[int(selected_idx)]

    st.sidebar.header("2) Recommendation Style")
    st.sidebar.selectbox(
        "Style",
        ["Balanced", "Diverse Discovery", "Mainstream / Hits", "Deep Cut", "Custom"],
        key="style",
    )
    style = st.session_state["style"]
    st.sidebar.caption(_style_description(style))

    k = st.sidebar.slider(
        "Number of recommendations",
        5,
        40,
        12,
        step=1,
        help="How many tracks to return in the recommendation table.",
    )
    year_min, year_max = None, None
    with st.sidebar.expander("Advanced filters", expanded=False):
        year_filter = st.toggle("Filter by year", value=False)
        if year_filter and "year" in meta.columns and meta["year"].notna().any():
            min_year = int(meta["year"].min())
            max_year = int(meta["year"].max())
            year_min, year_max = st.slider("Year range", min_year, max_year, (min_year, max_year), step=1)

    if style == "Custom":
        with st.sidebar.expander("Custom controls", expanded=True):
            candidate_pool = st.slider("Candidate pool", 100, 7000, 900, step=50)
            exclude_same_artist = st.toggle("Exclude same artist", value=True)
            use_ann = st.toggle("Use ANN acceleration", value=True)
            mmr_diversity = st.toggle("Use MMR diversity", value=True)
            mmr_lambda = st.slider("MMR lambda", 0.50, 0.95, 0.80, step=0.01)
            prefer_popular = st.toggle("Prefer popular tracks", value=True)
            popularity_weight = st.slider("Popularity weight", 0.0, 0.5, 0.10, step=0.01)
    else:
        preset = _style_to_cfg(style)
        candidate_pool = int(preset["candidate_pool"])
        exclude_same_artist = bool(preset["exclude_same_artist"])
        use_ann = bool(preset["use_ann"])
        mmr_diversity = bool(preset["mmr_diversity"])
        mmr_lambda = float(preset["mmr_lambda"])
        prefer_popular = bool(preset["prefer_popular"])
        popularity_weight = float(preset["popularity_weight"])

    st.sidebar.header("3) System")
    ann_state = "Ready" if art.ann_path is not None else "Missing"
    umap_state = "Ready" if art.umap_2d is not None else "Missing"
    st.sidebar.caption(f"ANN: {ann_state} | UMAP: {umap_state}")
    with st.sidebar.expander("Maintenance", expanded=False):
        if st.button("Build UMAP", use_container_width=True):
            _refresh_with_build(build_umap=True, force=False, message="Building UMAP...")
        if needs_rebuild:
            st.warning(f"Index needs rebuild: {rebuild_reason}")
            if st.button("Rebuild full index", use_container_width=True):
                _refresh_with_build(build_umap=art.umap_2d is not None, force=True, message="Rebuilding index...")

    cfg = RecommendConfig(
        k=k,
        candidate_pool=candidate_pool,
        exclude_same_artist=exclude_same_artist,
        year_min=year_min,
        year_max=year_max,
        prefer_popular=prefer_popular,
        popularity_weight=popularity_weight,
        mmr_diversity=mmr_diversity,
        mmr_lambda=mmr_lambda,
        use_ann=use_ann,
    )
    recs = recommend_by_id(art, selected_id, cfg)
    recs = _recs_with_reasons(meta, art.id_to_idx, selected_id, recs, stds)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Catalog Size", f"{len(meta):,}")
    m2.metric("Feature Count", str(art.X.shape[1]))
    m3.metric("Recommendations", str(k))
    m4.metric("Mode", style)

    tab_play, tab_map = st.tabs(["Recommend", "Music Map"])

    with tab_play:
        st.caption("Pick a seed track in the sidebar, then review the ranked recommendations below.")
        l, r = st.columns([1, 2])
        with l:
            st.subheader("Selected Track")
            cover_url: str | None = None
            spotify_client_id, spotify_client_secret, spotify_timeout = get_spotify_api_settings()
            if spotify_client_id and spotify_client_secret:
                cover_url = get_track_cover_url(
                    track_id=selected_id,
                    track_name=str(selected_row.get("name", "")),
                    artist_name=str(selected_row.get("artists_str", "")),
                    client_id=spotify_client_id,
                    client_secret=spotify_client_secret,
                    timeout=spotify_timeout,
                )
            name = str(selected_row.get("name", "Unknown track"))
            artist = str(selected_row.get("artists_str", "Unknown artist"))
            year = selected_row.get("year")
            pop = selected_row.get("popularity")
            year_s = str(int(year)) if pd.notna(year) else "?"
            pop_s = str(int(pop)) if pd.notna(pop) else "?"

            text_col, cover_col = st.columns([2.4, 1.6], gap="small")
            with text_col:
                st.markdown(f"**{name}**")
                st.write(f"{artist} | {year_s} | popularity {pop_s}")
            with cover_col:
                if cover_url:
                    st.image(cover_url, width=128)
                elif spotify_client_id and spotify_client_secret:
                    st.caption("Cover unavailable.")

        with r:
            if recs.empty:
                st.warning("No recommendations found. Relax filters or increase candidate pool.")
            else:
                top = recs.head(min(5, len(recs)))
                st.subheader("Quick Quality Snapshot")
                q1, q2, q3 = st.columns(3)
                q1.metric("Match Score (Top 5)", f"{float(top['similarity'].mean()):.3f}")
                q2.metric("Final Score (Top 5)", f"{float(top['final_score'].mean()):.3f}")
                pop_avg = float(top["popularity"].fillna(0).mean()) if "popularity" in top.columns else 0.0
                q3.metric("Popularity (Top 5)", f"{pop_avg:.1f}")

        if not recs.empty:
            show = recs.copy()
            show.insert(0, "rank", range(1, len(show) + 1))
            for col in ["similarity", "final_score"]:
                if col in show.columns:
                    show[col] = show[col].map(lambda v: round(float(v), 4))
            cols = [c for c in ["rank", "name", "artists_str", "year", "popularity", "similarity", "final_score", "reasons"] if c in show.columns]
            rename_cols = {
                "rank": "#",
                "name": "Track",
                "artists_str": "Artist",
                "year": "Year",
                "popularity": "Popularity",
                "similarity": "Match Score",
                "final_score": "Final Score",
                "reasons": "Why It Matches",
            }
            st.subheader("Recommendations")
            st.dataframe(show[cols].rename(columns=rename_cols), hide_index=True, use_container_width=True)

            st.plotly_chart(_scores_chart(recs), use_container_width=True)

            with st.expander("Advanced diagnostics", expanded=False):
                st.caption("Technical view for model analysis.")
                q_row = meta.iloc[art.id_to_idx[selected_id]]
                top_row = meta.iloc[art.id_to_idx[str(recs.iloc[0]["id"])]]
                st.plotly_chart(_radar_plot_norm(q_row, top_row, mins, maxs), use_container_width=True)

                feat_df = _feature_profile(meta, art.id_to_idx, selected_id, recs, stds)
                if not feat_df.empty:
                    fig = px.bar(
                        feat_df.sort_values("mean_delta_norm", ascending=False),
                        x="match_score",
                        y="feature",
                        orientation="h",
                        color="mean_delta_norm",
                        color_continuous_scale="Tealrose_r",
                    )
                    fig.update_layout(margin=dict(l=20, r=20, t=10, b=10), yaxis_title=None)
                    st.plotly_chart(fig, use_container_width=True)

    with tab_map:
        st.caption("2D view of the embedding space for the selected track and its recommendations.")
        if art.umap_2d is None:
            st.info("UMAP is not built yet. You can build it now directly from this UI.")
            if st.button("Build UMAP now", use_container_width=False):
                _refresh_with_build(build_umap=True, force=False, message="Building UMAP...")
        _music_map(art, selected_id, recs)


if __name__ == "__main__":
    main()
