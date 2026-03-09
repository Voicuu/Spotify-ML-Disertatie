# src/spotify_ml/recommender/evaluation.py

from __future__ import annotations

import numpy as np
import pandas as pd

from .index import RecommenderArtifacts
from .recommend import RecommendConfig, recommend_by_id


def _artist_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [str(v) for v in value if str(v).strip()]
    return [str(value)]


def _primary_artist(value) -> str:
    artists = _artist_list(value)
    return artists[0].strip().lower() if artists else ""


def build_implicit_ground_truth(
    art: RecommenderArtifacts,
    year_window: int = 3,
    max_relevant: int = 200,
) -> dict[str, set[str]]:
    """
    Build an implicit relevance set per query track.
    Heuristic:
    - relevant tracks share primary artist
    - optionally constrained to a year window around query year
    """
    meta = art.meta.copy()
    meta["id"] = meta["id"].astype(str)
    meta["primary_artist"] = meta["artists"].apply(_primary_artist)
    if "year" in meta.columns:
        meta["year"] = pd.to_numeric(meta["year"], errors="coerce")
    else:
        meta["year"] = np.nan

    ground_truth: dict[str, set[str]] = {}
    for artist, group in meta.groupby("primary_artist", dropna=False):
        if not artist or len(group) < 2:
            continue

        group_sorted = group.sort_values("popularity", ascending=False) if "popularity" in group.columns else group
        ids = group_sorted["id"].astype(str).tolist()
        years = group_sorted["year"].tolist()

        for i, qid in enumerate(ids):
            q_year = years[i]
            rel: list[str] = []
            for rid, r_year in zip(ids, years):
                if rid == qid:
                    continue
                if pd.notna(q_year) and pd.notna(r_year) and abs(int(r_year) - int(q_year)) > int(year_window):
                    continue
                rel.append(str(rid))
                if len(rel) >= int(max_relevant):
                    break
            if rel:
                ground_truth[str(qid)] = set(rel)
    return ground_truth


def _sample_query_ids(meta: pd.DataFrame, n_queries: int, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    valid_ids = meta["id"].astype(str).tolist()
    if not valid_ids:
        return []
    sampled = rng.choice(valid_ids, size=min(int(n_queries), len(valid_ids)), replace=False)
    return [str(x) for x in sampled]


def _relevance_metrics_for_queries(
    art: RecommenderArtifacts,
    cfg: RecommendConfig,
    query_ids: list[str],
    ground_truth: dict[str, set[str]],
) -> dict[str, float]:
    # Implicit ground truth is artist-based, so we disable same-artist exclusion
    # only for relevance scoring to avoid degenerate zero metrics.
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    hits: list[float] = []
    ndcgs: list[float] = []

    k = max(1, int(cfg.k))
    relevance_cfg = RecommendConfig(
        k=cfg.k,
        candidate_pool=cfg.candidate_pool,
        exclude_same_artist=False,
        year_min=None,
        year_max=None,
        prefer_popular=cfg.prefer_popular,
        popularity_weight=cfg.popularity_weight,
        mmr_diversity=cfg.mmr_diversity,
        mmr_lambda=cfg.mmr_lambda,
        use_ann=cfg.use_ann,
    )
    for qid in query_ids:
        relevant = ground_truth.get(str(qid), set())
        if not relevant:
            continue

        recs = recommend_by_id(art, str(qid), relevance_cfg)
        rec_ranked = recs["id"].astype(str).tolist()[:k] if not recs.empty else []
        if not rec_ranked:
            precisions.append(0.0)
            recalls.append(0.0)
            f1s.append(0.0)
            hits.append(0.0)
            ndcgs.append(0.0)
            continue

        hit_flags = [1.0 if rid in relevant else 0.0 for rid in rec_ranked]
        n_hits = float(sum(hit_flags))
        precision = n_hits / max(1, len(rec_ranked))
        recall = n_hits / max(1, len(relevant))
        f1 = (2.0 * precision * recall) / (precision + recall + 1e-9)
        hit_rate = 1.0 if n_hits > 0 else 0.0

        dcg = 0.0
        for rank, flag in enumerate(hit_flags):
            if flag > 0:
                dcg += 1.0 / np.log2(rank + 2)
        ideal = min(len(relevant), len(rec_ranked))
        idcg = sum(1.0 / np.log2(r + 2) for r in range(ideal))
        ndcg = float(dcg / max(idcg, 1e-9))

        precisions.append(float(precision))
        recalls.append(float(recall))
        f1s.append(float(f1))
        hits.append(float(hit_rate))
        ndcgs.append(float(ndcg))

    return {
        "n_relevance_queries": int(len(precisions)),
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "f1_at_k": float(np.mean(f1s)) if f1s else 0.0,
        "hit_rate_at_k": float(np.mean(hits)) if hits else 0.0,
        "ndcg_at_k": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def _random_relevance_metrics(
    art: RecommenderArtifacts,
    query_ids: list[str],
    ground_truth: dict[str, set[str]],
    k: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    ids = art.meta["id"].astype(str).tolist()
    id_arr = np.array(ids, dtype=object)

    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    hits: list[float] = []
    ndcgs: list[float] = []

    for qid in query_ids:
        relevant = ground_truth.get(str(qid), set())
        if not relevant:
            continue

        mask = id_arr != str(qid)
        pool = id_arr[mask]
        if pool.size == 0:
            continue
        sampled = rng.choice(pool, size=min(int(k), len(pool)), replace=False).tolist()
        rec_ranked = [str(x) for x in sampled]

        hit_flags = [1.0 if rid in relevant else 0.0 for rid in rec_ranked]
        n_hits = float(sum(hit_flags))
        precision = n_hits / max(1, len(rec_ranked))
        recall = n_hits / max(1, len(relevant))
        f1 = (2.0 * precision * recall) / (precision + recall + 1e-9)
        hit_rate = 1.0 if n_hits > 0 else 0.0

        dcg = 0.0
        for rank, flag in enumerate(hit_flags):
            if flag > 0:
                dcg += 1.0 / np.log2(rank + 2)
        ideal = min(len(relevant), len(rec_ranked))
        idcg = sum(1.0 / np.log2(r + 2) for r in range(ideal))
        ndcg = float(dcg / max(idcg, 1e-9))

        precisions.append(float(precision))
        recalls.append(float(recall))
        f1s.append(float(f1))
        hits.append(float(hit_rate))
        ndcgs.append(float(ndcg))

    return {
        "n_relevance_queries": int(len(precisions)),
        "precision_at_k": float(np.mean(precisions)) if precisions else 0.0,
        "recall_at_k": float(np.mean(recalls)) if recalls else 0.0,
        "f1_at_k": float(np.mean(f1s)) if f1s else 0.0,
        "hit_rate_at_k": float(np.mean(hits)) if hits else 0.0,
        "ndcg_at_k": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


def _intra_list_diversity(X: np.ndarray, idxs: np.ndarray) -> float:
    """
    1 - average pairwise cosine similarity inside the recommended list.
    """
    if len(idxs) < 2:
        return 0.0
    V = X[idxs]
    S = V @ V.T
    triu = S[np.triu_indices(len(idxs), k=1)]
    return float(1.0 - np.mean(triu))


def evaluate_system(
    art: RecommenderArtifacts,
    cfg: RecommendConfig,
    n_queries: int = 300,
    seed: int = 42,
    ground_truth: dict[str, set[str]] | None = None,
) -> dict:
    rng = np.random.default_rng(seed)
    meta = art.meta

    q_ids = _sample_query_ids(meta, n_queries=n_queries, seed=seed)
    if not q_ids:
        return {"n_evaluated_queries": 0}

    sim_at_k: list[float] = []
    div_at_k: list[float] = []
    coverage_set: set[str] = set()

    # baseline random
    rand_sim_at_k: list[float] = []
    rand_div_at_k: list[float] = []

    N = len(meta)
    k = int(cfg.k)

    for qid in q_ids:
        recs = recommend_by_id(art, str(qid), cfg)
        if recs.empty:
            continue

        rec_ids = recs["id"].astype(str).tolist()
        rec_idxs = np.array([art.id_to_idx[rid] for rid in rec_ids if rid in art.id_to_idx], dtype=int)
        if rec_idxs.size == 0:
            continue

        q_idx = int(art.id_to_idx[str(qid)])
        q_vec = art.X[q_idx]

        sims = (art.X[rec_idxs] @ q_vec).astype(float)

        sim_at_k.append(float(np.mean(sims)))
        div_at_k.append(_intra_list_diversity(art.X, rec_idxs))
        coverage_set.update(rec_ids)

        # random baseline
        if N <= 1:
            continue
        pool = np.arange(N)
        pool = pool[pool != q_idx]
        rand_idxs = rng.choice(pool, size=min(k, len(pool)), replace=False)
        rand_sims = (art.X[rand_idxs] @ q_vec).astype(float)
        rand_sim_at_k.append(float(np.mean(rand_sims)))
        rand_div_at_k.append(_intra_list_diversity(art.X, rand_idxs))

    return {
        "n_evaluated_queries": int(len(sim_at_k)),
        "k": int(k),
        "mean_similarity_at_k": float(np.mean(sim_at_k)) if sim_at_k else 0.0,
        "mean_diversity_at_k": float(np.mean(div_at_k)) if div_at_k else 0.0,
        "coverage_unique_recs": int(len(coverage_set)),
        "coverage_ratio": float(len(coverage_set) / max(1, len(meta))),
        "baseline_mean_similarity_at_k": float(np.mean(rand_sim_at_k)) if rand_sim_at_k else 0.0,
        "baseline_mean_diversity_at_k": float(np.mean(rand_div_at_k)) if rand_div_at_k else 0.0,
        **(
            _relevance_metrics_for_queries(art, cfg, query_ids=q_ids, ground_truth=ground_truth)
            if ground_truth is not None
            else {}
        ),
    }


def evaluate_with_baselines(
    art: RecommenderArtifacts,
    cfg: RecommendConfig | None = None,
    n_queries: int = 300,
    seed: int = 42,
    year_window: int = 3,
) -> pd.DataFrame:
    """
    Compare the current approach with competitive baselines.
    Includes implicit relevance metrics (artist-based ground truth).
    """
    base_cfg = cfg or RecommendConfig()
    k = int(base_cfg.k)
    query_ids = _sample_query_ids(art.meta, n_queries=n_queries, seed=seed)
    ground_truth = build_implicit_ground_truth(art, year_window=year_window)

    variants: list[tuple[str, RecommendConfig]] = [
        ("your_system", base_cfg),
        ("pure_cosine", RecommendConfig(k=k, candidate_pool=base_cfg.candidate_pool, mmr_diversity=False, prefer_popular=False, use_ann=base_cfg.use_ann)),
        ("diversity_focus", RecommendConfig(k=k, candidate_pool=max(base_cfg.candidate_pool, 1000), mmr_diversity=True, mmr_lambda=0.68, prefer_popular=False, use_ann=base_cfg.use_ann)),
        ("popularity_only", RecommendConfig(k=k, candidate_pool=base_cfg.candidate_pool, mmr_diversity=False, prefer_popular=True, popularity_weight=1.0, use_ann=base_cfg.use_ann)),
        ("no_ann", RecommendConfig(k=k, candidate_pool=base_cfg.candidate_pool, mmr_diversity=base_cfg.mmr_diversity, mmr_lambda=base_cfg.mmr_lambda, prefer_popular=base_cfg.prefer_popular, popularity_weight=base_cfg.popularity_weight, use_ann=False)),
    ]

    rows: list[dict] = []
    for name, vcfg in variants:
        m = evaluate_system(
            art,
            cfg=vcfg,
            n_queries=n_queries,
            seed=seed,
            ground_truth=ground_truth,
        )
        m["variant"] = name
        rows.append(m)

    rand_rel = _random_relevance_metrics(
        art,
        query_ids=query_ids,
        ground_truth=ground_truth,
        k=k,
        seed=seed,
    )
    rows.append(
        {
            "variant": "random",
            "n_evaluated_queries": 0,
            "k": int(k),
            "mean_similarity_at_k": float("nan"),
            "mean_diversity_at_k": float("nan"),
            "coverage_unique_recs": 0,
            "coverage_ratio": 0.0,
            "baseline_mean_similarity_at_k": float("nan"),
            "baseline_mean_diversity_at_k": float("nan"),
            **rand_rel,
        }
    )

    df = pd.DataFrame(rows).set_index("variant")
    cols = [
        "n_evaluated_queries",
        "n_relevance_queries",
        "k",
        "mean_similarity_at_k",
        "mean_diversity_at_k",
        "precision_at_k",
        "recall_at_k",
        "f1_at_k",
        "hit_rate_at_k",
        "ndcg_at_k",
        "coverage_unique_recs",
        "coverage_ratio",
        "baseline_mean_similarity_at_k",
        "baseline_mean_diversity_at_k",
    ]
    return df[[c for c in cols if c in df.columns]]


def evaluate_ablation(
    art: RecommenderArtifacts,
    n_queries: int = 300,
    k: int = 10,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Compare variants to justify design decisions (MMR, popularity rerank, ANN).
    This is dissertation-friendly.
    """
    variants: list[tuple[str, RecommendConfig]] = [
        ("cosine_only", RecommendConfig(k=k, mmr_diversity=False, prefer_popular=False, use_ann=False)),
        ("cosine+ann", RecommendConfig(k=k, mmr_diversity=False, prefer_popular=False, use_ann=True)),
        ("+mmr", RecommendConfig(k=k, mmr_diversity=True, prefer_popular=False, mmr_lambda=0.82, use_ann=True)),
        ("+pop", RecommendConfig(k=k, mmr_diversity=False, prefer_popular=True, popularity_weight=0.15, use_ann=True)),
        ("+mmr+pop", RecommendConfig(k=k, mmr_diversity=True, prefer_popular=True, popularity_weight=0.15, mmr_lambda=0.82, use_ann=True)),
    ]

    rows = []
    for name, cfg in variants:
        m = evaluate_system(art, cfg=cfg, n_queries=n_queries, seed=seed)
        m["variant"] = name
        rows.append(m)

    df = pd.DataFrame(rows).set_index("variant")
    # reorder columns for readability
    cols = [
        "n_evaluated_queries",
        "k",
        "mean_similarity_at_k",
        "mean_diversity_at_k",
        "coverage_unique_recs",
        "coverage_ratio",
        "baseline_mean_similarity_at_k",
        "baseline_mean_diversity_at_k",
    ]
    return df[[c for c in cols if c in df.columns]]
