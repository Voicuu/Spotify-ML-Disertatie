# src/spotify_ml/cli.py

from __future__ import annotations

import argparse
import json

import pandas as pd
from tabulate import tabulate

from spotify_ml.recommender.index import build_index, load_index
from spotify_ml.recommender.recommend import RecommendConfig, recommend_by_id
from spotify_ml.recommender.evaluation import (
    evaluate_system,
    evaluate_ablation,
    evaluate_with_baselines,
    build_implicit_ground_truth,
)
from spotify_ml.recommender.search import search_tracks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Spotify ML (Recommender) CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # build-index
    build_idx = subparsers.add_parser("build-index", help="Build recommender artifacts")
    build_idx.add_argument("--force", action="store_true", help="Rebuild even if present")
    build_idx.add_argument("--no-umap", action="store_true", help="Skip UMAP build")
    build_idx.add_argument("--no-ann", action="store_true", help="Skip ANN build")

    # search
    search_parser = subparsers.add_parser("search", help="Search tracks by name/artist")
    search_parser.add_argument("query", help="Free text query (title / artist)")
    search_parser.add_argument("--limit", type=int, default=10, help="Maximum results")
    search_parser.add_argument("--scope", choices=["both", "track", "artist"], default="both")

    # recommend
    rec_parser = subparsers.add_parser("recommend", help="Recommend similar tracks")
    target_group = rec_parser.add_mutually_exclusive_group(required=True)
    target_group.add_argument("--id", help="Track id (Spotify id in dataset)")
    target_group.add_argument("--query", help="Resolve query to a track id first")
    rec_parser.add_argument("--query-limit", type=int, default=10, help="Search pool size for --query")
    rec_parser.add_argument("--query-scope", choices=["both", "track", "artist"], default="both")
    rec_parser.add_argument(
        "--pick",
        type=int,
        default=1,
        help="When using --query, pick this result index (1-based)",
    )
    rec_parser.add_argument("--k", type=int, default=10)
    rec_parser.add_argument("--candidate-pool", type=int, default=300)
    rec_parser.add_argument("--include-same-artist", action="store_true")
    rec_parser.add_argument("--prefer-popular", action="store_true")
    rec_parser.add_argument("--pop-weight", type=float, default=0.15)
    rec_parser.add_argument("--no-mmr", action="store_true")
    rec_parser.add_argument("--mmr-lambda", type=float, default=0.82)
    rec_parser.add_argument("--year-min", type=int, default=None)
    rec_parser.add_argument("--year-max", type=int, default=None)
    rec_parser.add_argument("--no-ann", action="store_true")

    # eval
    eval_parser = subparsers.add_parser("eval", help="Evaluate recommender quality metrics")
    eval_parser.add_argument("--n-queries", type=int, default=300)
    eval_parser.add_argument("--k", type=int, default=10)
    eval_parser.add_argument(
        "--with-implicit-ground-truth",
        action="store_true",
        help="Include relevance metrics using implicit artist-based ground truth",
    )
    eval_parser.add_argument("--year-window", type=int, default=3, help="Year window for implicit ground truth")

    # ablation
    abl = subparsers.add_parser("ablation", help="Run ablation study (variants comparison)")
    abl.add_argument("--n-queries", type=int, default=300)
    abl.add_argument("--k", type=int, default=10)

    # baselines
    base = subparsers.add_parser("baselines", help="Compare against competitive baselines")
    base.add_argument("--n-queries", type=int, default=300)
    base.add_argument("--k", type=int, default=10)
    base.add_argument("--year-window", type=int, default=3)

    return parser


def _make_label(row: pd.Series) -> str:
    year = row.get("year")
    pop = row.get("popularity")
    year_s = str(int(year)) if pd.notna(year) else "?"
    pop_s = str(int(pop)) if pd.notna(pop) else "?"
    return f"{row.get('name', '')} - {row.get('artists_str', '')} ({year_s}) [pop {pop_s}]"


def _resolve_track_id(art, args: argparse.Namespace) -> str | None:
    if args.id:
        return str(args.id)

    hits = search_tracks(art.meta, args.query, limit=args.query_limit, scope=args.query_scope)
    if hits.empty:
        print("No tracks matched your query.")
        return None

    hits = hits.copy()
    hits["label"] = hits.apply(_make_label, axis=1)
    hits["track_id"] = hits["id"].astype(str)
    show_cols = [c for c in ["track_id", "label"] if c in hits.columns]
    print(tabulate(hits[show_cols], headers="keys", tablefmt="psql", showindex=True))

    pick = max(1, int(args.pick))
    pick_idx = min(pick - 1, len(hits) - 1)
    chosen = hits.iloc[pick_idx]
    print(f"Using result #{pick_idx + 1}: {chosen['label']} (id={chosen['track_id']})")
    return str(chosen["track_id"])


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "build-index":
        build_index(
            force=args.force,
            build_umap=not args.no_umap,
            build_ann=not args.no_ann,
        )
        print("Recommender artifacts built.")
        return

    if args.command == "search":
        art = load_index()
        hits = search_tracks(art.meta, args.query, limit=args.limit, scope=args.scope)
        if hits.empty:
            print("No tracks found.")
            return
        view = hits.copy()
        view["track_id"] = view["id"].astype(str)
        view["artists"] = view["artists_str"] if "artists_str" in view.columns else view["artists"].astype(str)
        cols = [c for c in ["track_id", "name", "artists", "year", "popularity"] if c in view.columns]
        print(tabulate(view[cols], headers="keys", tablefmt="psql", showindex=False))
        return

    if args.command == "recommend":
        art = load_index()
        target_id = _resolve_track_id(art, args)
        if target_id is None:
            return

        cfg = RecommendConfig(
            k=args.k,
            candidate_pool=args.candidate_pool,
            exclude_same_artist=not args.include_same_artist,
            prefer_popular=args.prefer_popular,
            popularity_weight=float(args.pop_weight),
            mmr_diversity=not args.no_mmr,
            mmr_lambda=float(args.mmr_lambda),
            year_min=args.year_min,
            year_max=args.year_max,
            use_ann=not args.no_ann,
        )
        recs = recommend_by_id(art, target_id, cfg)
        if recs.empty:
            print("No recommendations found (check id / filters).")
        else:
            print(tabulate(recs, headers="keys", tablefmt="psql", showindex=False))
        return

    if args.command == "eval":
        art = load_index()
        cfg = RecommendConfig(k=args.k)
        ground_truth = None
        if args.with_implicit_ground_truth:
            ground_truth = build_implicit_ground_truth(art, year_window=args.year_window)
        metrics = evaluate_system(art, cfg=cfg, n_queries=args.n_queries, ground_truth=ground_truth)
        print(json.dumps(metrics, indent=2))
        return

    if args.command == "ablation":
        art = load_index()
        df = evaluate_ablation(art, n_queries=args.n_queries, k=args.k)
        print(df.to_string())
        return

    if args.command == "baselines":
        art = load_index()
        cfg = RecommendConfig(k=args.k)
        df = evaluate_with_baselines(
            art,
            cfg=cfg,
            n_queries=args.n_queries,
            year_window=args.year_window,
        )
        print(df.to_string())
        return


if __name__ == "__main__":
    main()
