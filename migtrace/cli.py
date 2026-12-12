"""Command-line interface for MigTrace."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from migtrace.campaign import enrich_confirmed_prs, run_mining_campaign, run_streaming_campaign
from migtrace.db import get_db_stats, merge_databases
from migtrace.exporter import export_static_bundle
from migtrace.harvester import harvest_candidates, parse_pairs_arg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="migtrace",
        description="MigTrace: Cross-language software migration miner and attribution engine.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # harvest
    p_harv = sub.add_parser("harvest", help="Harvest candidate GitHub repositories into migtrace.db")
    p_harv.add_argument("--db", type=Path, required=True, help="Path to migtrace.db")
    p_harv.add_argument("--mode", choices=["era", "agent-search", "tool-search", "list"], default="era")
    p_harv.add_argument("--pairs", type=str, default="Java->Kotlin", help='Comma-separated pairs, e.g. "Java->Kotlin,JS->TS"')
    p_harv.add_argument("--limit", type=int, default=1000)
    p_harv.add_argument("--min-stars", type=int, default=5)
    p_harv.add_argument("--max-stars", type=int, default=None)
    p_harv.add_argument("--max-repo-size-mb", type=int, default=500)
    p_harv.add_argument("--pushed-after", type=str, default=None, help="ISO date e.g. 2025-01-01")
    p_harv.add_argument("--created-before", type=str, default=None, help="ISO date e.g. 2021-12-31")
    p_harv.add_argument("--include-archived", action="store_true")
    p_harv.add_argument("--repo-list", type=Path, default=None, help="Path to owner/repo file (mode=list)")

    # mine
    p_mine = sub.add_parser("mine", help="Mine pending repositories with parallel CPU workers")
    p_mine.add_argument("--db", type=Path, required=True, help="Local NVMe path to migtrace.db")
    p_mine.add_argument("--pairs", type=str, default="Java->Kotlin")
    p_mine.add_argument("--workers", type=int, default=None, help="Number of parallel CPU workers (default: auto)")
    p_mine.add_argument("--limit", type=int, default=None)
    p_mine.add_argument("--min-commits", type=int, default=30)
    p_mine.add_argument("--max-commits", type=int, default=50000)
    p_mine.add_argument("--min-files", type=int, default=20)
    p_mine.add_argument("--min-lang-files", type=int, default=10, help="Min combined source+target language files in repo")
    p_mine.add_argument("--min-pairs", type=int, default=5, help="Min non-sample/non-docs migrated file pairs per episode")
    p_mine.add_argument("--timeout", type=float, default=150.0)
    p_mine.add_argument("--shard-index", type=int, default=0, help="0-based shard index for parallel Colab runners")
    p_mine.add_argument("--shard-total", type=int, default=1, help="Total number of parallel Colab runners")
    p_mine.add_argument("--drive-sync", type=Path, default=None, help="Google Drive backup path for atomic checkpoints")
    p_mine.add_argument("--sync-every", type=int, default=25, help="Checkpoint to Drive every N confirmed repos")

    # merge (combine sharded DBs cleanly into one authoritative DB)
    p_mrg = sub.add_parser("merge", help="Merge multiple sharded migtrace.db files into one authoritative DB")
    p_mrg.add_argument("--out", type=Path, required=True, help="Output merged SQLite path")
    p_mrg.add_argument("shards", nargs="+", type=Path, help="Input shard SQLite DB files")

    # run (streaming producer-consumer: harvest + mine in parallel!)
    p_run = sub.add_parser("run", help="Stream harvesting + parallel mining simultaneously (zero idle vCPUs)")
    p_run.add_argument("--db", type=Path, required=True, help="Local NVMe path to migtrace.db")
    p_run.add_argument("--pairs", type=str, default="Java->Kotlin")
    p_run.add_argument("--workers", type=int, default=None)
    p_run.add_argument("--agent-limit", type=int, default=5000)
    p_run.add_argument("--era-recent-limit", type=int, default=5000)
    p_run.add_argument("--tool-limit", type=int, default=2000)
    p_run.add_argument("--era-prellm-limit", type=int, default=4000)
    p_run.add_argument("--min-stars", type=int, default=None, help="Global lower star bound for ALL 4 harvest streams (disjoint star sharding)")
    p_run.add_argument("--max-stars", type=int, default=None, help="Global upper star bound (inclusive) for ALL 4 harvest streams (disjoint star sharding)")
    p_run.add_argument(
        "--unbounded-targeted-search",
        action="store_true",
        help="Run agent-search & tool-search with no max-stars cap (so only 1 session runs targeted searches while other sessions run pure era shards)",
    )
    p_run.add_argument("--agent-min-stars", type=int, default=5)
    p_run.add_argument("--recent-min-stars", type=int, default=5)
    p_run.add_argument("--tool-min-stars", type=int, default=5)
    p_run.add_argument("--prellm-min-stars", type=int, default=10)
    p_run.add_argument("--max-repo-size-mb", type=int, default=500)
    p_run.add_argument("--min-commits", type=int, default=30)
    p_run.add_argument("--max-commits", type=int, default=50000)
    p_run.add_argument("--min-files", type=int, default=20)
    p_run.add_argument("--min-lang-files", type=int, default=10, help="Min combined source+target language files in repo")
    p_run.add_argument("--min-pairs", type=int, default=5, help="Min non-sample/non-docs migrated file pairs per episode")
    p_run.add_argument("--timeout", type=float, default=240.0)
    p_run.add_argument("--drive-sync", type=Path, default=None)
    p_run.add_argument("--sync-every", type=int, default=25)

    # enrich-prs
    p_pr = sub.add_parser("enrich-prs", help="Enrich confirmed migration episodes with GitHub PR grouping & 3-level cohorts")
    p_pr.add_argument("--db", type=Path, required=True)
    p_pr.add_argument("--limit", type=int, default=None)
    p_pr.add_argument("--max-commits-per-repo", type=int, default=40)
    p_pr.add_argument("--drive-sync", type=Path, default=None)

    # export
    p_exp = sub.add_parser("export", help="Export static JSON summary bundle from SQLite DB")
    p_exp.add_argument("--db", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)

    # stats
    p_st = sub.add_parser("stats", help="Print summary statistics for migtrace.db")
    p_st.add_argument("--db", type=Path, required=True)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args)
    except KeyboardInterrupt:
        print("\n[MigTrace] Interrupted cleanly; all committed progress is saved in SQLite/Drive.")
        return 130


def _dispatch(args: argparse.Namespace) -> int:

    if args.command == "harvest":
        pairs = parse_pairs_arg(args.pairs)
        res = harvest_candidates(
            db_path=args.db,
            mode=args.mode,
            pairs=pairs,
            limit=args.limit,
            min_stars=args.min_stars,
            max_stars=args.max_stars,
            max_repo_size_mb=args.max_repo_size_mb,
            pushed_after=args.pushed_after,
            created_before=args.created_before,
            include_archived=args.include_archived,
            repo_list_path=args.repo_list,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "mine":
        pairs = parse_pairs_arg(args.pairs)
        res = run_mining_campaign(
            db_path=args.db,
            target_pairs=pairs,
            workers=args.workers,
            limit=args.limit,
            min_commits=args.min_commits,
            max_commits=args.max_commits,
            min_files=args.min_files,
            min_lang_files=args.min_lang_files,
            min_pairs=args.min_pairs,
            timeout=args.timeout,
            shard_index=args.shard_index,
            shard_total=args.shard_total,
            drive_sync_path=args.drive_sync,
            sync_every_n=args.sync_every,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "merge":
        res = merge_databases(out_db=args.out, shard_dbs=args.shards)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "run":
        pairs = parse_pairs_arg(args.pairs)
        specs = []
        g_min = args.min_stars
        g_max = args.max_stars
        targeted_max = None if args.unbounded_targeted_search else g_max
        # Order: era25 FIRST so /search/repositories immediately floods all workers (100 repos/call),
        # then agent-search + tool-search run in the background with ZERO idle worker time, then pre22.
        if args.era_recent_limit > 0:
            specs.append({
                "label": "era25",
                "mode": "era",
                "limit": args.era_recent_limit,
                "min_stars": g_min if g_min is not None else args.recent_min_stars,
                "max_stars": g_max,
                "max_repo_size_mb": args.max_repo_size_mb,
                "pushed_after": "2025-01-01",
            })
        if args.agent_limit > 0:
            specs.append({
                "label": "agent",
                "mode": "agent-search",
                "limit": args.agent_limit,
                "min_stars": args.agent_min_stars if args.unbounded_targeted_search else (g_min if g_min is not None else args.agent_min_stars),
                "max_stars": targeted_max,
                "max_repo_size_mb": args.max_repo_size_mb,
                "pushed_after": "2025-01-01",
            })
        if args.tool_limit > 0:
            specs.append({
                "label": "j2k",
                "mode": "tool-search",
                "limit": args.tool_limit,
                "min_stars": args.tool_min_stars if args.unbounded_targeted_search else (g_min if g_min is not None else args.tool_min_stars),
                "max_stars": targeted_max,
                "max_repo_size_mb": args.max_repo_size_mb,
            })
        if args.era_prellm_limit > 0:
            specs.append({
                "label": "pre22",
                "mode": "era",
                "limit": args.era_prellm_limit,
                "min_stars": g_min if g_min is not None else args.prellm_min_stars,
                "max_stars": g_max,
                "max_repo_size_mb": args.max_repo_size_mb,
                "created_before": "2021-12-31",
                "include_archived": True,
            })
        res = run_streaming_campaign(
            db_path=args.db,
            harvest_specs=specs,
            target_pairs=pairs,
            workers=args.workers,
            min_commits=args.min_commits,
            max_commits=args.max_commits,
            min_files=args.min_files,
            min_lang_files=args.min_lang_files,
            min_pairs=args.min_pairs,
            timeout=args.timeout,
            drive_sync_path=args.drive_sync,
            sync_every_n=args.sync_every,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "enrich-prs":
        res = enrich_confirmed_prs(
            db_path=args.db,
            limit_repos=args.limit,
            max_commits_per_repo=args.max_commits_per_repo,
            drive_sync_path=args.drive_sync,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "export":
        res = export_static_bundle(db_path=args.db, out_dir=args.out)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "stats":
        print(json.dumps(get_db_stats(args.db), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
