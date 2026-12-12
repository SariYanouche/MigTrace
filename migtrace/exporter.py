"""Static JSON exporter for MigTrace.

Outputs a normalized directory layout of JSON summaries for downstream analysis or archival:
  <out_dir>/
  ├── manifest.json                 # Schema version, timestamp, aggregate cohort/agent/pair stats
  ├── repos_index.json              # Compact flat array of confirmed episodes
  └── episodes/
      └── <owner>__<repo>.json      # Per-repo details (checkpoints, PRs, commits, pairs, stabilization)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from migtrace.db import SCHEMA_VERSION, get_conn, get_db_stats
from migtrace.scanner import sanitize_repo_slug


def _loads(raw: Optional[str], default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def export_static_bundle(db_path: Union[str, Path], out_dir: Union[str, Path]) -> Dict[str, Any]:
    """Export migtrace.db into a structured static JSON bundle."""
    out = Path(out_dir)
    ep_dir = out / "episodes"
    ep_dir.mkdir(parents=True, exist_ok=True)

    stats = get_db_stats(db_path)
    repos_index: List[Dict[str, Any]] = []

    with get_conn(db_path) as conn:
        ep_rows = conn.execute(
            """
            SELECT e.*, r.url, r.description, r.stars, r.forks, r.total_commits,
                   r.root_commit_sha, r.discovery_source, r.repo_head_date, r.baseline_commits_per_30d
            FROM episodes e
            JOIN repositories r ON r.name_with_owner = e.repo_name
            ORDER BY r.stars DESC, e.total_pairs_count DESC
            """
        ).fetchall()

        for row in ep_rows:
            d = dict(row)
            repo_name = d["repo_name"]
            slug = sanitize_repo_slug(repo_name)

            repos_index.append({
                "repo": repo_name,
                "slug": slug,
                "url": d["url"],
                "description": (d["description"] or "")[:240],
                "stars": d["stars"],
                "forks": d["forks"],
                "total_commits": d["total_commits"],
                "root_commit_sha": d.get("root_commit_sha", ""),
                "discovery_source": d["discovery_source"],
                "source_language": d["source_language"],
                "target_language": d["target_language"],
                "pair": f"{d['source_language']}->{d['target_language']}",
                "primary_archetype": d["primary_archetype"],
                "cohort_label": d["cohort_label"],
                "cohort_sublabel": d["cohort_sublabel"],
                "primary_agent": d["primary_agent"],
                "primary_tool": d["primary_tool"],
                "first_migration_date": d["first_migration_date"],
                "last_migration_date": d["last_migration_date"],
                "duration_days": d["duration_days"],
                "migration_commits_count": d["migration_commits_count"],
                "total_pairs_count": d["total_pairs_count"],
                "strangler_pairs_count": d["strangler_pairs_count"],
                "source_contraction_pct": d["source_contraction_pct"],
                "test_comigration_rate": d["test_comigration_rate"],
                "agent_commit_share": d["agent_commit_share"],
                "agent_loc_share": d["agent_loc_share"],
                "has_agent_config_during_migration": bool(d["has_agent_config_during_migration"]),
                "stabilization_30d_touched_pct": d["stabilization_30d_touched_pct"],
                "stabilization_60d_touched_pct": d["stabilization_60d_touched_pct"],
                "reverts_count": d["reverts_count"],
                "prs_enriched": bool(d["prs_enriched"]),
                "detail_path": f"episodes/{slug}.json",
            })

            # Build lazy-loaded per-repo detail JSON
            commits = [
                {
                    "commit_hash": c["commit_hash"],
                    "short_hash": c["short_hash"],
                    "parent_hashes": _loads(c["parent_hashes_json"], []),
                    "commit_date": c["commit_date"],
                    "author_name": c["author_name"],
                    "subject": c["subject"],
                    "body": c["body"],
                    "trailers": _loads(c["trailers_json"], {}),
                    "source_deleted_loc": c["source_deleted_loc"],
                    "target_added_loc": c["target_added_loc"],
                    "classification": c["classification"],
                    "files_migrated": c["files_migrated"],
                    "includes_tests": bool(c["includes_tests"]),
                    "commit_actor_label": c["commit_actor_label"],
                    "detected_agents": _loads(c["detected_agents_json"], []),
                    "detected_tools": _loads(c["detected_tools_json"], []),
                    "evidence_sources": _loads(c["evidence_sources_json"], []),
                    "has_agent_config_at_sha": bool(c["has_agent_config_at_sha"]),
                    "agent_config_files": _loads(c["agent_config_files_json"], []),
                    "pr_number": c["pr_number"],
                }
                for c in conn.execute(
                    "SELECT * FROM migration_commits WHERE repo_name = ? ORDER BY commit_date ASC",
                    (repo_name,),
                ).fetchall()
            ]

            prs = [
                {
                    "pr_number": p["pr_number"],
                    "title": p["title"],
                    "state": p["state"],
                    "merged_at": p["merged_at"],
                    "head_ref": p["head_ref"],
                    "labels": _loads(p["labels_json"], []),
                    "pr_actor_pattern": p["pr_actor_pattern"],
                    "pr_detected_agents": _loads(p["pr_detected_agents_json"], []),
                    "pr_detected_tools": _loads(p["pr_detected_tools_json"], []),
                    "commit_sequence": _loads(p["commit_sequence_json"], []),
                    "agent_commits": p["agent_commits"],
                    "j2k_commits": p["j2k_commits"],
                    "human_commits": p["human_commits"],
                    "total_commits": p["total_commits"],
                }
                for p in conn.execute(
                    "SELECT * FROM pull_requests WHERE repo_name = ? ORDER BY pr_number ASC",
                    (repo_name,),
                ).fetchall()
            ]

            pairs = [
                {
                    "commit_hash": fp["commit_hash"],
                    "parent_hash": fp["parent_hash"],
                    "commit_added": fp["commit_added"],
                    "commit_deleted": fp["commit_deleted"],
                    "source_file": fp["source_file"],
                    "target_file": fp["target_file"],
                    "source_loc": fp["source_loc"],
                    "target_loc": fp["target_loc"],
                    "match_type": fp["match_type"],
                    "similarity_score": fp["similarity_score"],
                    "is_test": bool(fp["is_test"]),
                    "strangler_commit_lag": fp["strangler_commit_lag"],
                    "strangler_days_lag": fp["strangler_days_lag"],
                }
                for fp in conn.execute(
                    "SELECT * FROM file_pairs WHERE repo_name = ?",
                    (repo_name,),
                ).fetchall()
            ]

            stabilization = [
                {
                    "target_file": s["target_file"],
                    "migrated_at_commit": s["migrated_at_commit"],
                    "commit_hash": s["commit_hash"],
                    "commit_date": s["commit_date"],
                    "days_after_migration": s["days_after_migration"],
                    "author_name": s["author_name"],
                    "subject": s["subject"],
                    "lines_added": s["lines_added"],
                    "lines_deleted": s["lines_deleted"],
                    "is_revert": bool(s["is_revert"]),
                    "reintroduces_source_lang": bool(s["reintroduces_source_lang"]),
                    "actor_label": s["actor_label"],
                    "detected_agents": _loads(s["detected_agents_json"], []),
                }
                for s in conn.execute(
                    "SELECT * FROM stabilization_commits WHERE repo_name = ? ORDER BY days_after_migration ASC",
                    (repo_name,),
                ).fetchall()
            ]

            checkpoints = [
                {
                    "step_index": cp["step_index"],
                    "percentile": cp["percentile"],
                    "commit_hash": cp["commit_hash"],
                    "commit_date": cp["commit_date"],
                    "total_files": cp["total_files"],
                    "language_files": _loads(cp["language_files_json"], {}),
                }
                for cp in conn.execute(
                    "SELECT * FROM checkpoints WHERE repo_name = ? ORDER BY step_index ASC",
                    (repo_name,),
                ).fetchall()
            ]

            detail_payload = {
                "schema_version": SCHEMA_VERSION,
                "summary": repos_index[-1],
                "checkpoints": checkpoints,
                "pull_requests": prs,
                "migration_commits": commits,
                "file_pairs": pairs,
                "stabilization_commits": stabilization,
            }
            (ep_dir / f"{slug}.json").write_text(
                json.dumps(detail_payload, separators=(",", ":"), ensure_ascii=False),
                encoding="utf-8",
            )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "episode_count": len(repos_index),
        "stats": stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "repos_index.json").write_text(
        json.dumps(repos_index, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )
    return {"manifest": str(out / "manifest.json"), "episodes_exported": len(repos_index)}
