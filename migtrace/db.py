"""Normalized SQLite persistence layer for MigTrace.

Design constraints:
  - Pure standard SQLite DDL (zero custom extensions) so migtrace.db can be queried
    directly with SQLite/pandas or exported to static JSON bundles.
  - Coordinator-only writes on fast local storage (/tmp/migtrace.db) with atomic online
    backup checkpoints (avoiding FUSE/network filesystem SQLite lock issues).
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Generator, List, Optional, Tuple, Union

from migtrace.models import EvolutionReport

SCHEMA_VERSION = "2.0"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repositories (
    name_with_owner TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    name TEXT NOT NULL,
    url TEXT NOT NULL,
    description TEXT DEFAULT '',
    stars INTEGER DEFAULT 0,
    forks INTEGER DEFAULT 0,
    size_kb INTEGER DEFAULT 0,
    is_archived INTEGER DEFAULT 0,
    created_at_gh TEXT DEFAULT '',
    pushed_at TEXT DEFAULT '',
    primary_language TEXT DEFAULT '',
    discovery_source TEXT DEFAULT 'era',
    status TEXT DEFAULT 'Discovered',
    error_reason TEXT DEFAULT '',
    total_commits INTEGER DEFAULT 0,
    root_commit_sha TEXT DEFAULT '',
    repo_head_date TEXT DEFAULT '',
    baseline_commits_per_30d REAL DEFAULT 0.0,
    primary_source_lang TEXT DEFAULT '',
    primary_target_lang TEXT DEFAULT '',
    discovered_at TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS episodes (
    repo_name TEXT PRIMARY KEY,
    source_language TEXT NOT NULL,
    target_language TEXT NOT NULL,
    primary_archetype TEXT NOT NULL,
    cohort_label TEXT NOT NULL,
    cohort_sublabel TEXT DEFAULT '',
    first_migration_date TEXT DEFAULT '',
    last_migration_date TEXT DEFAULT '',
    duration_days REAL DEFAULT 0.0,
    migration_commits_count INTEGER DEFAULT 0,
    total_pairs_count INTEGER DEFAULT 0,
    strangler_pairs_count INTEGER DEFAULT 0,
    consolidation_count INTEGER DEFAULT 0,
    decomposition_count INTEGER DEFAULT 0,
    source_contraction_pct REAL DEFAULT 0.0,
    confidence_avg REAL DEFAULT 0.0,
    test_comigration_rate REAL DEFAULT 0.0,
    agent_commit_share REAL DEFAULT 0.0,
    agent_loc_share REAL DEFAULT 0.0,
    j2k_commit_share REAL DEFAULT 0.0,
    primary_agent TEXT DEFAULT '',
    primary_tool TEXT DEFAULT '',
    has_agent_config_during_migration INTEGER DEFAULT 0,
    migrated_target_files_count INTEGER DEFAULT 0,
    stabilization_30d_touched_pct REAL DEFAULT 0.0,
    stabilization_60d_touched_pct REAL DEFAULT 0.0,
    stabilization_30d_commits INTEGER DEFAULT 0,
    stabilization_60d_commits INTEGER DEFAULT 0,
    reverts_count INTEGER DEFAULT 0,
    human_after_agent_fix_commits INTEGER DEFAULT 0,
    right_censored_30d INTEGER DEFAULT 0,
    right_censored_60d INTEGER DEFAULT 0,
    prs_enriched INTEGER DEFAULT 0,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS migration_commits (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    short_hash TEXT NOT NULL,
    parent_hashes_json TEXT DEFAULT '[]',
    commit_date TEXT NOT NULL,
    author_name TEXT DEFAULT '',
    author_email TEXT DEFAULT '',
    committer_name TEXT DEFAULT '',
    committer_email TEXT DEFAULT '',
    subject TEXT DEFAULT '',
    body TEXT DEFAULT '',
    trailers_json TEXT DEFAULT '{}',
    source_language TEXT DEFAULT '',
    target_language TEXT DEFAULT '',
    source_deleted_loc INTEGER DEFAULT 0,
    target_added_loc INTEGER DEFAULT 0,
    classification TEXT DEFAULT '',
    confidence REAL DEFAULT 0.0,
    files_migrated INTEGER DEFAULT 0,
    includes_tests INTEGER DEFAULT 0,
    is_merge_commit INTEGER DEFAULT 0,
    commit_actor_label TEXT DEFAULT 'human_unattributed',
    detected_agents_json TEXT DEFAULT '[]',
    detected_tools_json TEXT DEFAULT '[]',
    evidence_sources_json TEXT DEFAULT '[]',
    has_agent_config_at_sha INTEGER DEFAULT 0,
    agent_config_files_json TEXT DEFAULT '[]',
    pr_number INTEGER,
    has_migration_intent INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS pull_requests (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    pr_number INTEGER NOT NULL,
    title TEXT DEFAULT '',
    state TEXT DEFAULT '',
    merged_at TEXT DEFAULT '',
    head_ref TEXT DEFAULT '',
    labels_json TEXT DEFAULT '[]',
    pr_actor_pattern TEXT DEFAULT 'human_only',
    pr_detected_agents_json TEXT DEFAULT '[]',
    pr_detected_tools_json TEXT DEFAULT '[]',
    pr_evidence_sources_json TEXT DEFAULT '[]',
    commit_sequence_json TEXT DEFAULT '[]',
    agent_commits INTEGER DEFAULT 0,
    j2k_commits INTEGER DEFAULT 0,
    human_commits INTEGER DEFAULT 0,
    total_commits INTEGER DEFAULT 0,
    pr_author TEXT DEFAULT '',
    pr_body_snippet TEXT DEFAULT '',
    pr_evidence_snippet TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS file_pairs (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    parent_hash TEXT DEFAULT '',
    commit_added TEXT DEFAULT '',
    commit_deleted TEXT DEFAULT '',
    source_language TEXT NOT NULL,
    target_language TEXT NOT NULL,
    source_file TEXT NOT NULL,
    target_file TEXT NOT NULL,
    source_loc INTEGER DEFAULT 0,
    target_loc INTEGER DEFAULT 0,
    match_type TEXT DEFAULT 'same_basename',
    similarity_score REAL DEFAULT 1.0,
    is_test INTEGER DEFAULT 0,
    is_sample INTEGER DEFAULT 0,
    strangler_commit_lag INTEGER DEFAULT 0,
    strangler_days_lag REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS stabilization_commits (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    target_file TEXT NOT NULL,
    migrated_at_commit TEXT NOT NULL,
    migrated_at_date TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    commit_date TEXT NOT NULL,
    days_after_migration REAL NOT NULL,
    author_name TEXT DEFAULT '',
    author_email TEXT DEFAULT '',
    subject TEXT DEFAULT '',
    body TEXT DEFAULT '',
    lines_added INTEGER DEFAULT 0,
    lines_deleted INTEGER DEFAULT 0,
    is_revert INTEGER DEFAULT 0,
    reintroduces_source_lang INTEGER DEFAULT 0,
    actor_label TEXT DEFAULT 'human_unattributed',
    detected_agents_json TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    step_index INTEGER NOT NULL,
    percentile REAL NOT NULL,
    commit_hash TEXT NOT NULL,
    commit_date TEXT NOT NULL,
    total_files INTEGER DEFAULT 0,
    language_files_json TEXT DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_repos_status ON repositories(status);
CREATE INDEX IF NOT EXISTS idx_repos_source ON repositories(discovery_source);
CREATE INDEX IF NOT EXISTS idx_repos_root_sha ON repositories(root_commit_sha);
CREATE INDEX IF NOT EXISTS idx_episodes_cohort ON episodes(cohort_label);
CREATE INDEX IF NOT EXISTS idx_episodes_pair ON episodes(source_language, target_language);
CREATE INDEX IF NOT EXISTS idx_mcommits_repo ON migration_commits(repo_name);
CREATE INDEX IF NOT EXISTS idx_mcommits_actor ON migration_commits(commit_actor_label);
CREATE INDEX IF NOT EXISTS idx_prs_repo ON pull_requests(repo_name);
CREATE INDEX IF NOT EXISTS idx_pairs_repo ON file_pairs(repo_name);
CREATE INDEX IF NOT EXISTS idx_stab_repo ON stabilization_commits(repo_name);
CREATE INDEX IF NOT EXISTS idx_cp_repo ON checkpoints(repo_name);
"""


def init_db(db_path: Union[str, Path]) -> Path:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=60.0)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.executescript(SCHEMA_SQL)
        for alter_sql in (
            "ALTER TABLE repositories ADD COLUMN root_commit_sha TEXT DEFAULT '';",
            "ALTER TABLE migration_commits ADD COLUMN has_migration_intent INTEGER DEFAULT 0;",
            "ALTER TABLE pull_requests ADD COLUMN pr_author TEXT DEFAULT '';",
            "ALTER TABLE pull_requests ADD COLUMN pr_body_snippet TEXT DEFAULT '';",
            "ALTER TABLE pull_requests ADD COLUMN pr_evidence_snippet TEXT DEFAULT '';",
        ):
            try:
                conn.execute(alter_sql)
            except Exception:
                pass
        conn.commit()
    finally:
        conn.close()
    return p


@contextmanager
def get_conn(db_path: Union[str, Path], timeout: float = 60.0) -> Generator[sqlite3.Connection, None, None]:
    init_db(db_path)
    conn = sqlite3.connect(str(db_path), timeout=timeout)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA busy_timeout = 60000;")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def upsert_discovered_repos(db_path: Union[str, Path], repos: List[Dict[str, Any]]) -> int:
    """Insert newly harvested candidate repositories without overwriting already-mined statuses."""
    if not repos:
        return 0
    inserted = 0
    now = datetime.now(timezone.utc).isoformat()
    with get_conn(db_path) as conn:
        for r in repos:
            nwo = r["name_with_owner"]
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO repositories (
                    name_with_owner, owner, name, url, description, stars, forks,
                    size_kb, is_archived, created_at_gh, pushed_at, primary_language,
                    discovery_source, status, discovered_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Discovered', ?, ?)
                """,
                (
                    nwo,
                    r.get("owner") or (nwo.split("/")[0] if "/" in nwo else ""),
                    r.get("name") or (nwo.split("/")[-1] if "/" in nwo else nwo),
                    r.get("url") or f"https://github.com/{nwo}",
                    r.get("description") or "",
                    int(r.get("stars") or 0),
                    int(r.get("forks") or 0),
                    int(r.get("size_kb") or 0),
                    1 if r.get("is_archived") else 0,
                    r.get("created_at_gh") or "",
                    r.get("pushed_at") or "",
                    r.get("primary_language") or "",
                    r.get("discovery_source") or "era",
                    now,
                    now,
                ),
            )
            if cur.rowcount > 0:
                inserted += 1
    return inserted


def fetch_pending_repos(db_path: Union[str, Path], limit: Optional[int] = None) -> List[Dict[str, Any]]:
    with get_conn(db_path) as conn:
        sql = "SELECT * FROM repositories WHERE status = 'Discovered' ORDER BY stars DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]


def mark_repo_status(
    db_path: Union[str, Path],
    repo_name: str,
    status: str,
    error_reason: str = "",
    total_commits: int = 0,
    repo_head_date: str = "",
    baseline_commits_per_30d: float = 0.0,
    primary_source_lang: str = "",
    primary_target_lang: str = "",
) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with get_conn(db_path) as conn:
        conn.execute(
            """
            UPDATE repositories
            SET status = ?, error_reason = ?, total_commits = COALESCE(NULLIF(?, 0), total_commits),
                repo_head_date = COALESCE(NULLIF(?, ''), repo_head_date),
                baseline_commits_per_30d = ?,
                primary_source_lang = ?, primary_target_lang = ?, updated_at = ?
            WHERE name_with_owner = ?
            """,
            (
                status,
                error_reason[:400],
                total_commits,
                repo_head_date,
                baseline_commits_per_30d,
                primary_source_lang,
                primary_target_lang,
                now,
                repo_name,
            ),
        )


def save_confirmed_report(db_path: Union[str, Path], report: EvolutionReport, repo_meta: Optional[Dict[str, Any]] = None) -> None:
    """Persist a confirmed migration EvolutionReport atomically (idempotent upsert)."""
    repo = report.repo_name
    ep = report.episode_summary
    now = datetime.now(timezone.utc).isoformat()

    with get_conn(db_path) as conn:
        # Ensure repository row exists (supports direct single-repo mining without prior harvest)
        owner = repo.split("/")[0] if "/" in repo else "local"
        name = repo.split("/")[-1] if "/" in repo else repo
        conn.execute(
            """
            INSERT INTO repositories (
                name_with_owner, owner, name, url, description, stars, forks,
                discovery_source, status, total_commits, root_commit_sha, repo_head_date,
                baseline_commits_per_30d, primary_source_lang, primary_target_lang, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Migration Confirmed', ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(name_with_owner) DO UPDATE SET
                status = 'Migration Confirmed',
                error_reason = '',
                total_commits = excluded.total_commits,
                root_commit_sha = excluded.root_commit_sha,
                repo_head_date = excluded.repo_head_date,
                baseline_commits_per_30d = excluded.baseline_commits_per_30d,
                primary_source_lang = excluded.primary_source_lang,
                primary_target_lang = excluded.primary_target_lang,
                updated_at = excluded.updated_at
            """,
            (
                repo,
                owner,
                name,
                report.repo_url or f"https://github.com/{repo}",
                (repo_meta or {}).get("description", ""),
                int((repo_meta or {}).get("stars", 0)),
                int((repo_meta or {}).get("forks", 0)),
                (repo_meta or {}).get("discovery_source", "direct"),
                report.total_commits_in_range,
                report.start_ref or "",
                report.repo_head_date,
                report.baseline_commits_per_30d,
                ep.get("source_language", ""),
                ep.get("target_language", ""),
                now,
            ),
        )

        # Upsert episode summary
        conn.execute(
            """
            INSERT OR REPLACE INTO episodes (
                repo_name, source_language, target_language, primary_archetype,
                cohort_label, cohort_sublabel, first_migration_date, last_migration_date,
                duration_days, migration_commits_count, total_pairs_count,
                strangler_pairs_count, consolidation_count, decomposition_count,
                source_contraction_pct, confidence_avg, test_comigration_rate,
                agent_commit_share, agent_loc_share, j2k_commit_share,
                primary_agent, primary_tool, has_agent_config_during_migration,
                migrated_target_files_count, stabilization_30d_touched_pct,
                stabilization_60d_touched_pct, stabilization_30d_commits,
                stabilization_60d_commits, reverts_count, human_after_agent_fix_commits,
                right_censored_30d, right_censored_60d, prs_enriched, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                repo,
                ep.get("source_language", ""),
                ep.get("target_language", ""),
                ep.get("primary_archetype", ""),
                ep.get("cohort_label", "unknown"),
                ep.get("cohort_sublabel", ""),
                ep.get("first_migration_date", ""),
                ep.get("last_migration_date", ""),
                float(ep.get("duration_days", 0.0)),
                int(ep.get("migration_commits_count", 0)),
                int(ep.get("total_pairs_count", 0)),
                int(ep.get("strangler_pairs_count", 0)),
                int(ep.get("consolidation_count", 0)),
                int(ep.get("decomposition_count", 0)),
                float(ep.get("source_contraction_pct", 0.0)),
                float(ep.get("confidence_avg", 0.0)),
                float(ep.get("test_comigration_rate", 0.0)),
                float(ep.get("agent_commit_share", 0.0)),
                float(ep.get("agent_loc_share", 0.0)),
                float(ep.get("j2k_commit_share", 0.0)),
                ep.get("primary_agent", ""),
                ep.get("primary_tool", ""),
                1 if ep.get("has_agent_config_during_migration") else 0,
                int(ep.get("migrated_target_files_count", 0)),
                float(ep.get("stabilization_30d_touched_pct", 0.0)),
                float(ep.get("stabilization_60d_touched_pct", 0.0)),
                int(ep.get("stabilization_30d_commits", 0)),
                int(ep.get("stabilization_60d_commits", 0)),
                int(ep.get("reverts_count", 0)),
                int(ep.get("human_after_agent_fix_commits", 0)),
                1 if ep.get("right_censored_30d") else 0,
                1 if ep.get("right_censored_60d") else 0,
                now,
            ),
        )

        # Replace child tables for this repo cleanly
        for tbl in ("migration_commits", "file_pairs", "stabilization_commits", "checkpoints"):
            conn.execute(f"DELETE FROM {tbl} WHERE repo_name = ?", (repo,))

        for c in report.migration_candidates:
            cid = f"{repo}::{c.commit_hash}"
            first_parent = c.parent_hashes[0] if c.parent_hashes else ""
            conn.execute(
                """
                INSERT OR REPLACE INTO migration_commits (
                    id, repo_name, commit_hash, short_hash, parent_hashes_json,
                    commit_date, author_name, author_email, committer_name, committer_email,
                    subject, body, trailers_json, source_language, target_language,
                    source_deleted_loc, target_added_loc, classification, confidence,
                    files_migrated, includes_tests, is_merge_commit,
                    commit_actor_label, detected_agents_json, detected_tools_json,
                    evidence_sources_json, has_agent_config_at_sha, agent_config_files_json,
                    has_migration_intent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cid, repo, c.commit_hash, c.short_hash, json.dumps(c.parent_hashes),
                    c.commit_date, c.author_name, c.author_email, c.committer_name, c.committer_email,
                    c.subject, c.body[:8000], json.dumps(c.trailers), c.source_language, c.target_language,
                    c.source_deleted_loc, c.target_added_loc, c.classification, c.confidence,
                    len(c.replacement_pairs), 1 if c.includes_tests else 0, 1 if c.is_merge_commit else 0,
                    c.attribution.commit_actor_label,
                    json.dumps(c.attribution.detected_agents),
                    json.dumps(c.attribution.detected_tools),
                    json.dumps(c.attribution.evidence_sources),
                    1 if c.attribution.has_agent_config_at_sha else 0,
                    json.dumps(c.attribution.agent_config_files),
                    1 if c.has_migration_intent else 0,
                ),
            )

            for idx, p in enumerate(c.replacement_pairs):
                pid = f"{repo}::{c.commit_hash}::{idx}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO file_pairs (
                        id, repo_name, commit_hash, parent_hash, commit_added, commit_deleted,
                        source_language, target_language, source_file, target_file,
                        source_loc, target_loc, match_type, similarity_score,
                        is_test, is_sample, strangler_commit_lag, strangler_days_lag
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        pid, repo, c.commit_hash, first_parent,
                        p.commit_added or c.commit_hash, p.commit_deleted or c.commit_hash,
                        p.source_language, p.target_language, p.source_file, p.target_file,
                        p.source_loc, p.target_loc, p.match_type, p.similarity_score,
                        1 if p.is_test else 0, 1 if p.is_sample else 0,
                        p.strangler_commit_lag, p.strangler_days_lag,
                    ),
                )

        for idx, s in enumerate(report.stabilization_commits):
            sid = f"{repo}::{s.commit_hash}::{idx}"
            conn.execute(
                """
                INSERT OR REPLACE INTO stabilization_commits (
                    id, repo_name, target_file, migrated_at_commit, migrated_at_date,
                    commit_hash, commit_date, days_after_migration, author_name, author_email,
                    subject, body, lines_added, lines_deleted, is_revert,
                    reintroduces_source_lang, actor_label, detected_agents_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid, repo, s.target_file, s.migrated_at_commit, s.migrated_at_date,
                    s.commit_hash, s.commit_date, s.days_after_migration,
                    s.author_name, s.author_email, s.subject, s.body[:2000],
                    s.lines_added, s.lines_deleted, 1 if s.is_revert else 0,
                    1 if s.reintroduces_source_lang else 0,
                    s.actor_label, json.dumps(s.detected_agents),
                ),
            )

        for cp in report.checkpoints:
            cpid = f"{repo}::{cp.step_index}"
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints (
                    id, repo_name, step_index, percentile, commit_hash,
                    commit_date, total_files, language_files_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cpid, repo, cp.step_index, cp.percentile, cp.commit_hash,
                    cp.commit_date, cp.total_files, json.dumps(cp.language_files),
                ),
            )


def backup_sqlite_atomic(src_db: Union[str, Path], dst_path: Union[str, Path]) -> Path:
    """Safely snapshot local NVMe SQLite DB to Google Drive using sqlite3 online backup + atomic rename."""
    src_p = Path(src_db)
    dst_p = Path(dst_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_suffix(dst_p.suffix + ".tmp")

    src_conn = sqlite3.connect(str(src_p), timeout=60.0)
    dst_conn = sqlite3.connect(str(tmp_p), timeout=60.0)
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    os.replace(str(tmp_p), str(dst_p))
    return dst_p


def merge_databases(out_db: Union[str, Path], shard_dbs: List[Union[str, Path]]) -> Dict[str, int]:
    """Merge multiple sharded MigTrace SQLite databases cleanly into one authoritative DB.

    Priority on repositories: never overwrite a mined status (e.g. 'Migration Confirmed')
    with 'Discovered' from another shard.
    """
    out_p = init_db(out_db)
    merged_shards = 0
    child_tables = [
        "episodes",
        "migration_commits",
        "pull_requests",
        "file_pairs",
        "stabilization_commits",
        "checkpoints",
    ]

    with get_conn(out_p) as dst:
        for s_path in shard_dbs:
            sp = Path(s_path)
            if not sp.exists() or sp.resolve() == out_p.resolve():
                continue
            dst.execute("ATTACH DATABASE ? AS src_shard", (str(sp),))
            try:
                # Merge repositories: prefer mined rows over 'Discovered' rows
                dst.execute(
                    """
                    INSERT INTO repositories
                    SELECT * FROM src_shard.repositories
                    WHERE 1=1
                    ON CONFLICT(name_with_owner) DO UPDATE SET
                        status = CASE
                            WHEN repositories.status = 'Migration Confirmed' THEN repositories.status
                            WHEN excluded.status != 'Discovered' THEN excluded.status
                            ELSE repositories.status
                        END,
                        error_reason = CASE
                            WHEN repositories.status = 'Migration Confirmed' THEN repositories.error_reason
                            WHEN excluded.status != 'Discovered' THEN excluded.error_reason
                            ELSE repositories.error_reason
                        END,
                        total_commits = MAX(repositories.total_commits, excluded.total_commits),
                        root_commit_sha = COALESCE(NULLIF(excluded.root_commit_sha, ''), repositories.root_commit_sha),
                        repo_head_date = COALESCE(NULLIF(excluded.repo_head_date, ''), repositories.repo_head_date),
                        baseline_commits_per_30d = CASE
                            WHEN excluded.baseline_commits_per_30d > 0 THEN excluded.baseline_commits_per_30d
                            ELSE repositories.baseline_commits_per_30d
                        END,
                        primary_source_lang = COALESCE(NULLIF(excluded.primary_source_lang, ''), repositories.primary_source_lang),
                        primary_target_lang = COALESCE(NULLIF(excluded.primary_target_lang, ''), repositories.primary_target_lang),
                        updated_at = MAX(repositories.updated_at, excluded.updated_at)
                    """
                )
                for tbl in child_tables:
                    dst.execute(f"INSERT OR REPLACE INTO {tbl} SELECT * FROM src_shard.{tbl}")
                dst.commit()
                merged_shards += 1
            finally:
                dst.execute("DETACH DATABASE src_shard")

    stats = get_db_stats(out_p)
    return {
        "shards_merged": merged_shards,
        "repositories": stats["totals"]["repositories"],
        "episodes": stats["totals"]["episodes"],
        "file_pairs": stats["totals"]["file_pairs"],
    }


def get_db_stats(db_path: Union[str, Path]) -> Dict[str, Any]:
    with get_conn(db_path) as conn:
        status_counts = dict(conn.execute("SELECT status, COUNT(*) FROM repositories GROUP BY status").fetchall())
        source_counts = dict(conn.execute("SELECT discovery_source, COUNT(*) FROM repositories GROUP BY discovery_source").fetchall())
        cohort_counts = dict(conn.execute("SELECT cohort_label, COUNT(*) FROM episodes GROUP BY cohort_label").fetchall())
        pair_counts = dict(conn.execute("SELECT source_language || '->' || target_language, COUNT(*) FROM episodes GROUP BY 1 ORDER BY 2 DESC").fetchall())
        agent_counts = dict(conn.execute("SELECT primary_agent, COUNT(*) FROM episodes WHERE primary_agent != '' GROUP BY primary_agent ORDER BY 2 DESC").fetchall())
        archetype_counts = dict(conn.execute("SELECT primary_archetype, COUNT(*) FROM episodes GROUP BY primary_archetype ORDER BY 2 DESC").fetchall())
        totals = {
            "repositories": conn.execute("SELECT COUNT(*) FROM repositories").fetchone()[0],
            "episodes": conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0],
            "migration_commits": conn.execute("SELECT COUNT(*) FROM migration_commits").fetchone()[0],
            "pull_requests": conn.execute("SELECT COUNT(*) FROM pull_requests").fetchone()[0],
            "file_pairs": conn.execute("SELECT COUNT(*) FROM file_pairs").fetchone()[0],
            "stabilization_commits": conn.execute("SELECT COUNT(*) FROM stabilization_commits").fetchone()[0],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "totals": totals,
        "by_status": status_counts,
        "by_discovery_source": source_counts,
        "by_cohort": cohort_counts,
        "by_pair": pair_counts,
        "by_primary_agent": agent_counts,
        "by_archetype": archetype_counts,
    }
