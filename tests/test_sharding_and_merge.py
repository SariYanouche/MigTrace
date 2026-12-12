"""Tests for deterministic zero-overlap sharding and multi-shard SQLite merging."""
from __future__ import annotations

from pathlib import Path

from migtrace.campaign import belongs_to_shard
from migtrace.db import get_conn, get_db_stats, mark_repo_status, merge_databases, upsert_discovered_repos


def test_deterministic_sharding_zero_overlap_and_complete_coverage():
    repos = [f"org{i}/repo_{i}" for i in range(500)]
    k = 4
    assigned = [set() for _ in range(k)]
    for r in repos:
        hits = [s for s in range(k) if belongs_to_shard(r, s, k)]
        assert len(hits) == 1, f"{r} assigned to {hits}"
        assigned[hits[0]].add(r)

    # Every shard gets roughly ~125 repos and union == full set
    assert set().union(*assigned) == set(repos)
    for s in range(k):
        assert 90 <= len(assigned[s]) <= 160


def test_merge_databases_preserves_mined_status_over_discovered(tmp_path: Path):
    shard0 = tmp_path / "shard_0.db"
    shard1 = tmp_path / "shard_1.db"
    merged = tmp_path / "merged.db"

    queue_repos = [
        {"name_with_owner": "acme/repoA", "stars": 50, "discovery_source": "agent_search"},
        {"name_with_owner": "acme/repoB", "stars": 80, "discovery_source": "era_2025"},
    ]
    upsert_discovered_repos(shard0, queue_repos)
    upsert_discovered_repos(shard1, queue_repos)

    # Shard 0 mines repoA -> Migration Confirmed; repoB stays Discovered
    mark_repo_status(shard0, "acme/repoA", status="Migration Confirmed", total_commits=200, primary_source_lang="Java", primary_target_lang="Kotlin")
    # Shard 1 mines repoB -> Polyglot (Static); repoA stays Discovered
    mark_repo_status(shard1, "acme/repoB", status="Polyglot (Static)", total_commits=120)

    res = merge_databases(merged, [shard0, shard1])
    assert res["shards_merged"] == 2
    assert res["repositories"] == 2

    with get_conn(merged) as conn:
        rows = dict(conn.execute("SELECT name_with_owner, status FROM repositories").fetchall())
    assert rows["acme/repoA"] == "Migration Confirmed"
    assert rows["acme/repoB"] == "Polyglot (Static)"


def test_cli_run_mine_merge_dispatch(tmp_path: Path):
    from migtrace.cli import main

    db = tmp_path / "cli_test.db"
    drv = tmp_path / "drv_test.db"
    rc_run = main([
        "run", "--db", str(db), "--pairs", "Java->Kotlin", "--workers", "2",
        "--agent-limit", "0", "--era-recent-limit", "0", "--tool-limit", "0", "--era-prellm-limit", "0",
        "--timeout", "60", "--drive-sync", str(drv),
    ])
    assert rc_run == 0
    assert drv.exists()

    rc_mine = main([
        "mine", "--db", str(db), "--pairs", "Java->Kotlin", "--workers", "2",
        "--shard-index", "0", "--shard-total", "2", "--timeout", "60",
    ])
    assert rc_mine == 0

    merged = tmp_path / "merged.db"
    rc_merge = main(["merge", "--out", str(merged), str(db), str(drv)])
    assert rc_merge == 0
    assert merged.exists()
