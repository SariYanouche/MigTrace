"""End-to-end tests for SQLite persistence, PR enrichment, atomic backup, and static JSON export."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

from migtrace.campaign import enrich_confirmed_prs
from migtrace.db import backup_sqlite_atomic, get_conn, get_db_stats, save_confirmed_report
from migtrace.evolution import analyze_repository
from migtrace.exporter import export_static_bundle


def _git(repo: Path, *args: str, date: str) -> str:
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = date
    env["GIT_COMMITTER_DATE"] = date
    env["GIT_AUTHOR_NAME"] = "Alice Dev"
    env["GIT_AUTHOR_EMAIL"] = "alice@example.com"
    env["GIT_COMMITTER_NAME"] = "Alice Dev"
    env["GIT_COMMITTER_EMAIL"] = "alice@example.com"
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


class _FakeResp:
    def __init__(self, status_code: int, payload):
        self.status_code = status_code
        self._payload = payload
        self.headers = {}

    def json(self):
        return self._payload


def test_end_to_end_db_pr_enrich_backup_and_json_export(tmp_path: Path):
    # Create a realistic synthetic Java -> Kotlin migration repo
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main", date="2025-12-01T00:00:00Z")

    (repo / "src" / "main" / "java" / "app").mkdir(parents=True)
    for i in range(12):
        (repo / f"src/main/java/app/Module{i}.java").write_text(f"public class Module{i} {{ int v = {i}; }}\n", encoding="utf-8")
    _git(repo, "add", ".", date="2025-12-01T00:00:00Z")
    _git(repo, "commit", "-m", "Initial 12 Java modules", date="2025-12-01T00:00:00Z")

    # Migrate all 12 files across 2 commits (1 Claude, 1 human fixup)
    (repo / "src" / "main" / "kotlin" / "app").mkdir(parents=True)
    for i in range(10):
        (repo / f"src/main/java/app/Module{i}.java").unlink()
        (repo / f"src/main/kotlin/app/Module{i}.kt").write_text(f"class Module{i} {{ val v = {i} }}\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-02-01T12:00:00Z")
    _git(
        repo,
        "commit",
        "-m",
        "Migrate core modules to Kotlin\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        date="2026-02-01T12:00:00Z",
    )

    for i in range(10, 12):
        (repo / f"src/main/java/app/Module{i}.java").unlink()
        (repo / f"src/main/kotlin/app/Module{i}.kt").write_text(f"class Module{i} {{ val v = {i} }}\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-02-02T12:00:00Z")
    _git(repo, "commit", "-m", "Finish remaining modules", date="2026-02-02T12:00:00Z")

    # Follow-up fix +10 days later
    (repo / "src/main/kotlin/app/Module0.kt").write_text("class Module0 { val v = 99 }\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-02-12T12:00:00Z")
    _git(repo, "commit", "-m", "Fix bug in Module0", date="2026-02-12T12:00:00Z")

    report = analyze_repository(
        repo_dir=repo,
        repo_name="acme/demo_repo",
        target_pairs=[("Java", "Kotlin")],
        min_commits=2,
        min_files=5,
    )
    assert report.primary_migration_pair is not None
    assert report.primary_migration_pair["source_language"] == "Java"
    assert report.primary_migration_pair["target_language"] == "Kotlin"
    assert report.primary_migration_pair["file_replacements_count"] == 12

    db = tmp_path / "local.db"
    save_confirmed_report(db, report, repo_meta={"stars": 88, "discovery_source": "agent_search"})

    # Verify RefactoringMiner handoff columns (parent_hash populated in file_pairs)
    with get_conn(db) as conn:
        pair_rows = conn.execute("SELECT * FROM file_pairs WHERE repo_name = 'acme/demo_repo'").fetchall()
        assert len(pair_rows) == 12
        assert all(r["parent_hash"] for r in pair_rows)

    # Mocked Level-2 PR enrichment
    def fake_pr_get(url, headers=None, timeout=20):
        if "/commits?" in url:
            return _FakeResp(
                200,
                [
                    {"commit": {"author": {"name": "Alice Dev", "email": "alice@example.com"}, "committer": {"name": "Alice Dev", "email": "alice@example.com"}, "message": "Migrate core\n\nCo-Authored-By: Claude <noreply@anthropic.com>"}},
                    {"commit": {"author": {"name": "Alice Dev", "email": "alice@example.com"}, "committer": {"name": "Alice Dev", "email": "alice@example.com"}, "message": "Finish remaining"}},
                ],
            )
        if "/pulls" in url:
            return _FakeResp(
                200,
                [{"number": 42, "title": "Migrate to Kotlin", "state": "closed", "merged_at": "2026-02-02T15:00:00Z", "head": {"ref": "claude/j2k"}, "labels": [{"name": "claude"}]}],
            )
        return _FakeResp(404, {})

    drive_backup = tmp_path / "drive" / "migtrace.db"
    enr = enrich_confirmed_prs(db, drive_sync_path=drive_backup, http_get=fake_pr_get)
    assert enr["repos_enriched"] == 1
    assert enr["prs_stored"] == 1
    assert drive_backup.exists()

    # Verify atomic backup integrity
    stats = get_db_stats(drive_backup)
    assert stats["totals"]["episodes"] == 1
    assert stats["totals"]["pull_requests"] == 1
    assert stats["totals"]["file_pairs"] == 12
    assert stats["totals"]["stabilization_commits"] == 1

    # Export static JSON bundle
    out_dir = tmp_path / "dist_data"
    exp = export_static_bundle(drive_backup, out_dir)
    assert exp["episodes_exported"] == 1

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    index = json.loads((out_dir / "repos_index.json").read_text(encoding="utf-8"))
    detail = json.loads((out_dir / "episodes" / "acme__demo_repo.json").read_text(encoding="utf-8"))

    assert manifest["schema_version"] == "2.0"
    assert len(index) == 1
    assert index[0]["repo"] == "acme/demo_repo"
    assert len(index[0]["root_commit_sha"]) == 40
    assert index[0]["prs_enriched"] is True
    assert len(detail["pull_requests"]) == 1
    assert detail["pull_requests"][0]["pr_actor_pattern"] == "agent_then_human"
    assert len(detail["file_pairs"]) == 12
    assert len(detail["stabilization_commits"]) == 1
