"""Tests for 30-day & 60-day post-migration stabilization, reverts, and human-after-agent tracking."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from migtrace.cochange import stream_repository_commits
from migtrace.stabilization import extract_stabilization_commits


def _git(repo: Path, *args: str, date: str, author: str = "Human <h@x.com>") -> str:
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = date
    env["GIT_COMMITTER_DATE"] = date
    name, email = author.split("<", 1)
    env["GIT_AUTHOR_NAME"] = name.strip()
    env["GIT_AUTHOR_EMAIL"] = email.rstrip(">").strip()
    env["GIT_COMMITTER_NAME"] = name.strip()
    env["GIT_COMMITTER_EMAIL"] = email.rstrip(">").strip()
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def test_stabilization_30d_60d_and_reverts(tmp_path: Path):
    repo = tmp_path / "stab_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main", date="2026-01-01T00:00:00Z")

    (repo / "src").mkdir()
    (repo / "src/Alpha.java").write_text("class Alpha {}\n", encoding="utf-8")
    (repo / "src/Beta.java").write_text("class Beta {}\n", encoding="utf-8")
    _git(repo, "add", ".", date="2026-01-01T00:00:00Z")
    _git(repo, "commit", "-m", "Init Java", date="2026-01-01T00:00:00Z")

    # Day 0 (2026-02-01): Claude migrates Alpha and Beta to Kotlin
    (repo / "src/Alpha.java").unlink()
    (repo / "src/Beta.java").unlink()
    (repo / "src/Alpha.kt").write_text("class Alpha\n", encoding="utf-8")
    (repo / "src/Beta.kt").write_text("class Beta\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-02-01T00:00:00Z")
    _git(
        repo,
        "commit",
        "-m",
        "Migrate Alpha & Beta to Kotlin\n\nCo-Authored-By: Claude <noreply@anthropic.com>",
        date="2026-02-01T00:00:00Z",
    )

    # Day +5 (within 30d): Human fixes nullability crash in Alpha.kt
    (repo / "src/Alpha.kt").write_text("class Alpha { val safe: String? = null }\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-02-06T00:00:00Z")
    _git(repo, "commit", "-m", "Fix NPE in Alpha.kt", date="2026-02-06T00:00:00Z")

    # Day +40 (between 30d and 60d): Revert commit on Beta.kt
    (repo / "src/Beta.kt").write_text("class Beta { /* reverted */ }\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-03-13T00:00:00Z")
    _git(repo, "commit", "-m", "Revert migration bug in Beta", date="2026-03-13T00:00:00Z")

    # Day +95 (outside 60d window — must be excluded)
    (repo / "src/Alpha.kt").write_text("class Alpha { val v = 2 }\n", encoding="utf-8")
    _git(repo, "add", "-A", date="2026-05-07T00:00:00Z")
    _git(repo, "commit", "-m", "Later feature", date="2026-05-07T00:00:00Z")

    candidates, timeline, _ = stream_repository_commits(repo)
    stab, summary = extract_stabilization_commits(
        repo_name="acme/stab_repo",
        source_lang="Java",
        target_lang="Kotlin",
        candidates=candidates,
        commit_timeline=timeline,
        repo_head_date="2026-05-07T00:00:00Z",
        max_window_days=60.0,
    )

    assert len(stab) == 2
    assert summary["migrated_target_files_count"] == 2
    assert summary["stabilization_30d_touched_pct"] == 50.0  # Alpha only
    assert summary["stabilization_60d_touched_pct"] == 100.0  # Alpha + Beta
    assert summary["reverts_count"] == 1
    assert summary["human_after_agent_fix_commits"] == 2
    assert summary["right_censored_30d"] is False
    assert summary["right_censored_60d"] is False
