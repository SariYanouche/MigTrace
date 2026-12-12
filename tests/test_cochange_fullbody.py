"""Tests for full-body (%b) commit streaming, trailer parsing, and direct + Strangler Java->Kotlin matching."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from migtrace.cochange import stream_repository_commits


def _git(repo: Path, *args: str, date: str = "2026-03-01T12:00:00Z", author: str = "Alice <alice@example.com>") -> str:
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = date
    env["GIT_COMMITTER_DATE"] = date
    name, email = author.split("<", 1)
    env["GIT_AUTHOR_NAME"] = name.strip()
    env["GIT_AUTHOR_EMAIL"] = email.rstrip(">").strip()
    env["GIT_COMMITTER_NAME"] = name.strip()
    env["GIT_COMMITTER_EMAIL"] = email.rstrip(">").strip()
    res = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        env=env,
    )
    return res.stdout.strip()


def test_fullbody_trailers_and_java_to_kotlin_matching(tmp_path: Path):
    repo = tmp_path / "sample_j2k"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    # Commit 1: Initial Java source + test
    (repo / "src" / "main" / "java" / "com" / "acme").mkdir(parents=True)
    (repo / "src" / "test" / "java" / "com" / "acme").mkdir(parents=True)
    (repo / "src/main/java/com/acme/AuthService.java").write_text("public class AuthService { int x = 1; }\n", encoding="utf-8")
    (repo / "src/main/java/com/acme/TokenStore.java").write_text("public class TokenStore { int y = 2; }\n", encoding="utf-8")
    (repo / "src/test/java/com/acme/AuthServiceTest.java").write_text("public class AuthServiceTest {}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Initial Java codebase", date="2026-01-10T10:00:00Z")

    # Commit 2: Direct replacement + test co-migration with multiline Claude Code Co-Authored-By body
    (repo / "src" / "main" / "kotlin" / "com" / "acme").mkdir(parents=True)
    (repo / "src" / "test" / "kotlin" / "com" / "acme").mkdir(parents=True)
    (repo / "src/main/java/com/acme/AuthService.java").unlink()
    (repo / "src/test/java/com/acme/AuthServiceTest.java").unlink()
    (repo / "src/main/kotlin/com/acme/AuthService.kt").write_text("class AuthService { val x: Int = 1 }\n", encoding="utf-8")
    (repo / "src/test/kotlin/com/acme/AuthServiceTest.kt").write_text("class AuthServiceTest\n", encoding="utf-8")
    _git(repo, "add", "-A")
    multiline_msg = (
        "Migrate AuthService and tests to Kotlin\n\n"
        "Converted AuthService with idiomatic val properties.\n"
        "Generated with [Claude Code](https://claude.com/claude-code)\n\n"
        "Co-Authored-By: Claude <noreply@anthropic.com>"
    )
    _git(repo, "commit", "-m", multiline_msg, date="2026-02-01T12:00:00Z")

    # Commit 3: Strangler Fig step 1 (add Kotlin TokenStore while Java still exists)
    (repo / "src/main/kotlin/com/acme/TokenStore.kt").write_text("class TokenStore { val y: Int = 2 }\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Add Kotlin TokenStore alongside Java", date="2026-02-05T12:00:00Z")

    # Commit 4: Strangler Fig step 2 (delete legacy Java TokenStore 4 days later)
    (repo / "src/main/java/com/acme/TokenStore.java").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "Remove legacy Java TokenStore", date="2026-02-09T12:00:00Z")

    candidates, timeline, velocity = stream_repository_commits(repo)

    assert len(timeline) == 4
    assert velocity > 0.0
    assert len(candidates) == 2

    # First candidate: direct replacement + full body + Claude trailer + test co-migration
    c_direct = candidates[0]
    assert c_direct.subject == "Migrate AuthService and tests to Kotlin"
    assert "Co-Authored-By: Claude <noreply@anthropic.com>" in c_direct.body
    assert "Co-Authored-By" in c_direct.trailers
    assert c_direct.attribution.commit_actor_label == "explicit_agent_trailer"
    assert "Claude Code" in c_direct.attribution.detected_agents
    assert c_direct.includes_tests is True
    assert len(c_direct.parent_hashes) == 1
    pair_targets = {p.target_file for p in c_direct.replacement_pairs}
    assert "src/main/kotlin/com/acme/AuthService.kt" in pair_targets
    assert "src/test/kotlin/com/acme/AuthServiceTest.kt" in pair_targets

    # Second candidate: Strangler Fig across commits 3 -> 4
    c_strangler = candidates[1]
    assert any(p.target_file == "src/main/kotlin/com/acme/TokenStore.kt" and p.strangler_commit_lag > 0 for p in c_strangler.replacement_pairs)
