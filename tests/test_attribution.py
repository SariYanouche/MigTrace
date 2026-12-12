"""Tests for 3-level attribution: commit signals, point-in-time config, mixed PRs, and episode cohorts."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess

from migtrace.attribution import (
    assign_episode_cohort,
    check_agent_config_at_commit,
    classify_commit,
    classify_pr_collaboration,
)
from migtrace.models import MigrationCandidate


def _git(repo: Path, *args: str, date: str = "2021-05-01T12:00:00Z") -> str:
    env = dict(os.environ)
    env["GIT_AUTHOR_DATE"] = date
    env["GIT_COMMITTER_DATE"] = date
    env["GIT_AUTHOR_NAME"] = "Dev"
    env["GIT_AUTHOR_EMAIL"] = "dev@example.com"
    env["GIT_COMMITTER_NAME"] = "Dev"
    env["GIT_COMMITTER_EMAIL"] = "dev@example.com"
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    ).stdout.strip()


def test_commit_level_signals_and_infra_bot_exclusion():
    # Agent author
    a1 = classify_commit("copilot-swe-agent[bot]", "198982749+Copilot@users.noreply.github.com", subject="Migrate to Kotlin")
    assert a1.commit_actor_label == "explicit_agent_author"
    assert "Copilot SWE" in a1.detected_agents

    # Agent Co-Authored-By trailer (JetBrains Junie)
    a2 = classify_commit("Alice", "alice@dev.io", subject="Convert util", body="Co-Authored-By: JetBrains Junie <junie@jetbrains.com>")
    assert a2.commit_actor_label == "explicit_agent_trailer"
    assert "JetBrains Junie" in a2.detected_agents

    # Deterministic JetBrains J2K
    a3 = classify_commit("Bob", "bob@dev.io", subject="Auto-convert User.java to Kotlin using IntelliJ J2K")
    assert a3.commit_actor_label == "explicit_j2k_tool"
    assert "JetBrains_J2K" in a3.detected_tools

    # Dependabot must NOT be flagged as a coding agent
    a4 = classify_commit("dependabot[bot]", "49699333+dependabot[bot]@users.noreply.github.com", subject="Bump kotlin from 1.9 to 2.0")
    assert a4.commit_actor_label == "human_unattributed"
    assert a4.detected_agents == []


def test_point_in_time_agent_config_no_future_leakage(tmp_path: Path):
    repo = tmp_path / "pit_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    # 2021 commit: NO CLAUDE.md
    (repo / "App.kt").write_text("fun main() {}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "2021 migration", date="2021-06-01T10:00:00Z")
    sha_2021 = _git(repo, "rev-parse", "HEAD")

    # 2026 commit: CLAUDE.md added 5 years later
    (repo / "CLAUDE.md").write_text("# Claude instructions\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "Add CLAUDE.md", date="2026-04-01T10:00:00Z")
    sha_2026 = _git(repo, "rev-parse", "HEAD")

    has_2021, files_2021 = check_agent_config_at_commit(repo, sha_2021)
    has_2026, files_2026 = check_agent_config_at_commit(repo, sha_2026)

    assert has_2021 is False and files_2021 == []
    assert has_2026 is True and "CLAUDE.md" in files_2026


def test_pr_collaboration_patterns_mixed_commits():
    # Agent initiates, human fixes before merge
    pr_mixed = classify_pr_collaboration(
        head_ref="feature/migrate-auth",
        labels=[],
        pr_title="Migrate auth module to Kotlin",
        pr_body="",
        pr_commits=[
            {"author_name": "Alice", "author_email": "a@x.com", "subject": "Convert auth", "body": "Co-Authored-By: Claude <noreply@anthropic.com>"},
            {"author_name": "Alice", "author_email": "a@x.com", "subject": "Fix ktlint warnings", "body": ""},
        ],
    )
    assert pr_mixed["pr_actor_pattern"] == "agent_then_human"
    assert pr_mixed["commit_sequence"] == ["agent", "human"]
    assert pr_mixed["agent_commits"] == 1 and pr_mixed["human_commits"] == 1

    # Interleaved: agent -> human -> agent
    pr_inter = classify_pr_collaboration(
        head_ref="claude/migrate-db",
        labels=["claude-code"],
        pr_title="DB migration",
        pr_body="",
        pr_commits=[
            {"author_name": "Alice", "author_email": "a@x.com", "subject": "Step 1", "body": "Co-Authored-By: Claude <noreply@anthropic.com>"},
            {"author_name": "Alice", "author_email": "a@x.com", "subject": "Human tweak", "body": ""},
            {"author_name": "Alice", "author_email": "a@x.com", "subject": "Step 2", "body": "Co-Authored-By: Claude <noreply@anthropic.com>"},
        ],
    )
    assert pr_inter["pr_actor_pattern"] == "human_agent_interleaved"
    assert pr_inter["commit_sequence"] == ["agent", "human", "agent"]


def _mk_cand(sha: str, date: str, loc: int, attr_actor: str, agents=None, tools=None, has_cfg=False) -> MigrationCandidate:
    c = MigrationCandidate(
        commit_hash=sha,
        short_hash=sha[:8],
        parent_hashes=["p0"],
        commit_date=date,
        author_name="Dev",
        author_email="dev@x.com",
        committer_name="Dev",
        committer_email="dev@x.com",
        subject="mig",
        body="",
        source_deleted_loc=loc,
        target_added_loc=loc,
    )
    c.attribution.commit_actor_label = attr_actor
    c.attribution.detected_agents = agents or []
    c.attribution.detected_tools = tools or []
    c.attribution.has_agent_config_at_sha = has_cfg
    return c


def test_episode_5_bucket_cohort_assignment():
    # 1. Pre-LLM human
    ep_human = assign_episode_cohort([_mk_cand("a1", "2020-08-12T00:00:00Z", 100, "human_unattributed")])
    assert ep_human["cohort_label"] == "pre_llm_human"

    # 2. Deterministic J2K
    ep_j2k = assign_episode_cohort([_mk_cand("j1", "2021-03-01T00:00:00Z", 100, "explicit_j2k_tool", tools=["JetBrains_J2K"])])
    assert ep_j2k["cohort_label"] == "deterministic_j2k"

    # 3. Agent dominant (>=80% LOC)
    ep_agent = assign_episode_cohort([
        _mk_cand("c1", "2026-02-01T00:00:00Z", 450, "explicit_agent_trailer", agents=["Claude Code"]),
        _mk_cand("c2", "2026-02-02T00:00:00Z", 50, "human_unattributed"),
    ])
    assert ep_agent["cohort_label"] == "agent_dominant"
    assert ep_agent["primary_agent"] == "Claude Code"
    assert ep_agent["agent_loc_share"] == 0.9

    # 4. Human-agent collaborative (<80% LOC)
    ep_collab = assign_episode_cohort([
        _mk_cand("m1", "2026-03-01T00:00:00Z", 100, "explicit_agent_trailer", agents=["Codex"]),
        _mk_cand("m2", "2026-03-02T00:00:00Z", 200, "human_unattributed"),
    ])
    assert ep_collab["cohort_label"] == "human_agent_collab"

    # 5. Recent unattributed with Tier-2 config present
    ep_recent = assign_episode_cohort([_mk_cand("r1", "2026-05-01T00:00:00Z", 100, "human_unattributed", has_cfg=True)])
    assert ep_recent["cohort_label"] == "recent_unattributed"
    assert ep_recent["cohort_sublabel"] == "with_agent_config"


def test_hardened_v2_attribution_guards():
    # 1. Copilot Code Review bot (175728472) & Apply suggestion from @Copilot must NOT be flagged as coding agent
    rev_bot = classify_commit(
        "SessionHero01",
        "180888785+SessionHero01@users.noreply.github.com",
        subject="Remove jackson (#1948)",
        body="* Apply suggestion from @Copilot\n\nCo-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>",
        commit_date="2026-02-17T10:00:00Z",
    )
    assert rev_bot.commit_actor_label == "human_unattributed"
    assert rev_bot.detected_agents == []

    # Copilot App/CLI (223556219) IS a real coding agent
    cli_bot = classify_commit(
        "Dev",
        "dev@example.com",
        subject="Migrate module to Kotlin",
        body="Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>",
        commit_date="2026-06-25T10:00:00Z",
    )
    assert cli_bot.commit_actor_label == "explicit_agent_trailer"
    assert "Copilot SWE" in cli_bot.detected_agents

    # 2. Temporal plausibility guard: pre-2023 human named Claude must NOT be AI agent
    pre_2023 = classify_commit(
        "Claude Hangui",
        "claude@example.com",
        subject="Convert to Kotlin",
        body="Co-Authored-By: Claude <claude@anthropic.com>",
        commit_date="2021-05-10T12:00:00Z",
    )
    assert pre_2023.commit_actor_label == "human_unattributed"
    assert pre_2023.detected_agents == []

    # 3. Upgraded JetBrains J2K signals (Android Studio shortcut + Automatic Java to Kotlin)
    j2k_shortcut = classify_commit("Dev", "d@x.com", subject=":building_construction: Press ctrl alt shift K")
    assert j2k_shortcut.commit_actor_label == "explicit_j2k_tool"
    j2k_auto = classify_commit("Dev", "d@x.com", subject="[RuntimePermissions] Automatic Java -> Kotlin conversion")
    assert j2k_auto.commit_actor_label == "explicit_j2k_tool"

    # 4. Episode dilution guard: 19 human commits + 1 late Claude commit (<20%) -> legacy_with_late_agent
    cands_diluted = [_mk_cand(f"h{i}", "2020-05-01T00:00:00Z", 10, "human_unattributed") for i in range(19)]
    cands_diluted.append(_mk_cand("a1", "2026-12-01T00:00:00Z", 10, "explicit_agent_trailer", agents=["Claude Code"]))
    ep_diluted = assign_episode_cohort(cands_diluted)
    assert ep_diluted["cohort_label"] == "legacy_with_late_agent"
    assert ep_diluted["cohort_sublabel"] == "pre_llm_origin"

    # 5. Pair-weighted primary_agent: 59-file Codex PR beats 1-file Cursor trailer
    c_codex = _mk_cand("c_codex", "2026-06-20T00:00:00Z", 1, "human_unattributed")
    c_codex.files_migrated = 59
    c_cursor = _mk_cand("c_cursor", "2026-06-21T00:00:00Z", 1, "explicit_agent_trailer", agents=["Cursor"])
    c_cursor.files_migrated = 1
    prs = [
        {"pr_number": 246, "pr_actor_pattern": "agent_pr_unattributed_commits", "pr_detected_agents": ["Codex"], "pr_detected_tools": []},
        {"pr_number": 258, "pr_actor_pattern": "human_agent_interleaved", "pr_detected_agents": ["Codex", "Cursor"], "pr_detected_tools": []},
    ]
    ep_weighted = assign_episode_cohort([c_codex, c_cursor], pr_records=prs, commit_to_pr={"c_codex": 246, "c_cursor": 258})
    assert ep_weighted["primary_agent"] == "Codex"
    assert ep_weighted["cohort_label"] == "agent_dominant"

    # 6. J2K negation guard, AI-skill guard, and flexible auto-convert phrasing
    neg_pr = classify_pr_collaboration(
        head_ref="feat/kotlin",
        labels=[],
        pr_title="Migrate Android part to Kotlin",
        pr_body="Migration was done manually, not via Java to Kotlin converter to avoid issues.",
        pr_commits=[],
    )
    assert neg_pr["pr_detected_tools"] == []

    skill_cm = classify_commit("Dev", "d@x.com", subject="chore: add Java to Kotlin migration skill (j2k)")
    assert skill_cm.detected_tools == []

    auto_cm = classify_commit("Dev", "d@x.com", subject="Issue #405: Auto-convert user agent files to kotlin.")
    assert auto_cm.commit_actor_label == "explicit_j2k_tool"
    assert "JetBrains_J2K" in auto_cm.detected_tools
