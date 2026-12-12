"""Offline unit tests for multi-mode GitHub harvester query construction and deduplication."""
from __future__ import annotations

from pathlib import Path

from migtrace.db import get_db_stats
from migtrace.harvester import (
    build_agent_search_queries,
    build_era_queries,
    build_tool_search_queries,
    harvest_candidates,
    parse_pairs_arg,
)


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.headers = {}

    def json(self):
        return self._payload


def test_query_builders():
    pairs = parse_pairs_arg("Java->Kotlin")
    assert pairs == [("Java", "Kotlin")]

    era_q = build_era_queries(pairs, min_stars=5, pushed_after="2025-01-01")
    assert any("language:Kotlin" in q and "pushed:>=2025-01-01" in q and "stars:5..6" in q for _, q in era_q)
    assert any("language:Java Kotlin" in q for _, q in era_q)

    pre_q = build_era_queries(pairs, min_stars=10, created_before="2021-12-31", include_archived=True)
    assert all("archived:false" not in q for _, q in pre_q)
    assert all("created:<=2021-12-31" in q for _, q in pre_q)

    agent_q = build_agent_search_queries(pairs, since_date="2025-01-01")
    assert len(agent_q) <= 30, f"Expected compact OR-batched agent queries, got {len(agent_q)}"
    assert any("Claude" in q and "kotlin" in q for _, _, q in agent_q)
    assert any("junie" in q.lower() for _, _, q in agent_q)
    assert all(q.count(" OR ") <= 5 for _, _, q in agent_q), "GitHub Search allows at most 5 boolean operators"

    tool_q = build_tool_search_queries(pairs)
    assert len(tool_q) <= 30, f"Expected compact OR-batched tool queries, got {len(tool_q)}"
    assert any("J2K" in q for _, _, q in tool_q)
    assert all(q.count(" OR ") <= 5 for _, _, q in tool_q), "GitHub Search allows at most 5 boolean operators"


def test_harvest_mocked_era_and_list(tmp_path: Path):
    db = tmp_path / "migtrace.db"

    def fake_get(url, headers=None, timeout=20):
        return _FakeResp(
            200,
            {
                "items": [
                    {
                        "full_name": "acme/real-app",
                        "name": "real-app",
                        "owner": {"login": "acme"},
                        "html_url": "https://github.com/acme/real-app",
                        "description": "Production Android app",
                        "stargazers_count": 42,
                        "forks_count": 5,
                        "size": 1200,
                        "fork": False,
                        "archived": False,
                        "language": "Kotlin",
                        "pushed_at": "2026-04-01T00:00:00Z",
                    },
                    {
                        "full_name": "spam/awesome-kotlin-tutorials",
                        "name": "awesome-kotlin-tutorials",
                        "owner": {"login": "spam"},
                        "description": "A curated list of tutorials",
                        "stargazers_count": 500,
                        "size": 100,
                        "fork": False,
                        "language": "Kotlin",
                    },
                ]
            },
        )

    res = harvest_candidates(
        db_path=db,
        mode="era",
        pairs=[("Java", "Kotlin")],
        limit=10,
        min_stars=5,
        pushed_after="2025-01-01",
        http_get=fake_get,
    )
    assert res["discovered"] == 1
    assert res["inserted_new"] == 1

    # Mode = list
    lst = tmp_path / "repos.txt"
    lst.write_text("acme/real-app\nhttps://github.com/beta/service.git\n", encoding="utf-8")
    res2 = harvest_candidates(db_path=db, mode="list", repo_list_path=lst, limit=10)
    assert res2["discovered"] == 2
    assert res2["inserted_new"] == 1  # acme/real-app deduplicated

    stats = get_db_stats(db)
    assert stats["totals"]["repositories"] == 2
    assert stats["by_discovery_source"]["era_2025"] == 1
    assert stats["by_discovery_source"]["list"] == 1


def test_agent_commit_search_missing_stars_triggers_repo_lookup(tmp_path: Path):
    db = tmp_path / "agent_commit.db"

    def fake_get(url, headers=None, timeout=20):
        if "/search/commits" in url:
            # Mirrors real GitHub /search/commits response: repository dict omits stargazers_count
            return _FakeResp(
                200,
                {
                    "items": [
                        {"repository": {"full_name": "acme/kotlin-ai-app", "name": "kotlin-ai-app", "fork": False}}
                    ]
                },
            )
        if "/repos/acme/kotlin-ai-app" in url:
            return _FakeResp(
                200,
                {
                    "full_name": "acme/kotlin-ai-app",
                    "name": "kotlin-ai-app",
                    "owner": {"login": "acme"},
                    "html_url": "https://github.com/acme/kotlin-ai-app",
                    "description": "Migrated with Claude",
                    "stargazers_count": 25,
                    "forks_count": 3,
                    "size": 500,
                    "fork": False,
                    "language": "Kotlin",
                },
            )
        return _FakeResp(200, {"items": []})

    res = harvest_candidates(
        db_path=db,
        mode="agent-search",
        pairs=[("Java", "Kotlin")],
        limit=1,
        min_stars=5,
        pushed_after="2025-01-01",
        http_get=fake_get,
        show_progress=False,
    )
    assert res["discovered"] == 1
    assert res["inserted_new"] == 1


def test_star_bracket_disjoint_sharding_on_agent_search(tmp_path: Path):
    def fake_get(url, headers=None, timeout=20):
        if "/search/commits" in url:
            return _FakeResp(
                200,
                {
                    "items": [
                        {"repository": {"full_name": "org/low-stars", "name": "low-stars", "fork": False}},
                        {"repository": {"full_name": "org/mid-stars", "name": "mid-stars", "fork": False}},
                        {"repository": {"full_name": "org/high-stars", "name": "high-stars", "fork": False}},
                    ]
                },
            )
        star_map = {"org/low-stars": 12, "org/mid-stars": 75, "org/high-stars": 420}
        for nwo, st in star_map.items():
            if f"/repos/{nwo}" in url:
                return _FakeResp(
                    200,
                    {
                        "full_name": nwo,
                        "name": nwo.split("/")[1],
                        "owner": {"login": "org"},
                        "html_url": f"https://github.com/{nwo}",
                        "description": "Real Android app",
                        "stargazers_count": st,
                        "forks_count": 2,
                        "size": 500,
                        "fork": False,
                        "language": "Kotlin",
                    },
                )
        return _FakeResp(200, {"items": []})

    r1 = harvest_candidates(tmp_path / "s1.db", mode="agent-search", pairs=[("Java", "Kotlin")], limit=10, min_stars=5, max_stars=30, http_get=fake_get, show_progress=False)
    r2 = harvest_candidates(tmp_path / "s2.db", mode="agent-search", pairs=[("Java", "Kotlin")], limit=10, min_stars=31, max_stars=150, http_get=fake_get, show_progress=False)
    r3 = harvest_candidates(tmp_path / "s3.db", mode="agent-search", pairs=[("Java", "Kotlin")], limit=10, min_stars=151, max_stars=None, http_get=fake_get, show_progress=False)
    assert r1["discovered"] == 1
    assert r2["discovered"] == 1
    assert r3["discovered"] == 1

    # Verify skip_repos prevents redundant metadata lookups
    looked_up = []

    def tracking_get(url, headers=None, timeout=20):
        if "/repos/" in url:
            looked_up.append(url)
        return fake_get(url, headers=headers, timeout=timeout)

    r_skip = harvest_candidates(
        tmp_path / "skip.db",
        mode="agent-search",
        pairs=[("Java", "Kotlin")],
        limit=10,
        min_stars=5,
        http_get=tracking_get,
        show_progress=False,
        skip_repos={"org/low-stars", "org/mid-stars"},
    )
    assert r_skip["discovered"] == 1
    assert len(looked_up) == 1 and "org/high-stars" in looked_up[0]
