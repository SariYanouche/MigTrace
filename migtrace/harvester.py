"""Multi-mode self-contained GitHub candidate harvester for MigTrace.

Modes:
  - era:          Stratified star-band repo search with date bounds (--pushed-after / --created-before)
  - agent-search: Direct GitHub PR & commit search combining coding-agent signatures + target language + migration intent
  - tool-search:  Direct GitHub commit & PR search for deterministic converters (JetBrains J2K, ts-migrate, C2Rust)
  - list:         Import newline-delimited owner/repo list
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import urllib.parse

import requests
from tqdm import tqdm

from migtrace.db import upsert_discovered_repos
from migtrace.languages import normalize_language
from migtrace.scanner import get_github_auth_token

NON_CODE_NAME_PATTERNS = (
    "awesome-", "-awesome", "curated-list", "cheatsheet", "cheat-sheet",
    "leetcode", "study-guide", "learning-notes", "interview", "handbook",
    "30-days", "100-days", "tutorial", "tutorials", "course", "courses",
    "roadmap", "cookbook", "examples", "-example", "example-",
    "-samples", "samples-", "-sample", "sample-", "-demos", "-demo",
)

NON_CODE_DESC_PATTERNS = (
    "curated list", "awesome list", "cheat sheet", "study guide",
    "interview questions", "coding exercises", "lecture notes",
    "sample apps", "sample code", "code samples", "multiple samples",
)

# 22 fine-grained star brackets to break past GitHub's 1,000-results-per-query ceiling for 50k+ harvests
DEFAULT_STAR_BANDS: List[Tuple[int, Optional[int]]] = [
    (8000, None),
    (4000, 7999),
    (2200, 3999),
    (1300, 2199),
    (800, 1299),
    (500, 799),
    (320, 499),
    (220, 319),
    (150, 219),
    (100, 149),
    (70, 99),
    (50, 69),
    (37, 49),
    (28, 36),
    (21, 27),
    (16, 20),
    (12, 15),
    (9, 11),
    (7, 8),
    (5, 6),
    (2, 4),
    (0, 1),
]

# High-volume agent signatures (split into 2 yearly windows to stay under GitHub's 1,000-result cap)
AGENT_HIGH_VOL_TERMS: List[str] = [
    '"Co-Authored-By: Claude"',
    '"Claude Code"',
    '"Co-authored-by: Copilot"',
]

# Lower-volume agent signatures grouped with OR (<= 2 ORs per group, so total <= 4 ORs with intent clause)
AGENT_GROUPED_TERMS: List[str] = [
    '("copilot-swe-agent" OR "198982749+Copilot" OR "223556219+Copilot")',
    '("openai codex" OR "Co-Authored-By: Codex" OR "[codex]")',
    '("cursoragent@cursor.com" OR "Co-Authored-By: Cursor")',
    '("Co-Authored-By: Devin" OR "devin" OR "junie")',
    '("Co-Authored-By: Gemini" OR "gemini-cli" OR "google-labs-jules")',
    '("aider" OR "cline" OR "opencode")',
]

# Flat list preserved for backwards compatibility / documentation
AGENT_SEARCH_TERMS: List[str] = AGENT_HIGH_VOL_TERMS + AGENT_GROUPED_TERMS

# OR-batched deterministic tool queries (<= 3 OR operators each — 4-5x fewer GitHub Search calls, same recall)
TOOL_SEARCH_TERMS_BY_PAIR: Dict[str, List[str]] = {
    "java->kotlin": [
        '("Convert Java File to Kotlin File" OR "Java to Kotlin converter" OR "Kotlin converter") java',
        '("auto-convert" OR "auto-converted" OR "auto convert") kotlin java',
        '("automatically convert" OR "automatically converted" OR "automatic conversion" OR "auto conversion") kotlin',
        '("Automatic Java to Kotlin" OR "Automatic Java -> Kotlin" OR "automated conversion") kotlin',
        '("Android Studio" OR "IntelliJ") ("converted to kotlin" OR "convert to kotlin" OR "java to kotlin")',
        '("converted using IntelliJ" OR "converted with IntelliJ" OR "converted by IntelliJ" OR "ctrl alt shift k") kotlin',
        '("converted using Android Studio" OR "converted with Android Studio" OR "converted by Android Studio") kotlin',
        '("IDE conversion" OR "IDE converter" OR "Cmd+Alt+Shift+K") kotlin',
        '"kotlinize" ("android studio" OR "intellij" OR "auto" OR "j2k")',
    ],
    "javascript->typescript": [
        '("ts-migrate" OR "flow-to-ts" OR "TSFixMe") typescript',
    ],
    "c->rust": [
        '("c2rust" OR "corrode") rust',
    ],
}

# Era-sliced high-volume J2K terms to break past GitHub's 1,000-results-per-query cap without query bloat
J2K_WINDOWED_TERMS: List[Tuple[str, List[str]]] = [
    (
        '"J2K" kotlin',
        [
            "2024-01-01..2027-03-31",
            "2020-01-01..2023-12-31",
            "2016-01-01..2019-12-31",
        ],
    ),
    (
        '("auto-convert" OR "convert to kotlin") ("android studio" OR "intellij" OR "J2K")',
        [
            "2022-01-01..2027-03-31",
            "2016-01-01..2021-12-31",
        ],
    ),
]


def parse_pairs_arg(pairs_str: Optional[str]) -> List[Tuple[str, str]]:
    if not pairs_str:
        return [("Java", "Kotlin")]
    out: List[Tuple[str, str]] = []
    for raw in pairs_str.split(","):
        raw = raw.strip()
        if "->" in raw:
            s, t = raw.split("->", 1)
            out.append((normalize_language(s.strip()), normalize_language(t.strip())))
    return out or [("Java", "Kotlin")]


def build_era_queries(
    pairs: List[Tuple[str, str]],
    min_stars: int = 5,
    max_stars: Optional[int] = None,
    pushed_after: Optional[str] = None,
    created_before: Optional[str] = None,
    include_archived: bool = False,
) -> List[Tuple[str, str]]:
    """Build stratified (label, query) tuples for GitHub /search/repositories."""
    bands: List[Tuple[int, Optional[int]]] = []
    for b_min, b_max in DEFAULT_STAR_BANDS:
        lo = max(b_min, min_stars)
        hi = min(b_max, max_stars) if (b_max is not None and max_stars is not None) else (b_max if max_stars is None else max_stars)
        if hi is None or lo <= hi:
            bands.append((lo, hi))
    if not bands:
        bands = [(min_stars, max_stars)]

    extra = []
    if not include_archived:
        extra.append("archived:false")
    if pushed_after:
        extra.append(f"pushed:>={pushed_after}")
    if created_before:
        extra.append(f"created:<={created_before}")
    extra.append("fork:false")
    suffix = " ".join(extra)

    queries: List[Tuple[str, str]] = []
    seen_targets = sorted({tgt for _, tgt in pairs})
    for tgt in seen_targets:
        for lo, hi in bands:
            star_clause = f"stars:>={lo}" if hi is None else f"stars:{lo}..{hi}"
            queries.append((tgt, f"{star_clause} language:{tgt} {suffix}".strip()))

    for src, tgt in pairs:
        if src.lower() == tgt.lower():
            continue
        for lo, hi in bands:
            star_clause = f"stars:>={lo}" if hi is None else f"stars:{lo}..{hi}"
            queries.append((f"{src}+{tgt}", f"{star_clause} language:{src} {tgt} {suffix}".strip()))

    return queries


def build_agent_search_queries(
    pairs: List[Tuple[str, str]],
    since_date: str = "2025-01-01",
) -> List[Tuple[str, str, str]]:
    """Build compact OR-batched (endpoint_type, label, query) tuples (~24 queries vs 160, same recall)."""
    high_vol_windows = [
        "2026-01-01..2027-03-31",
        "2025-01-01..2025-12-31",
    ]
    single_window = f">={since_date}" if since_date else ">=2025-01-01"
    if since_date and since_date > "2025-12-31":
        high_vol_windows = [single_window]

    queries: List[Tuple[str, str, str]] = []
    for src, tgt in pairs:
        tgt_low = tgt.lower()
        # High-volume agents split by year (<= 3 OR operators per query)
        for win in high_vol_windows:
            for term in AGENT_HIGH_VOL_TERMS:
                cm_q = f"committer-date:{win} {term} {tgt_low} (migrate OR convert OR rewrite)"
                queries.append(("commits", f"commit:{src}->{tgt}", cm_q))
                pr_q = f"is:pr is:merged created:{win} {term} {tgt_low} (migrate OR convert OR rewrite OR port)"
                queries.append(("issues", f"pr:{src}->{tgt}", pr_q))
        # Lower-volume agents OR-batched in a single >=since_date window (<= 4 OR operators per query)
        for group in AGENT_GROUPED_TERMS:
            cm_q = f"committer-date:{single_window} {group} {tgt_low} (migrate OR convert OR rewrite)"
            queries.append(("commits", f"commit:{src}->{tgt}", cm_q))
            pr_q = f"is:pr is:merged created:{single_window} {group} {tgt_low} (migrate OR convert OR rewrite)"
            queries.append(("issues", f"pr:{src}->{tgt}", pr_q))
    return queries


def build_tool_search_queries(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str, str]]:
    queries: List[Tuple[str, str, str]] = []
    for src, tgt in pairs:
        key = f"{src.lower()}->{tgt.lower()}"
        terms = TOOL_SEARCH_TERMS_BY_PAIR.get(key, [f'"convert to {tgt.lower()}"'])
        for term in terms:
            queries.append(("commits", f"tool:{src}->{tgt}", term))
            queries.append(("issues", f"tool_pr:{src}->{tgt}", f"is:pr is:merged {term}"))
        if key == "java->kotlin":
            for term, windows in J2K_WINDOWED_TERMS:
                for win in windows:
                    queries.append(("commits", f"tool:{src}->{tgt}", f"committer-date:{win} {term}"))
                    queries.append(("issues", f"tool_pr:{src}->{tgt}", f"is:pr is:merged created:{win} {term}"))
    return queries


def _is_non_code_repo(name: str, desc: str) -> bool:
    nl = (name or "").lower()
    dl = (desc or "").lower()
    return any(p in nl for p in NON_CODE_NAME_PATTERNS) or any(p in dl for p in NON_CODE_DESC_PATTERNS)


_SESSION = requests.Session()
_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
_SESSION.mount("https://", _ADAPTER)


def _github_get(
    url: str,
    extra_accept: Optional[str] = None,
    http_get: Optional[Callable[..., Any]] = None,
    timeout: int = 20,
) -> Optional[Dict[str, Any]]:
    token = get_github_auth_token()
    headers = {
        "Accept": extra_accept or "application/vnd.github+json",
        "User-Agent": "MigTrace-Research-Harvester",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    getter = http_get or _SESSION.get
    for attempt in range(5):
        try:
            resp = getter(url, headers=headers, timeout=timeout)
        except Exception:
            if http_get is not None:
                raise
            time.sleep(min(20, 2 ** attempt) + random.uniform(0.5, 2.0))
            continue
        if resp.status_code == 200:
            if http_get is None:
                rem = resp.headers.get("X-RateLimit-Remaining")
                if rem is not None and str(rem).isdigit() and int(rem) <= 1:
                    reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0") or 0)
                    wait_s = max(2, reset_ts - int(time.time()) + 1) if reset_ts else 5
                    time.sleep(min(wait_s, 62))
            return resp.json()
        if resp.status_code in (403, 429):
            retry_after = int(resp.headers.get("Retry-After", "0") or 0)
            reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0") or 0)
            wait_s = max(retry_after, max(2, reset_ts - int(time.time()) + 1)) if reset_ts else max(retry_after, 12)
            time.sleep(min(wait_s, 65) + random.uniform(1.0, 4.5))
            continue
        return None
    return None


def _fetch_repos_graphql_batch(
    nwos: List[str],
    discovery_source: str,
    max_repo_size_mb: int,
    in_star_bounds: Callable[[int], bool],
    chunk_size: int = 35,
    timeout: int = 25,
) -> Optional[List[Dict[str, Any]]]:
    """Fetch metadata for up to 35 repos in ONE GraphQL call (~35x fewer GitHub calls than REST)."""
    token = get_github_auth_token()
    if not token or not nwos:
        return None

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "User-Agent": "MigTrace-Research-Harvester",
    }
    results: List[Dict[str, Any]] = []

    for i in range(0, len(nwos), chunk_size):
        chunk = nwos[i : i + chunk_size]
        parts: List[str] = []
        for idx, nwo in enumerate(chunk):
            if "/" not in nwo or '"' in nwo or "\\" in nwo or "\n" in nwo:
                continue
            owner, name = nwo.split("/", 1)
            parts.append(
                f'r{idx}: repository(owner: "{owner}", name: "{name}") {{ '
                "nameWithOwner name owner { login } url description stargazerCount "
                "forkCount diskUsage isFork isArchived createdAt pushedAt primaryLanguage { name } }"
            )
        if not parts:
            continue
        gql = "query { " + " ".join(parts) + " }"

        payload = None
        for attempt in range(4):
            try:
                resp = _SESSION.post(
                    "https://api.github.com/graphql",
                    headers=headers,
                    json={"query": gql},
                    timeout=timeout,
                )
            except Exception:
                time.sleep(2 + attempt * 2)
                continue
            if resp.status_code == 200:
                payload = resp.json()
                break
            if resp.status_code in (403, 429):
                retry_after = int(resp.headers.get("Retry-After", "0") or 0)
                reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0") or 0)
                wait_s = max(retry_after, max(2, reset_ts - int(time.time()) + 1)) if reset_ts else 15
                time.sleep(min(wait_s, 65) + random.uniform(1.0, 3.5))
                continue
            return None  # Non-retryable -> fall back to REST

        if not payload or not isinstance(payload.get("data"), dict):
            return None

        for node in payload["data"].values():
            if not node or not isinstance(node, dict):
                continue
            rest_like = {
                "full_name": node.get("nameWithOwner"),
                "name": node.get("name") or "",
                "owner": {"login": (node.get("owner") or {}).get("login", "")},
                "html_url": node.get("url") or "",
                "description": node.get("description") or "",
                "stargazers_count": node.get("stargazerCount") or 0,
                "forks_count": node.get("forkCount") or 0,
                "size": node.get("diskUsage") or 0,
                "fork": bool(node.get("isFork")),
                "archived": bool(node.get("isArchived")),
                "created_at": node.get("createdAt") or "",
                "pushed_at": node.get("pushedAt") or "",
                "language": (node.get("primaryLanguage") or {}).get("name", ""),
            }
            rec = _item_to_repo_record(rest_like, discovery_source, max_repo_size_mb)
            if rec and in_star_bounds(rec["stars"]):
                results.append(rec)

    return results


def _item_to_repo_record(item: Dict[str, Any], discovery_source: str, max_repo_size_mb: int) -> Optional[Dict[str, Any]]:
    full_name = item.get("full_name")
    if not full_name or item.get("fork"):
        return None
    size_kb = int(item.get("size") or 0)
    if max_repo_size_mb > 0 and size_kb > max_repo_size_mb * 1024:
        return None
    if _is_non_code_repo(item.get("name", ""), item.get("description") or ""):
        return None
    return {
        "name_with_owner": full_name,
        "owner": (item.get("owner") or {}).get("login", full_name.split("/")[0]),
        "name": item.get("name", full_name.split("/")[-1]),
        "url": item.get("html_url", f"https://github.com/{full_name}"),
        "description": item.get("description") or "",
        "stars": int(item.get("stargazers_count") or 0),
        "forks": int(item.get("forks_count") or 0),
        "size_kb": size_kb,
        "is_archived": bool(item.get("archived")),
        "created_at_gh": item.get("created_at") or "",
        "pushed_at": item.get("pushed_at") or "",
        "primary_language": item.get("language") or "",
        "discovery_source": discovery_source,
    }


def harvest_candidates(
    db_path: Path,
    mode: str = "era",
    pairs: Optional[List[Tuple[str, str]]] = None,
    limit: int = 1000,
    min_stars: int = 5,
    max_stars: Optional[int] = None,
    max_repo_size_mb: int = 250,
    pushed_after: Optional[str] = None,
    created_before: Optional[str] = None,
    include_archived: bool = False,
    repo_list_path: Optional[Path] = None,
    http_get: Optional[Callable[..., Any]] = None,
    on_batch: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    show_progress: bool = True,
    persist_to_db: bool = True,
    skip_repos: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """Run a harvesting pass and persist deduplicated candidates into migtrace.db.

    If on_batch is provided, streams each page's newly discovered repos immediately
    (enabling parallel producer-consumer mining while harvesting).
    """
    pairs = pairs or [("Java", "Kotlin")]
    collected: Dict[str, Dict[str, Any]] = {}
    total_inserted = 0

    def _emit_batch(batch: List[Dict[str, Any]]) -> None:
        nonlocal total_inserted
        if not batch:
            return
        if persist_to_db:
            total_inserted += upsert_discovered_repos(db_path, batch)
        if on_batch is not None:
            on_batch(batch)

    if mode == "list":
        if not repo_list_path or not Path(repo_list_path).exists():
            raise ValueError("--repo-list file is required for mode='list'")
        batch: List[Dict[str, Any]] = []
        for raw in Path(repo_list_path).read_text(encoding="utf-8").splitlines():
            nwo = raw.strip().removeprefix("https://github.com/").removesuffix(".git").strip("/")
            if "/" in nwo and nwo not in collected:
                rec = {"name_with_owner": nwo, "discovery_source": "list"}
                collected[nwo] = rec
                batch.append(rec)
                if len(collected) >= limit:
                    break
        _emit_batch(batch)
        return {"discovered": len(collected), "inserted_new": total_inserted}

    if mode == "era":
        src_tag = (
            "era_pre_llm"
            if (created_before and created_before <= "2022-10-31")
            else ("era_2025" if (pushed_after and pushed_after >= "2025-01-01") else "era")
        )
        queries = build_era_queries(
            pairs=pairs,
            min_stars=min_stars,
            max_stars=max_stars,
            pushed_after=pushed_after,
            created_before=created_before,
            include_archived=include_archived,
        )
        pbar = tqdm(
            total=limit,
            desc=f"Harvest [{src_tag}]",
            unit="repo",
            dynamic_ncols=True,
            leave=True,
            disable=not show_progress,
        )
        try:
            for q_idx, (_, q) in enumerate(queries, 1):
                if len(collected) >= limit:
                    break
                for page in range(1, 11):
                    if len(collected) >= limit:
                        break
                    url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&sort=stars&order=desc&per_page=100&page={page}"
                    data = _github_get(url, http_get=http_get)
                    items = (data or {}).get("items", [])
                    if not items:
                        break
                    page_batch: List[Dict[str, Any]] = []
                    for item in items:
                        rec = _item_to_repo_record(item, src_tag, max_repo_size_mb)
                        if rec and rec["name_with_owner"] not in collected:
                            collected[rec["name_with_owner"]] = rec
                            page_batch.append(rec)
                            if len(collected) >= limit:
                                break
                    if page_batch:
                        _emit_batch(page_batch)
                        pbar.update(len(page_batch))
                    pbar.set_postfix(q=f"{q_idx}/{len(queries)}", pg=page, found=len(collected), refresh=False)
                    if http_get is None:
                        time.sleep(2.1)
                    if len(items) < 100:
                        break
        finally:
            pbar.close()

    elif mode in ("agent-search", "tool-search"):
        src_tag = "agent_search" if mode == "agent-search" else "tool_search"
        queries = (
            build_agent_search_queries(pairs, since_date=pushed_after or "2025-01-01")
            if mode == "agent-search"
            else build_tool_search_queries(pairs)
        )
        eff_min_stars = min_stars if min_stars > 0 else 0
        seen_repo_names: Set[str] = set(skip_repos) if skip_repos else set()

        def _in_star_bounds(stars: int) -> bool:
            if stars < eff_min_stars:
                return False
            if max_stars is not None and stars > max_stars:
                return False
            return True

        def _fetch_repo_meta(nwo: str) -> Optional[Dict[str, Any]]:
            meta = _github_get(f"https://api.github.com/repos/{nwo}", http_get=http_get)
            if not meta:
                return None
            rec = _item_to_repo_record(meta, src_tag, max_repo_size_mb)
            if rec and _in_star_bounds(rec["stars"]):
                return rec
            return None

        pbar = tqdm(
            total=len(queries),
            desc=f"Harvest [{src_tag}]",
            unit="q",
            dynamic_ncols=True,
            leave=True,
            disable=not show_progress,
        )
        try:
            with ThreadPoolExecutor(max_workers=6) as meta_pool:
                for endpoint, _, q in queries:
                    if len(collected) >= limit:
                        break
                    for page in range(1, 11):
                        if len(collected) >= limit:
                            break
                        if endpoint == "commits":
                            url = f"https://api.github.com/search/commits?q={urllib.parse.quote(q)}&per_page=100&page={page}"
                            data = _github_get(url, extra_accept="application/vnd.github.cloak-preview+json", http_get=http_get)
                        else:
                            url = f"https://api.github.com/search/issues?q={urllib.parse.quote(q)}&per_page=100&page={page}"
                            data = _github_get(url, http_get=http_get)

                        items = (data or {}).get("items", [])
                        if not items:
                            if http_get is None:
                                time.sleep(2.1)
                            break

                        page_batch: List[Dict[str, Any]] = []
                        to_lookup: List[str] = []

                        for item in items:
                            repo_obj = item.get("repository")
                            if repo_obj and isinstance(repo_obj, dict):
                                nwo = repo_obj.get("full_name")
                                if nwo and nwo not in seen_repo_names:
                                    seen_repo_names.add(nwo)
                                    # GitHub /search/commits embeds a minimal repository object WITHOUT stargazers_count!
                                    if "stargazers_count" not in repo_obj and (eff_min_stars > 0 or max_stars is not None):
                                        to_lookup.append(nwo)
                                    else:
                                        rec = _item_to_repo_record(repo_obj, src_tag, max_repo_size_mb)
                                        if rec and _in_star_bounds(rec["stars"]):
                                            collected[nwo] = rec
                                            page_batch.append(rec)
                            else:
                                repo_url = item.get("repository_url") or ""
                                if "/repos/" in repo_url:
                                    nwo = repo_url.split("/repos/", 1)[1].strip("/")
                                    if nwo and nwo not in seen_repo_names:
                                        seen_repo_names.add(nwo)
                                        to_lookup.append(nwo)

                        # GraphQL batch lookup (35 repos per HTTP request) when live; REST fallback for mocks/errors
                        if to_lookup and len(collected) < limit:
                            batch_recs = (
                                _fetch_repos_graphql_batch(to_lookup, src_tag, max_repo_size_mb, _in_star_bounds)
                                if http_get is None
                                else None
                            )
                            resolved = batch_recs if batch_recs is not None else meta_pool.map(_fetch_repo_meta, to_lookup)
                            for rec in resolved:
                                if rec and rec["name_with_owner"] not in collected:
                                    collected[rec["name_with_owner"]] = rec
                                    page_batch.append(rec)
                                    if len(collected) >= limit:
                                        break

                        if page_batch:
                            _emit_batch(page_batch)
                        pbar.set_postfix(found=f"{len(collected)}/{limit}", pg=page, seen=len(seen_repo_names), refresh=False)
                        if http_get is None:
                            time.sleep(2.1)
                        if len(items) < 100:
                            break
                    pbar.update(1)
        finally:
            pbar.close()
    else:
        raise ValueError(f"Unsupported harvest mode: {mode}")

    return {"discovered": len(collected), "inserted_new": total_inserted}
