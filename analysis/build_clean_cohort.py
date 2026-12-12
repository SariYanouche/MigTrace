"""Clean, align (v2.3 J2K guards), deduplicate, and lock the MigTrace v2 dataset.

Deterministic, rule-based cleaning pipeline (zero ad-hoc manual overrides):
  1. Single authoritative screened SQLite source: `data/migtrace_screened.db`
     (100% PR-enriched, uniform thresholds: stars>=5, commits 30..50k, files>=25,
      java+kotlin>=15, pairs>=5).
  2. Hard-fork / clone deduplication by `root_commit_sha`:
     Canonical repo winner = max(stars), tie-break max(migration_commits_count),
     min(created_at_gh), lexicographic repo_name.
  3. Uniform v2.3+ JetBrains J2K alignment across ALL canonical migration commits & PRs:
     - Applies negation-prefix guard (rejects "not via Java to Kotlin converter", etc.),
       AI-skill context guard (rejects "Java to Kotlin migration skill", etc.),
       Kotlin-extension-function guard (rejects "to Kotlin extension"), and
       non-Java converter guard (rejects ".NET/C# to Kotlin converter").
     - Uses flexible `auto-convert ... to kotlin` / `automatically convert ... to kotlin`
       matching uniformly across all repository records.
  4. Pre-2023 temporal plausibility guard for AI coding agents:
     - Scrubs explicit AI-agent commit labels dated < 2023-01-01.
     - Scrubs PR-level AI-agent attribution when NO linked migration commit is >= 2023-01-01.
  5. Pair-weighted + commit-weighted 8-cohort classification (synchronized with MigTrace v2.3):
     - agent_dominant          : valid agent signal & max(eff_cmt_share, eff_pair_share, loc_share) >= 0.80
     - human_agent_collab      : valid agent signal & 0.20 <= max(eff_cmt_share, eff_pair_share) < 0.80
     - deterministic_j2k       : not dominant/collab agent & valid J2K signal & max(eff_j2k_cmt_share, eff_j2k_pair_share) >= 0.20
     - legacy_with_late_agent  : 0 < max(eff_cmt_share, eff_pair_share) < 0.20 (quarantined from collab!)
     - legacy_with_partial_j2k : 0 < max(eff_j2k_cmt_share, eff_j2k_pair_share) < 0.20 (still supplies explicit J2K commits/pairs!)
     - pre_llm_human           : no agent/J2K signal & last_migration_date <= 2022-10-31
     - recent_unattributed     : no agent/J2K signal & last_migration_date >= 2025-01-01
     - transition_2022_2024    : no agent/J2K signal & 2022-11-01 <= last_migration_date <= 2024-12-31
  6. Honest post-migration stabilization recomputation from raw `stabilization_commits`:
     - True human-after-agent and agent-after-agent 60d follow-up commit counts on explicit agent files.
     - File-level non-censored 30d/60d touch, bugfix, and revert indicators for all canonical file pairs,
       recording both strict commit-explicit and effective (commit+PR) actor labels.
  7. Generates deterministic stratified validation samples (N=50 and N=100, seed=20270310)
     and writes SHA-256 checksums to `LOCK_MANIFEST.json`.

Usage:
    python scripts/build_clean_cohort.py
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DB = REPO_ROOT / "data" / "migtrace_screened.db"
LOCK_DIR = REPO_ROOT / "data" / "clean_locked"

AGENT_MIN_DATE = "2023-01-01"
PRE_LLM_CUTOFF = "2022-10-31"
RECENT_START = "2025-01-01"
AGENT_DOMINANT_SHARE = 0.80
AGENT_COLLAB_MIN_SHARE = 0.20
AGENT_COLLAB_MIN_PAIR_SHARE = 0.05
J2K_MIN_SHARE = 0.20
VALIDATION_SEED = 20270310

# Hardened v2.3+ JetBrains J2K regex:
# - Excludes "to Kotlin extension" (Kotlin extension functions, not IDE extensions)
# - Excludes ".NET / C# to Kotlin converter"
# - Includes flexible "auto-convert <words> to kotlin" / "automatically convert <words> to kotlin"
J2K_TOOL_RE = re.compile(
    r"(\bj2k\b"
    r"|convert\s+java\s+file\s+to\s+kotlin\s+file"
    r"|java[- ]to[- ]kotlin\s+(?:converter|tool|plugin)\b"
    r"|(?:intellij|android\s+studio|ide)\s+kotlin\s+converter"
    r"|\bkotlin\s+converter\b"
    r"|auto[- ]?convert(?:ed|ing|s)?\s+(?:[\w.`'/-]+\s+){0,4}(?:from\s+java|java\s+to\s+kotlin|to\s+kotlin|by\s+(?:intellij|android\s+studio|ide|j2k))"
    r"|automatica?l?ly?\s+conver(?:t|ted|ting|sion)\s+(?:[\w.`'/-]+\s+){0,4}(?:from\s+java|java\s+to\s+kotlin|to\s+kotlin)"
    r"|automatic(?:ally)?\s+java\s*(?:to|->|→)\s*kotlin"
    r"|ctrl[\s+\-]*alt[\s+\-]*shift[\s+\-]*k\b"
    r"|(?:cmd|command)[\s+\-]*(?:opt|option|alt)[\s+\-]*shift[\s+\-]*k\b"
    r"|ide\s+(?:auto[- ]?)?conver(?:t|ted|sion|ter)"
    r"|intellij(?:\s+idea)?\s+(?:auto[- ]?)?convert(?:ed|er|ing)?"
    r"|android\s+studio\s+(?:auto[- ]?)?convert(?:ed|er|ing)?"
    r"|converted\s+(?:[\w.`'/-]+\s+){0,4}(?:automatically\s+)?(?:(?:from\s+java\s+)?to\s+kotlin\s+)?(?:using|via|with|by)\s+(?:the\s+)?(?:intellij(?:\s+idea)?|android\s+studio|ide|j2k))",
    re.IGNORECASE,
)

_TOOL_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|without|instead\s+of|rather\s+than|avoid(?:ing)?|don't\s+use|did\s+not\s+use|didn't\s+use)"
    r"(?:\s+(?:using|via|with|by|the))?\s*$",
    re.IGNORECASE,
)
_J2K_AI_SKILL_CONTEXT_RE = re.compile(
    r"\b(?:java\s+to\s+kotlin\s+migration\s+skill|j2k\s+(?:migration\s+)?skill|claude\s+skill|agent\s+skill)\b",
    re.IGNORECASE,
)
_NON_JAVA_CONVERTER_RE = re.compile(
    r"\b(?:d?not\s+net|\.net|dotnet|c#|csharp|swift|objc|objective-c|python|typescript|dart)\s+to\s+kotlin\s+converter\b",
    re.IGNORECASE,
)

BUGFIX_RE = re.compile(
    r"\b(fix(es|ed|ing)?|bug(fix)?|crash|npe|nullpointer|null\s*safety|revert(ed|ing)?|error|broken|hotfix|patch|regression)\b",
    re.IGNORECASE,
)


def match_j2k(text: str, disallow_bare_j2k: bool = False) -> Optional[re.Match[str]]:
    """Match JetBrains J2K while rejecting negations, AI skills, and non-Java converters.

    When `disallow_bare_j2k=True` (for repositories that explicitly define a project-local
    Java-to-Kotlin AI-agent skill), bare 'J2K' shorthand without explicit IDE/converter
    qualifiers is rejected to prevent AI-skill shorthand false positives.
    """
    if not text:
        return None
    if _J2K_AI_SKILL_CONTEXT_RE.search(text):
        return None
    if _NON_JAVA_CONVERTER_RE.search(text):
        return None
    for m in J2K_TOOL_RE.finditer(text):
        if disallow_bare_j2k and m.group(0).strip().lower() == "j2k":
            continue
        prefix = text[max(0, m.start() - 48) : m.start()]
        if _TOOL_NEGATION_PREFIX_RE.search(prefix):
            continue
        return m
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jlist(raw: Optional[str]) -> List[Any]:
    if not raw:
        return []
    try:
        v = json.loads(raw)
        return v if isinstance(v, list) else []
    except Exception:
        return []


def parse_dt(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    global SOURCE_DB, LOCK_DIR
    ap = argparse.ArgumentParser(description="Clean, deduplicate, and lock canonical MigTrace cohorts.")
    ap.add_argument("--db", type=Path, default=SOURCE_DB, help="Path to screened SQLite DB")
    ap.add_argument("--out-dir", type=Path, default=LOCK_DIR, help="Output directory for locked CSVs")
    args = ap.parse_args()
    SOURCE_DB = args.db.resolve()
    LOCK_DIR = args.out_dir.resolve()
    if not SOURCE_DB.exists():
        raise FileNotFoundError(f"Merged v2 database not found: {SOURCE_DB}")
    LOCK_DIR.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(f"file:{SOURCE_DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    # ------------------------------------------------------------------
    # 1. Load episodes & hard-fork deduplicate by root_commit_sha
    # ------------------------------------------------------------------
    ep_rows: List[Dict[str, Any]] = []
    for r in conn.execute(
        """
        SELECT e.*,
               r.owner, r.name, r.url, r.description, r.stars, r.forks, r.size_kb,
               r.is_archived, r.created_at_gh, r.pushed_at, r.primary_language,
               r.discovery_source, r.total_commits, r.root_commit_sha,
               r.repo_head_date, r.baseline_commits_per_30d
        FROM episodes e
        JOIN repositories r ON r.name_with_owner = e.repo_name
        """
    ):
        ep_rows.append(dict(r))

    by_root: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in ep_rows:
        key = e["root_commit_sha"] or f"__missing__:{e['repo_name']}"
        by_root[key].append(e)

    canonical_eps: List[Dict[str, Any]] = []
    dropped_clones_log: List[Dict[str, Any]] = []
    for root_sha, cluster in sorted(by_root.items()):
        ordered = sorted(
            cluster,
            key=lambda x: (
                -int(x["stars"] or 0),
                -int(x["migration_commits_count"] or 0),
                str(x["created_at_gh"] or "9999"),
                str(x["repo_name"]),
            ),
        )
        winner = ordered[0]
        canonical_eps.append(winner)
        if len(ordered) > 1:
            dropped_clones_log.append(
                {
                    "root_commit_sha": root_sha,
                    "kept_repo": winner["repo_name"],
                    "kept_stars": winner["stars"],
                    "kept_raw_cohort": winner["cohort_label"],
                    "dropped_repos": [
                        {
                            "repo_name": d["repo_name"],
                            "stars": d["stars"],
                            "raw_cohort": d["cohort_label"],
                            "raw_primary_agent": d["primary_agent"],
                        }
                        for d in ordered[1:]
                    ],
                }
            )

    canonical_set: Set[str] = {e["repo_name"] for e in canonical_eps}
    ep_by_repo: Dict[str, Dict[str, Any]] = {e["repo_name"]: e for e in canonical_eps}

    # ------------------------------------------------------------------
    # 2. Clean migration_commits (temporal guard + v2.3+ J2K alignment)
    # ------------------------------------------------------------------
    # Pre-scan canonical commits & PRs to detect repos defining a local J2K AI-agent skill
    # so bare "J2K" shorthand in subsequent commits is not misattributed to IntelliJ J2K.
    j2k_ai_skill_repos: Set[str] = set()
    for r in conn.execute("SELECT repo_name, subject, body FROM migration_commits"):
        rn = r["repo_name"]
        if rn in canonical_set and _J2K_AI_SKILL_CONTEXT_RE.search(f"{r['subject'] or ''}\n{r['body'] or ''}"):
            j2k_ai_skill_repos.add(rn)
    for r in conn.execute("SELECT repo_name, title, pr_body_snippet, pr_evidence_snippet FROM pull_requests"):
        rn = r["repo_name"]
        if rn in canonical_set and _J2K_AI_SKILL_CONTEXT_RE.search(
            f"{r['title'] or ''}\n{r['pr_body_snippet'] or ''}\n{r['pr_evidence_snippet'] or ''}"
        ):
            j2k_ai_skill_repos.add(rn)

    scrubbed_commits_log: List[Dict[str, Any]] = []
    j2k_upgraded_commits_log: List[Dict[str, Any]] = []
    j2k_scrubbed_commits_log: List[Dict[str, Any]] = []
    repo_commits: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cmt_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pr_mig_commits: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)

    for r in conn.execute("SELECT * FROM migration_commits"):
        rn = r["repo_name"]
        if rn not in canonical_set:
            continue
        c = dict(r)
        dt10 = (c["commit_date"] or "")[:10]
        raw_lbl = c["commit_actor_label"]
        raw_agents = jlist(c["detected_agents_json"])
        raw_tools = jlist(c["detected_tools_json"])

        clean_lbl = raw_lbl
        clean_agents = list(raw_agents)
        clean_tools = list(raw_tools)

        # Temporal guard for AI coding agents
        if raw_lbl in ("explicit_agent_trailer", "explicit_agent_author") and dt10 < AGENT_MIN_DATE:
            clean_lbl = "human_unattributed"
            clean_agents = []
            scrubbed_commits_log.append(
                {
                    "repo_name": rn,
                    "commit_hash": c["commit_hash"],
                    "commit_date": c["commit_date"],
                    "author_name": c["author_name"],
                    "author_email": c["author_email"],
                    "raw_actor_label": raw_lbl,
                    "raw_agents": raw_agents,
                    "reason": f"pre_{AGENT_MIN_DATE}_temporal_impossibility",
                }
            )

        # Re-verify or upgrade JetBrains_J2K with uniform v2.3+ rules (+ repo AI-skill guard)
        full_txt = f"{c.get('subject') or ''}\n{c.get('body') or ''}"
        has_v23_j2k = match_j2k(full_txt, disallow_bare_j2k=(rn in j2k_ai_skill_repos)) is not None
        if clean_lbl == "explicit_j2k_tool" and not has_v23_j2k:
            clean_lbl = "human_unattributed"
            clean_tools = [t for t in clean_tools if t != "JetBrains_J2K"]
            j2k_scrubbed_commits_log.append(
                {
                    "repo_name": rn,
                    "commit_hash": c["commit_hash"],
                    "commit_date": c["commit_date"],
                    "subject": (c.get("subject") or "")[:120],
                    "reason": "failed_v23_j2k_precision_guard",
                }
            )
        elif clean_lbl == "human_unattributed" and has_v23_j2k:
            clean_lbl = "explicit_j2k_tool"
            if "JetBrains_J2K" not in clean_tools:
                clean_tools.append("JetBrains_J2K")
            j2k_upgraded_commits_log.append(
                {
                    "repo_name": rn,
                    "commit_hash": c["commit_hash"],
                    "commit_date": c["commit_date"],
                    "subject": (c.get("subject") or "")[:120],
                }
            )

        c["clean_actor_label"] = clean_lbl
        c["clean_detected_agents"] = clean_agents
        c["clean_detected_tools"] = clean_tools
        repo_commits[rn].append(c)
        cmt_lookup[(rn, c["commit_hash"])] = c
        if c["pr_number"] is not None:
            pr_mig_commits[(rn, int(c["pr_number"]))].append(c)

    # ------------------------------------------------------------------
    # 3. Clean pull_requests (temporal guard + v2.3+ J2K alignment)
    # ------------------------------------------------------------------
    scrubbed_prs_log: List[Dict[str, Any]] = []
    j2k_scrubbed_prs_log: List[Dict[str, Any]] = []
    j2k_upgraded_prs_log: List[Dict[str, Any]] = []
    clean_prs: List[Dict[str, Any]] = []
    repo_valid_agent_prs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    repo_valid_j2k_prs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    valid_agent_pr_nums: Dict[str, Set[int]] = defaultdict(set)
    valid_j2k_pr_nums: Dict[str, Set[int]] = defaultdict(set)

    for r in conn.execute("SELECT * FROM pull_requests"):
        rn = r["repo_name"]
        if rn not in canonical_set:
            continue
        p = dict(r)
        pnum = int(p["pr_number"])
        linked_migs = pr_mig_commits.get((rn, pnum), [])
        linked_dates = sorted({(m["commit_date"] or "")[:10] for m in linked_migs if m["commit_date"]})
        max_linked_mig_date = linked_dates[-1] if linked_dates else ""

        raw_ag = jlist(p["pr_detected_agents_json"])
        raw_tools = jlist(p["pr_detected_tools_json"])
        raw_pat = p["pr_actor_pattern"]

        clean_ag = list(raw_ag)
        clean_tools = list(raw_tools)
        clean_pat = raw_pat
        scrub_reason = ""

        # Agent temporal plausibility guard
        if raw_ag:
            if not max_linked_mig_date or max_linked_mig_date < AGENT_MIN_DATE:
                clean_ag = []
                clean_pat = "human_only"
                scrub_reason = (
                    f"no_linked_migration_commit_ge_{AGENT_MIN_DATE} "
                    f"(max_linked_mig_date={max_linked_mig_date or 'none'}, merged_at={str(p['merged_at'])[:10]})"
                )
                scrubbed_prs_log.append(
                    {
                        "repo_name": rn,
                        "pr_number": pnum,
                        "title": p["title"],
                        "merged_at": p["merged_at"],
                        "raw_pattern": raw_pat,
                        "raw_agents": raw_ag,
                        "linked_mig_commits": len(linked_migs),
                        "max_linked_mig_date": max_linked_mig_date,
                        "reason": scrub_reason,
                    }
                )

        # Uniform v2.3+ J2K check across PR title + body snippet + stored evidence snippet + linked commits
        pr_text = "\n".join(
            [
                p.get("title") or "",
                p.get("pr_body_snippet") or "",
                p.get("pr_evidence_snippet") or "",
            ]
        )
        linked_has_j2k = any(m["clean_actor_label"] == "explicit_j2k_tool" for m in linked_migs)
        pr_text_has_j2k = match_j2k(pr_text, disallow_bare_j2k=(rn in j2k_ai_skill_repos)) is not None

        if "JetBrains_J2K" in clean_tools and not (linked_has_j2k or pr_text_has_j2k):
            clean_tools = [t for t in clean_tools if t != "JetBrains_J2K"]
            if clean_pat in ("j2k_only", "j2k_then_human") and not clean_ag:
                clean_pat = "human_only"
            reason_j2k = "failed_v23_j2k_precision_guard"
            scrub_reason = f"{scrub_reason}; {reason_j2k}".strip("; ")
            j2k_scrubbed_prs_log.append(
                {
                    "repo_name": rn,
                    "pr_number": pnum,
                    "title": p.get("title") or "",
                    "evidence": (p.get("pr_evidence_snippet") or "")[:180],
                    "reason": reason_j2k,
                }
            )
        elif not clean_ag and "JetBrains_J2K" not in clean_tools and (linked_has_j2k or pr_text_has_j2k):
            clean_tools.append("JetBrains_J2K")
            if clean_pat == "human_only":
                clean_pat = "j2k_only" if (linked_migs and all(m["clean_actor_label"] == "explicit_j2k_tool" for m in linked_migs)) else "j2k_then_human"
            j2k_upgraded_prs_log.append(
                {
                    "repo_name": rn,
                    "pr_number": pnum,
                    "title": (p.get("title") or "")[:120],
                }
            )

        p["clean_pr_actor_pattern"] = clean_pat
        p["clean_pr_detected_agents_json"] = json.dumps(clean_ag)
        p["clean_pr_detected_tools_json"] = json.dumps(clean_tools)
        p["linked_mig_commits_count"] = len(linked_migs)
        p["max_linked_mig_date"] = max_linked_mig_date
        p["scrubbed_reason"] = scrub_reason
        clean_prs.append(p)

        # Only propagate PR-level agent attribution to unattributed migration commits when
        # the PR itself carries a PR-level agent marker (branch, pr_body, label, author) OR
        # 100% of its commits are agent-authored (agent_only squash PR). This eliminates
        # side-commit spillover from unrelated agent commits in mixed multi-commit PRs.
        pr_ev_srcs = jlist(p.get("pr_evidence_sources_json"))
        has_pr_level_agent_signal = bool(pr_ev_srcs) or (clean_pat == "agent_only")
        if clean_ag:
            repo_valid_agent_prs[rn].append(p)
            if has_pr_level_agent_signal:
                valid_agent_pr_nums[rn].add(pnum)
        if clean_tools:
            repo_valid_j2k_prs[rn].append(p)
            valid_j2k_pr_nums[rn].add(pnum)

    # ------------------------------------------------------------------
    # 4. File-level pairs & honest stabilization recomputation
    # ------------------------------------------------------------------
    # Also compute actual file-pair count per (repo, commit_hash) for exact pair-weighting
    pair_count_by_cmt: Counter = Counter()
    file_first_mig: Dict[Tuple[str, str], Dict[str, Any]] = {}
    clean_file_pairs_raw: List[Dict[str, Any]] = []

    for r in conn.execute("SELECT * FROM file_pairs"):
        rn = r["repo_name"]
        if rn not in canonical_set:
            continue
        fp = dict(r)
        chash = fp["commit_hash"]
        pair_count_by_cmt[(rn, chash)] += 1

        c = cmt_lookup.get((rn, chash))
        dt_str = c["commit_date"] if c else ""
        dt10 = (dt_str or "")[:10]
        strict_lbl = c["clean_actor_label"] if c else "human_unattributed"
        ag_list = list(c["clean_detected_agents"]) if c else []
        pnum = int(c["pr_number"]) if (c and c["pr_number"] is not None) else None

        # Effective actor label includes valid PR-level attribution (for full Tier-1 file analyses)
        eff_lbl = strict_lbl
        if strict_lbl == "human_unattributed" and pnum is not None:
            if pnum in valid_agent_pr_nums.get(rn, set()) and dt10 >= AGENT_MIN_DATE:
                eff_lbl = "pr_attributed_agent"
            elif pnum in valid_j2k_pr_nums.get(rn, set()):
                eff_lbl = "pr_attributed_j2k"

        fp["commit_date"] = dt_str
        fp["pr_number"] = pnum if pnum is not None else ""
        fp["clean_commit_actor_label"] = strict_lbl
        fp["clean_effective_actor_label"] = eff_lbl
        fp["clean_commit_agents_json"] = json.dumps(ag_list)
        clean_file_pairs_raw.append(fp)

        key = (rn, fp["target_file"])
        if key not in file_first_mig or (dt_str and dt_str < file_first_mig[key]["commit_date"]):
            file_first_mig[key] = {
                "commit_hash": chash,
                "commit_date": dt_str,
                "clean_actor_label": strict_lbl,
                "clean_effective_actor_label": eff_lbl,
                "clean_agents": ag_list,
            }

    file_stab_30: Counter = Counter()
    file_stab_60: Counter = Counter()
    file_bugfix_30: Counter = Counter()
    file_bugfix_60: Counter = Counter()
    file_revert_60: Counter = Counter()

    repo_human_followup_60: Dict[str, Set[str]] = defaultdict(set)
    repo_true_human_after_agent_60: Dict[str, Set[str]] = defaultdict(set)
    repo_true_agent_after_agent_60: Dict[str, Set[str]] = defaultdict(set)
    repo_bugfix_30_files: Dict[str, Set[str]] = defaultdict(set)
    repo_reintro_60_commits: Dict[str, Set[str]] = defaultdict(set)

    for r in conn.execute("SELECT * FROM stabilization_commits WHERE days_after_migration <= 60"):
        rn = r["repo_name"]
        if rn not in canonical_set:
            continue
        tf = r["target_file"]
        key = (rn, tf)
        fm = file_first_mig.get(key)
        if not fm:
            continue
        days = float(r["days_after_migration"])
        chash = r["commit_hash"]
        subj = r["subject"] or ""
        is_rev = bool(r["is_revert"])
        is_reintro = bool(r["reintroduces_source_lang"])
        is_bf = is_rev or is_reintro or bool(BUGFIX_RE.search(subj))

        stab_dt10 = (r["commit_date"] or "")[:10]
        stab_actor = r["actor_label"]
        if stab_actor in ("explicit_agent_trailer", "explicit_agent_author") and stab_dt10 < AGENT_MIN_DATE:
            stab_actor = "human_unattributed"

        file_stab_60[key] += 1
        if is_bf:
            file_bugfix_60[key] += 1
        if is_rev:
            file_revert_60[key] += 1
        if is_reintro:
            repo_reintro_60_commits[rn].add(chash)

        if days <= 30.0:
            file_stab_30[key] += 1
            if is_bf:
                file_bugfix_30[key] += 1
                repo_bugfix_30_files[rn].add(tf)

        if stab_actor == "human_unattributed":
            repo_human_followup_60[rn].add(chash)
            if fm["clean_actor_label"] in ("explicit_agent_trailer", "explicit_agent_author"):
                repo_true_human_after_agent_60[rn].add(chash)
        elif stab_actor in ("explicit_agent_trailer", "explicit_agent_author"):
            if fm["clean_actor_label"] in ("explicit_agent_trailer", "explicit_agent_author"):
                repo_true_agent_after_agent_60[rn].add(chash)

    clean_file_pairs: List[Dict[str, Any]] = []
    for fp in clean_file_pairs_raw:
        rn = fp["repo_name"]
        key = (rn, fp["target_file"])
        mdt = parse_dt(fp["commit_date"])
        hdt = parse_dt(ep_by_repo[rn]["repo_head_date"])
        age_days = (hdt - mdt).total_seconds() / 86400.0 if (mdt and hdt) else -1.0
        fp["file_right_censored_30d"] = 1 if age_days < 30.0 else 0
        fp["file_right_censored_60d"] = 1 if age_days < 60.0 else 0
        fp["file_stab_30d_commits"] = file_stab_30[key]
        fp["file_stab_60d_commits"] = file_stab_60[key]
        fp["file_bugfix_30d_commits"] = file_bugfix_30[key]
        fp["file_bugfix_60d_commits"] = file_bugfix_60[key]
        fp["file_revert_60d_commits"] = file_revert_60[key]
        clean_file_pairs.append(fp)

    # ------------------------------------------------------------------
    # 5. Recompute clean v2.3+ 8-cohort classification (pair-weighted!)
    # ------------------------------------------------------------------
    reclassified_log: List[Dict[str, Any]] = []
    clean_episodes: List[Dict[str, Any]] = []

    for e in sorted(canonical_eps, key=lambda x: (-int(x["stars"] or 0), x["repo_name"])):
        rn = e["repo_name"]
        cmts = repo_commits.get(rn, [])
        n_cmts = len(cmts)

        pr_by_num = {int(p["pr_number"]): p for p in repo_valid_agent_prs.get(rn, []) + repo_valid_j2k_prs.get(rn, [])}
        ag_pr_set = valid_agent_pr_nums.get(rn, set())
        j2k_pr_set = valid_j2k_pr_nums.get(rn, set())

        total_loc = 0
        total_pairs_w = 0
        explicit_ag_cmts = 0
        explicit_ag_loc = 0
        eff_ag_cmts = 0
        eff_ag_pairs = 0
        explicit_j2k_cmts = 0
        eff_j2k_cmts = 0
        eff_j2k_pairs = 0
        pr_ag_mig_cmts = 0
        pre_human_cmts = 0
        intent_cmts = 0

        ag_weight: Counter = Counter()
        tool_weight: Counter = Counter()

        for c in cmts:
            dt10 = (c["commit_date"] or "")[:10]
            c_loc = max(1, int(c.get("source_deleted_loc") or 0) + int(c.get("target_added_loc") or 0))
            c_pairs = max(pair_count_by_cmt.get((rn, c["commit_hash"]), 0), int(c.get("files_migrated") or 0), 1)
            total_loc += c_loc
            total_pairs_w += c_pairs
            if int(c.get("has_migration_intent") or 0) == 1:
                intent_cmts += 1

            is_ag = c["clean_actor_label"] in ("explicit_agent_trailer", "explicit_agent_author")
            is_j2k = c["clean_actor_label"] == "explicit_j2k_tool"
            pnum = int(c["pr_number"]) if c.get("pr_number") is not None else None
            is_pr_ag = (pnum is not None) and (pnum in ag_pr_set) and (dt10 >= AGENT_MIN_DATE)
            is_pr_j2k = (pnum is not None) and (pnum in j2k_pr_set)

            if c["clean_actor_label"] == "human_unattributed" and dt10 <= PRE_LLM_CUTOFF:
                pre_human_cmts += 1

            if is_ag:
                explicit_ag_cmts += 1
                explicit_ag_loc += c_loc
                for a in c["clean_detected_agents"]:
                    ag_weight[a] += c_pairs
            elif is_pr_ag and pnum in pr_by_num:
                for a in jlist(pr_by_num[pnum]["clean_pr_detected_agents_json"]):
                    ag_weight[a] += c_pairs

            if is_pr_ag:
                pr_ag_mig_cmts += 1
            if is_ag or is_pr_ag:
                eff_ag_cmts += 1
                eff_ag_pairs += c_pairs

            if is_j2k:
                explicit_j2k_cmts += 1
                for t in c["clean_detected_tools"]:
                    tool_weight[t] += c_pairs
            elif is_pr_j2k and pnum in pr_by_num:
                for t in jlist(pr_by_num[pnum]["clean_pr_detected_tools_json"]):
                    tool_weight[t] += c_pairs

            if is_j2k or is_pr_j2k:
                eff_j2k_cmts += 1
                eff_j2k_pairs += c_pairs

        clean_explicit_ag_share = round(explicit_ag_cmts / max(1, n_cmts), 4)
        clean_total_ag_share = round(eff_ag_cmts / max(1, n_cmts), 4)
        clean_total_ag_pair_share = round(eff_ag_pairs / max(1, total_pairs_w), 4)
        clean_ag_loc_share = round(explicit_ag_loc / max(1, total_loc), 4)

        clean_explicit_j2k_share = round(explicit_j2k_cmts / max(1, n_cmts), 4)
        clean_total_j2k_share = round(eff_j2k_cmts / max(1, n_cmts), 4)
        clean_total_j2k_pair_share = round(eff_j2k_pairs / max(1, total_pairs_w), 4)

        clean_primary_agent = ag_weight.most_common(1)[0][0] if ag_weight else ""
        clean_primary_tool = tool_weight.most_common(1)[0][0] if tool_weight else ""

        has_any_agent = eff_ag_cmts > 0
        has_any_j2k = eff_j2k_cmts > 0

        is_dominant_agent = has_any_agent and (
            (clean_ag_loc_share >= AGENT_DOMINANT_SHARE and total_loc > n_cmts)
            or clean_total_ag_share >= AGENT_DOMINANT_SHARE
            or clean_total_ag_pair_share >= AGENT_DOMINANT_SHARE
        )
        is_collab_agent = has_any_agent and not is_dominant_agent and (
            clean_total_ag_pair_share >= AGENT_COLLAB_MIN_SHARE
            or (
                clean_total_ag_share >= AGENT_COLLAB_MIN_SHARE
                and clean_total_ag_pair_share >= AGENT_COLLAB_MIN_PAIR_SHARE
            )
        )
        is_substantial_j2k = has_any_j2k and (
            clean_total_j2k_share >= J2K_MIN_SHARE
            or clean_total_j2k_pair_share >= J2K_MIN_SHARE
        )

        last_dt10 = (e["last_migration_date"] or "")[:10]
        if is_dominant_agent:
            clean_cohort = "agent_dominant"
            attribution_tier = "commit_explicit" if explicit_ag_cmts > 0 else "pr_only"
        elif is_collab_agent:
            clean_cohort = "human_agent_collab"
            attribution_tier = "commit_explicit" if explicit_ag_cmts > 0 else "pr_only"
        elif is_substantial_j2k:
            clean_cohort = "deterministic_j2k"
            attribution_tier = "commit_explicit" if explicit_j2k_cmts > 0 else "pr_only"
        elif has_any_agent:
            clean_cohort = "legacy_with_late_agent"
            attribution_tier = "commit_explicit" if explicit_ag_cmts > 0 else "pr_only"
        elif has_any_j2k:
            clean_cohort = "legacy_with_partial_j2k"
            attribution_tier = "commit_explicit" if explicit_j2k_cmts > 0 else "pr_only"
        else:
            attribution_tier = "none"
            if last_dt10 and last_dt10 <= PRE_LLM_CUTOFF:
                clean_cohort = "pre_llm_human"
            elif last_dt10 and last_dt10 >= RECENT_START:
                clean_cohort = "recent_unattributed"
            else:
                clean_cohort = "transition_2022_2024"

        if clean_cohort != e["cohort_label"] or clean_primary_agent != (e["primary_agent"] or ""):
            reclassified_log.append(
                {
                    "repo_name": rn,
                    "stars": e["stars"],
                    "raw_cohort": e["cohort_label"],
                    "clean_cohort": clean_cohort,
                    "raw_primary_agent": e["primary_agent"],
                    "clean_primary_agent": clean_primary_agent,
                    "attribution_tier": attribution_tier,
                    "explicit_ag_cmts": explicit_ag_cmts,
                    "eff_ag_pair_share": clean_total_ag_pair_share,
                    "explicit_j2k_cmts": explicit_j2k_cmts,
                    "eff_j2k_pair_share": clean_total_j2k_pair_share,
                    "total_mig_cmts": n_cmts,
                }
            )

        n_target_files = int(e["migrated_target_files_count"] or 0)
        bugfix_30d_pct = round(100.0 * len(repo_bugfix_30_files[rn]) / n_target_files, 2) if n_target_files else 0.0
        is_longitudinal_strict = 1 if (pre_human_cmts > 0 and explicit_ag_cmts > 0) else 0
        intent_pct = round(100.0 * intent_cmts / max(1, n_cmts), 2)

        rec = {
            "repo_name": rn,
            "owner": e["owner"],
            "name": e["name"],
            "url": e["url"],
            "stars": e["stars"],
            "forks": e["forks"],
            "size_kb": e["size_kb"],
            "is_archived": e["is_archived"],
            "created_at_gh": e["created_at_gh"],
            "pushed_at": e["pushed_at"],
            "discovery_source": e["discovery_source"],
            "root_commit_sha": e["root_commit_sha"],
            "total_commits": e["total_commits"],
            "repo_head_date": e["repo_head_date"],
            "baseline_commits_per_30d": e["baseline_commits_per_30d"],
            "source_language": e["source_language"],
            "target_language": e["target_language"],
            "primary_archetype": e["primary_archetype"],
            "raw_cohort_label": e["cohort_label"],
            "clean_cohort_label": clean_cohort,
            "attribution_tier": attribution_tier,
            "clean_primary_agent": clean_primary_agent,
            "clean_primary_tool": clean_primary_tool,
            "first_migration_date": e["first_migration_date"],
            "last_migration_date": e["last_migration_date"],
            "duration_days": e["duration_days"],
            "migration_commits_count": n_cmts,
            "explicit_agent_commits_count": explicit_ag_cmts,
            "pr_agent_migration_commits_count": pr_ag_mig_cmts,
            "explicit_j2k_commits_count": explicit_j2k_cmts,
            "eff_j2k_commits_count": eff_j2k_cmts,
            "pre_llm_human_commits_count": pre_human_cmts,
            "pct_commits_with_migration_intent": intent_pct,
            "is_longitudinal_strict": is_longitudinal_strict,
            "clean_explicit_agent_share": clean_explicit_ag_share,
            "clean_total_agent_share": clean_total_ag_share,
            "clean_total_agent_pair_share": clean_total_ag_pair_share,
            "clean_agent_loc_share": clean_ag_loc_share,
            "clean_j2k_share": clean_explicit_j2k_share,
            "clean_total_j2k_share": clean_total_j2k_share,
            "clean_total_j2k_pair_share": clean_total_j2k_pair_share,
            "has_agent_config_during_migration": e["has_agent_config_during_migration"],
            "total_pairs_count": e["total_pairs_count"],
            "pairs_per_commit": round(float(e["total_pairs_count"]) / max(1, n_cmts), 4),
            "strangler_pairs_count": e["strangler_pairs_count"],
            "consolidation_count": e["consolidation_count"],
            "decomposition_count": e["decomposition_count"],
            "source_contraction_pct": e["source_contraction_pct"],
            "confidence_avg": e["confidence_avg"],
            "test_comigration_rate_pct": e["test_comigration_rate"],
            "migrated_target_files_count": n_target_files,
            "stabilization_30d_touched_pct": e["stabilization_30d_touched_pct"],
            "stabilization_60d_touched_pct": e["stabilization_60d_touched_pct"],
            "stabilization_30d_bugfix_pct": bugfix_30d_pct,
            "stabilization_30d_commits": e["stabilization_30d_commits"],
            "stabilization_60d_commits": e["stabilization_60d_commits"],
            "reverts_count": e["reverts_count"],
            "reintro_java_60d_commits": len(repo_reintro_60_commits[rn]),
            "human_followup_commits_60d": len(repo_human_followup_60[rn]),
            "true_human_after_agent_fix_commits_60d": len(repo_true_human_after_agent_60[rn]),
            "true_agent_after_agent_fix_commits_60d": len(repo_true_agent_after_agent_60[rn]),
            "right_censored_30d": e["right_censored_30d"],
            "right_censored_60d": e["right_censored_60d"],
            "prs_enriched": e["prs_enriched"],
        }
        clean_episodes.append(rec)

    # ------------------------------------------------------------------
    # 6. Stratified deterministic manual-validation samples (N=50 & N=100)
    # ------------------------------------------------------------------
    by_clean_cohort: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in clean_episodes:
        by_clean_cohort[rec["clean_cohort_label"]].append(rec)

    def build_val_sample(quotas: List[Tuple[str, int]], seed: int) -> List[Dict[str, Any]]:
        rng = random.Random(seed)
        rows: List[Dict[str, Any]] = []
        for coh, q in quotas:
            pool = sorted(by_clean_cohort[coh], key=lambda r: r["repo_name"])
            picked = pool if len(pool) <= q else rng.sample(pool, q)
            for rec in sorted(picked, key=lambda r: (-int(r["stars"]), r["repo_name"])):
                rows.append(
                    {
                        "sample_id": f"VAL-{len(rows)+1:03d}",
                        "clean_cohort_label": rec["clean_cohort_label"],
                        "attribution_tier": rec["attribution_tier"],
                        "clean_primary_agent": rec["clean_primary_agent"],
                        "clean_primary_tool": rec["clean_primary_tool"],
                        "repo_name": rec["repo_name"],
                        "url": rec["url"],
                        "stars": rec["stars"],
                        "first_migration_date": (rec["first_migration_date"] or "")[:10],
                        "last_migration_date": (rec["last_migration_date"] or "")[:10],
                        "migration_commits_count": rec["migration_commits_count"],
                        "explicit_agent_commits_count": rec["explicit_agent_commits_count"],
                        "explicit_j2k_commits_count": rec["explicit_j2k_commits_count"],
                        "clean_total_agent_pair_share": rec["clean_total_agent_pair_share"],
                        "clean_total_j2k_pair_share": rec["clean_total_j2k_pair_share"],
                        "total_pairs_count": rec["total_pairs_count"],
                        "primary_archetype": rec["primary_archetype"],
                        "rater1_is_true_migration": "",
                        "rater1_attribution_correct": "",
                        "rater1_notes": "",
                        "rater2_is_true_migration": "",
                        "rater2_attribution_correct": "",
                        "rater2_notes": "",
                    }
                )
        return rows

    n_j2k_all = len(by_clean_cohort["deterministic_j2k"])
    val_50 = build_val_sample(
        [
            ("agent_dominant", 15),
            ("human_agent_collab", 10),
            ("deterministic_j2k", n_j2k_all),  # audit ALL deterministic_j2k!
            ("pre_llm_human", max(8, 50 - 15 - 10 - n_j2k_all - 5)),
            ("recent_unattributed", 5),
        ],
        seed=VALIDATION_SEED,
    )
    val_100 = build_val_sample(
        [
            ("agent_dominant", 30),
            ("human_agent_collab", len(by_clean_cohort["human_agent_collab"])),
            ("deterministic_j2k", n_j2k_all),
            ("legacy_with_late_agent", 10),
            ("pre_llm_human", max(15, 100 - 30 - len(by_clean_cohort["human_agent_collab"]) - n_j2k_all - 10 - 10)),
            ("recent_unattributed", 10),
        ],
        seed=VALIDATION_SEED + 1,
    )

    # ------------------------------------------------------------------
    # 7. Write locked outputs + audit log + SHA-256 LOCK_MANIFEST.json
    # ------------------------------------------------------------------
    ep_fields = list(clean_episodes[0].keys())
    ep_csv = LOCK_DIR / "episodes_clean.csv"
    ep_json = LOCK_DIR / "episodes_clean.json"
    write_csv(ep_csv, clean_episodes, ep_fields)
    ep_json.write_text(json.dumps(clean_episodes, indent=2), encoding="utf-8")

    pr_fields = [
        "id", "repo_name", "pr_number", "title", "state", "merged_at", "head_ref",
        "labels_json", "pr_author", "pr_body_snippet", "pr_evidence_snippet",
        "pr_actor_pattern", "clean_pr_actor_pattern",
        "pr_detected_agents_json", "clean_pr_detected_agents_json",
        "pr_detected_tools_json", "clean_pr_detected_tools_json",
        "pr_evidence_sources_json", "agent_commits", "j2k_commits",
        "human_commits", "total_commits", "linked_mig_commits_count",
        "max_linked_mig_date", "scrubbed_reason",
    ]
    pr_csv = LOCK_DIR / "pull_requests_clean.csv"
    write_csv(pr_csv, clean_prs, pr_fields)

    fp_fields = [
        "id", "repo_name", "commit_hash", "parent_hash", "commit_date", "pr_number",
        "clean_commit_actor_label", "clean_effective_actor_label", "clean_commit_agents_json",
        "source_language", "target_language", "source_file", "target_file",
        "source_loc", "target_loc", "match_type", "similarity_score",
        "is_test", "is_sample", "strangler_commit_lag", "strangler_days_lag",
        "file_right_censored_30d", "file_right_censored_60d",
        "file_stab_30d_commits", "file_stab_60d_commits",
        "file_bugfix_30d_commits", "file_bugfix_60d_commits", "file_revert_60d_commits",
    ]
    fp_csv = LOCK_DIR / "file_pairs_clean.csv"
    write_csv(fp_csv, clean_file_pairs, fp_fields)

    val50_csv = LOCK_DIR / "validation_sample_50.csv"
    val100_csv = LOCK_DIR / "validation_sample_100.csv"
    write_csv(val50_csv, val_50, list(val_50[0].keys()))
    write_csv(val100_csv, val_100, list(val_100[0].keys()))

    fp_strict_counts = Counter(fp["clean_commit_actor_label"] for fp in clean_file_pairs)
    fp_eff_counts = Counter(fp["clean_effective_actor_label"] for fp in clean_file_pairs)
    fp_j2k_strict_nc30 = sum(1 for fp in clean_file_pairs if fp["clean_commit_actor_label"] == "explicit_j2k_tool" and fp["file_right_censored_30d"] == 0)
    fp_j2k_eff_nc30 = sum(1 for fp in clean_file_pairs if fp["clean_effective_actor_label"] in ("explicit_j2k_tool", "pr_attributed_j2k") and fp["file_right_censored_30d"] == 0)
    fp_ag_strict_nc30 = sum(1 for fp in clean_file_pairs if fp["clean_commit_actor_label"] in ("explicit_agent_trailer", "explicit_agent_author") and fp["file_right_censored_30d"] == 0)
    fp_ag_eff_nc30 = sum(1 for fp in clean_file_pairs if fp["clean_effective_actor_label"] in ("explicit_agent_trailer", "explicit_agent_author", "pr_attributed_agent") and fp["file_right_censored_30d"] == 0)
    j2k_file_repos = len({fp["repo_name"] for fp in clean_file_pairs if fp["clean_effective_actor_label"] in ("explicit_j2k_tool", "pr_attributed_j2k")})

    trans = Counter((r["raw_cohort_label"], r["clean_cohort_label"]) for r in clean_episodes)
    audit_log = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rules": {
            "source_db": SOURCE_DB.name,
            "dedup_key": "root_commit_sha (winner: max stars, max migration_commits_count, min created_at_gh, repo_name)",
            "agent_min_date": AGENT_MIN_DATE,
            "pre_llm_cutoff": PRE_LLM_CUTOFF,
            "recent_start": RECENT_START,
            "agent_dominant_share_threshold": AGENT_DOMINANT_SHARE,
            "agent_collab_min_share_threshold": AGENT_COLLAB_MIN_SHARE,
            "agent_collab_min_pair_share_floor": AGENT_COLLAB_MIN_PAIR_SHARE,
            "j2k_min_share_threshold": J2K_MIN_SHARE,
            "pr_agent_propagation_requires_pr_level_marker_or_agent_only": True,
            "j2k_ai_skill_repo_bare_j2k_guard": True,
            "j2k_ai_skill_repos_detected": sorted(j2k_ai_skill_repos),
            "v23_j2k_alignment_applied": True,
            "validation_seed": VALIDATION_SEED,
        },
        "counts": {
            "raw_episodes": len(ep_rows),
            "canonical_episodes": len(clean_episodes),
            "dropped_clone_repos": len(ep_rows) - len(clean_episodes),
            "duplicate_clusters": len(dropped_clones_log),
            "scrubbed_agent_commits": len(scrubbed_commits_log),
            "j2k_upgraded_commits": len(j2k_upgraded_commits_log),
            "j2k_scrubbed_commits": len(j2k_scrubbed_commits_log),
            "scrubbed_agent_prs": len(scrubbed_prs_log),
            "j2k_upgraded_prs": len(j2k_upgraded_prs_log),
            "j2k_scrubbed_prs": len(j2k_scrubbed_prs_log),
            "reclassified_episodes": len(reclassified_log),
            "clean_pull_requests": len(clean_prs),
            "clean_file_pairs": len(clean_file_pairs),
            "explicit_j2k_file_pairs_strict": fp_strict_counts["explicit_j2k_tool"],
            "explicit_j2k_file_pairs_strict_nc30": fp_j2k_strict_nc30,
            "effective_j2k_file_pairs_total": fp_eff_counts["explicit_j2k_tool"] + fp_eff_counts["pr_attributed_j2k"],
            "effective_j2k_file_pairs_nc30": fp_j2k_eff_nc30,
            "effective_j2k_repos_pool": j2k_file_repos,
            "explicit_agent_file_pairs_nc30": fp_ag_strict_nc30,
            "effective_agent_file_pairs_nc30": fp_ag_eff_nc30,
            "longitudinal_within_repo_strict": sum(r["is_longitudinal_strict"] for r in clean_episodes),
            "validation_sample_50_size": len(val_50),
            "validation_sample_100_size": len(val_100),
        },
        "clean_cohort_counts": dict(Counter(r["clean_cohort_label"] for r in clean_episodes).most_common()),
        "clean_cohort_by_tier": {
            f"{coh}__{tier}": cnt
            for (coh, tier), cnt in Counter((r["clean_cohort_label"], r["attribution_tier"]) for r in clean_episodes).most_common()
        },
        "clean_primary_agent_counts_all": dict(
            Counter(r["clean_primary_agent"] for r in clean_episodes if r["clean_primary_agent"]).most_common()
        ),
        "clean_primary_agent_counts_tier1": dict(
            Counter(
                r["clean_primary_agent"]
                for r in clean_episodes
                if r["clean_cohort_label"] in ("agent_dominant", "human_agent_collab") and r["clean_primary_agent"]
            ).most_common()
        ),
        "cohort_transition_matrix": {f"{a} -> {b}": c for (a, b), c in trans.most_common()},
        "scrubbed_agent_commits": scrubbed_commits_log,
        "j2k_upgraded_commits": j2k_upgraded_commits_log,
        "j2k_scrubbed_commits": j2k_scrubbed_commits_log,
        "scrubbed_agent_prs": scrubbed_prs_log,
        "j2k_upgraded_prs": j2k_upgraded_prs_log,
        "j2k_scrubbed_prs": j2k_scrubbed_prs_log,
        "reclassified_episodes": reclassified_log,
        "dropped_clone_clusters": dropped_clones_log,
    }
    audit_json = LOCK_DIR / "cleaning_audit_log.json"
    audit_json.write_text(json.dumps(audit_log, indent=2), encoding="utf-8")

    locked_files = [ep_csv, ep_json, pr_csv, fp_csv, val50_csv, val100_csv, audit_json]
    lock_manifest = {
        "lock_version": "j2k_full_v2_final_clean_lock_v2",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_db": {
            "path": SOURCE_DB.name.replace("\\", "/"),
            "bytes": SOURCE_DB.stat().st_size,
            "sha256": sha256_file(SOURCE_DB),
        },
        "artifacts": {
            p.name: {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for p in locked_files
        },
        "summary": audit_log["counts"],
        "clean_cohort_counts": audit_log["clean_cohort_counts"],
        "clean_cohort_by_tier": audit_log["clean_cohort_by_tier"],
    }
    manifest_json = LOCK_DIR / "LOCK_MANIFEST.json"
    manifest_json.write_text(json.dumps(lock_manifest, indent=2), encoding="utf-8")
    conn.close()

    print("=" * 88)
    print(f"LOCKED CLEAN COHORT v2 WRITTEN TO: {LOCK_DIR}")
    print("=" * 88)
    print(f"Raw episodes      : {len(ep_rows):,d} -> {len(clean_episodes):,d} canonical ({len(ep_rows)-len(clean_episodes)} hard-fork clones dropped across {len(dropped_clones_log)} clusters)")
    print(f"Scrubbed agents   : {len(scrubbed_commits_log)} commits, {len(scrubbed_prs_log)} PRs")
    print(f"J2K v2.3+ align   : +{len(j2k_upgraded_commits_log)} commits / +{len(j2k_upgraded_prs_log)} PRs recovered | -{len(j2k_scrubbed_commits_log)} commits / -{len(j2k_scrubbed_prs_log)} PRs FP-scrubbed")
    print(f"Reclassified eps  : {len(reclassified_log)}")
    print("\nClean Cohort Counts (by attribution_tier):")
    for coh, cnt in audit_log["clean_cohort_counts"].items():
        tiers = {
            t: sum(1 for r in clean_episodes if r["clean_cohort_label"] == coh and r["attribution_tier"] == t)
            for t in ("commit_explicit", "pr_only", "none")
        }
        t_str = ", ".join(f"{k}={v}" for k, v in tiers.items() if v)
        print(f"  - {coh:<24s}: {cnt:>5,d}  ({t_str})")
    print(f"\nEffective J2K file pairs : {audit_log['counts']['effective_j2k_file_pairs_total']:,d} across {j2k_file_repos} repos ({fp_j2k_eff_nc30:,d} non-censored >=30d; {fp_j2k_strict_nc30:,d} commit-explicit)")
    print(f"Effective Agent pairs30d : {fp_ag_eff_nc30:,d} ({fp_ag_strict_nc30:,d} commit-explicit)")
    print(f"Strict within-repo pairs : {audit_log['counts']['longitudinal_within_repo_strict']} repos")
    print(f"Validation samples       : {len(val_50)} (50-set) & {len(val_100)} (100-set) — both include ALL {n_j2k_all} deterministic_j2k")
    print("\nLocked file checksums:")
    for name, meta in lock_manifest["artifacts"].items():
        print(f"  - {name:<28s} {meta['bytes']:>11,d} B  sha256={meta['sha256'][:16]}...")


if __name__ == "__main__":
    main()
