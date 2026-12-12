"""Post-migration 30-day & 60-day stabilization extractor (RQ4).

Operates directly on the lightweight commit timeline already streamed during
cochange analysis — zero additional git log invocations needed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional, Tuple

from migtrace.attribution import classify_commit
from migtrace.languages import detect_language
from migtrace.models import MigrationCandidate, StabilizationCommit

REVERT_REGEX = re.compile(
    r"(^revert\b|\brevert(ed|ing)?\s+(commit|pr|#\d+|migration|kotlin|to\s+java)|\broll\s*back\b)",
    re.IGNORECASE,
)


def _parse_iso(ts: str) -> Optional[datetime]:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def extract_stabilization_commits(
    repo_name: str,
    source_lang: str,
    target_lang: str,
    candidates: List[MigrationCandidate],
    commit_timeline: List[Dict[str, Any]],
    repo_head_date: str,
    max_window_days: float = 60.0,
) -> Tuple[List[StabilizationCommit], Dict[str, Any]]:
    """Trace post-migration commits touching migrated target files within +30d and +60d.

    Args:
        repo_name: Repository full name (`owner/repo`).
        source_lang: Confirmed source language (e.g. `Java`).
        target_lang: Confirmed target language (e.g. `Kotlin`).
        candidates: Scoped confirmed migration candidates.
        commit_timeline: Chronological list of repo commits (from cochange single-pass stream),
            each with: hash, date, author_name, author_email, committer_name, committer_email,
            subject, body, touched_files: list[(path, status, add_loc, del_loc)].
        repo_head_date: ISO timestamp of repository HEAD commit (for right-censoring flags).
        max_window_days: Maximum follow-up window in days (default 60).
    """
    # Map each migrated target file to its migration commit & date
    migrated_files: Dict[str, Tuple[str, str, datetime]] = {}
    for c in candidates:
        c_dt = _parse_iso(c.commit_date)
        if c_dt is None:
            continue
        for p in c.replacement_pairs:
            tf = p.target_file
            if not tf:
                continue
            mig_sha = p.commit_added or c.commit_hash
            # Keep earliest introduction date of the migrated target file
            if tf not in migrated_files or c_dt < migrated_files[tf][2]:
                migrated_files[tf] = (mig_sha, c.commit_date, c_dt)

    if not migrated_files:
        return [], {
            "migrated_target_files_count": 0,
            "stabilization_30d_touched_pct": 0.0,
            "stabilization_60d_touched_pct": 0.0,
            "stabilization_30d_commits": 0,
            "stabilization_60d_commits": 0,
            "reverts_count": 0,
            "human_after_agent_fix_commits": 0,
            "right_censored_30d": False,
            "right_censored_60d": False,
        }

    head_dt = _parse_iso(repo_head_date)
    latest_mig_dt = max(v[2] for v in migrated_files.values())
    right_censored_30d = bool(head_dt and (head_dt - latest_mig_dt).total_seconds() / 86400.0 < 30.0)
    right_censored_60d = bool(head_dt and (head_dt - latest_mig_dt).total_seconds() / 86400.0 < 60.0)

    # Index migration commit hashes so we never count a file's own migration commit as follow-up
    mig_hashes = {c.commit_hash for c in candidates}
    for sha, _, _ in migrated_files.values():
        mig_hashes.add(sha)

    stab_records: List[StabilizationCommit] = []
    touched_30d: set[str] = set()
    touched_60d: set[str] = set()
    commits_30d: set[str] = set()
    commits_60d: set[str] = set()
    reverts_seen: set[str] = set()
    human_followup_commits: set[str] = set()

    for tc in commit_timeline:
        chash = tc["hash"]
        if chash in mig_hashes:
            continue
        c_dt = _parse_iso(tc["date"])
        if c_dt is None:
            continue

        touched = tc.get("touched_files") or []
        matching_targets = [item for item in touched if item[0] in migrated_files]
        if not matching_targets:
            continue

        # Check whether this commit also re-introduces source_lang files
        reintro_src = False
        for path, status, _, _ in touched:
            if status.startswith("A"):
                from pathlib import Path
                spec = detect_language(Path(path).name, Path(path).suffix)
                if spec and spec.name.lower() == source_lang.lower():
                    reintro_src = True
                    break

        subj = tc.get("subject", "")
        body = tc.get("body", "")
        is_rev = bool(REVERT_REGEX.search(subj)) or reintro_src
        attr = classify_commit(
            author_name=tc.get("author_name", ""),
            author_email=tc.get("author_email", ""),
            committer_name=tc.get("committer_name", ""),
            committer_email=tc.get("committer_email", ""),
            subject=subj,
            body=body,
        )

        for path, _, add_loc, del_loc in matching_targets:
            mig_sha, mig_date_str, mig_dt = migrated_files[path]
            delta_days = (c_dt - mig_dt).total_seconds() / 86400.0
            if delta_days <= 0.0 or delta_days > max_window_days:
                continue

            rec = StabilizationCommit(
                repo_name=repo_name,
                target_file=path,
                migrated_at_commit=mig_sha,
                migrated_at_date=mig_date_str,
                commit_hash=chash,
                commit_date=tc["date"],
                days_after_migration=round(delta_days, 2),
                author_name=tc.get("author_name", ""),
                author_email=tc.get("author_email", ""),
                subject=subj,
                body=body[:2000],
                lines_added=int(add_loc),
                lines_deleted=int(del_loc),
                is_revert=is_rev,
                reintroduces_source_lang=reintro_src,
                actor_label=attr.commit_actor_label,
                detected_agents=attr.detected_agents,
            )
            stab_records.append(rec)

            touched_60d.add(path)
            commits_60d.add(chash)
            if delta_days <= 30.0:
                touched_30d.add(path)
                commits_30d.add(chash)
            if is_rev:
                reverts_seen.add(chash)
            if attr.commit_actor_label == "human_unattributed":
                human_followup_commits.add(chash)

    n_files = len(migrated_files)
    summary = {
        "migrated_target_files_count": n_files,
        "stabilization_30d_touched_pct": round((len(touched_30d) / n_files) * 100.0, 2),
        "stabilization_60d_touched_pct": round((len(touched_60d) / n_files) * 100.0, 2),
        "stabilization_30d_commits": len(commits_30d),
        "stabilization_60d_commits": len(commits_60d),
        "reverts_count": len(reverts_seen),
        "human_after_agent_fix_commits": len(human_followup_commits),
        "right_censored_30d": right_censored_30d,
        "right_censored_60d": right_censored_60d,
    }
    return stab_records, summary
