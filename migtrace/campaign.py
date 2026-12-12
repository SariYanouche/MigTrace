"""Parallel Multi-Worker Mining Campaign Engine & GitHub PR Enricher (3-Level Attribution).

Architecture:
  - Workers clone bloblessly into fast local NVMe (/tmp/migtrace_clones), analyze, delete
    the clone immediately, and return results over multiprocessing pipes.
  - ONLY the single coordinator process writes to SQLite (local NVMe) and periodically
    performs atomic sqlite3.backup() snapshots to Google Drive (eliminating FUSE lock errors).
  - enrich_prs() runs post-mining ONLY on confirmed migration repositories to group multi-commit
    PRs, capture intra-PR agent/human sequences, and recompute Level-3 episode cohorts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import multiprocessing
import os
from pathlib import Path
import queue
import random
import re
import signal
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
import zlib

import requests
from tqdm import tqdm

from migtrace.attribution import assign_episode_cohort, classify_pr_collaboration
from migtrace.cache import clone_repository, force_rmtree
from migtrace.db import (
    backup_sqlite_atomic,
    fetch_pending_repos,
    get_conn,
    init_db,
    mark_repo_status,
    save_confirmed_report,
    upsert_discovered_repos,
)
from migtrace.evolution import analyze_repository
from migtrace.harvester import harvest_candidates
from migtrace.models import CommitAttribution, EvolutionReport, MigrationCandidate
from migtrace.scanner import get_github_auth_token


def resolve_worker_count(requested: Optional[int] = None) -> int:
    cpus = os.cpu_count() or 4
    if requested and requested > 0:
        return min(requested, max(1, cpus))
    # Default to up to 44 parallel CPU workers on high-core machines
    return max(1, min(44, cpus - 2 if cpus >= 6 else cpus))


def belongs_to_shard(repo_name: str, shard_index: int, shard_total: int) -> bool:
    """Deterministic CRC32 modulo assignment guaranteeing zero duplicate mining across parallel instances."""
    if shard_total <= 1:
        return True
    return (zlib.crc32(repo_name.encode("utf-8")) & 0xFFFFFFFF) % shard_total == shard_index


def _format_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def _print_clean_status(
    tag: str,
    done: int,
    total: int,
    t0: float,
    confirmed: int,
    ag: int,
    j2k: int,
    pre: int,
    skipped: int,
    failed: int,
    syncs: int,
    stage: str = "",
) -> None:
    elapsed = max(0.1, time.time() - t0)
    rate = done / elapsed
    pct = (done / max(1, total)) * 100.0
    eta = _format_duration((total - done) / rate) if (rate > 0 and total > done) else "--"
    ts = datetime.now().strftime("%H:%M:%S")
    stg_part = f" | Harvest: {stage}" if stage else ""
    print(
        f"[{ts}] {tag} | {done:,}/{total:,} ({pct:5.1f}%) | "
        f"{rate:.2f} repo/s | ETA {eta}{stg_part}\n"
        f"           Confirmed: {confirmed:,} (Agent: {ag}, J2K: {j2k}, Pre-LLM: {pre}) | "
        f"Skipped: {skipped:,} | Failed: {failed:,} | Drive Syncs: {syncs}",
        flush=True,
    )


def _mine_single_worker(task: Dict[str, Any]) -> Dict[str, Any]:
    """Isolated worker with hard per-repo timeout: blobless clone -> analyze -> cleanup."""
    repo_meta = task["repo_meta"]
    repo_name = repo_meta["name_with_owner"]
    target_pairs = task["target_pairs"]
    min_commits = task["min_commits"]
    max_commits = task["max_commits"]
    min_files = task["min_files"]
    min_lang_files = task.get("min_lang_files", 0)
    min_pairs = task.get("min_pairs", 1)
    timeout = float(task["timeout"])
    clone_root = Path(task["clone_root"]) if task.get("clone_root") else None

    repo_dir: Optional[Path] = None
    t0 = time.time()

    # Enforce hard wall-clock watchdog per repo on POSIX/Linux (Colab) so no repo ever hangs overnight
    has_alarm = hasattr(signal, "SIGALRM")
    prev_handler = None

    def _on_alarm(signum, frame):
        raise TimeoutError(f"Hard repo watchdog exceeded ({int(timeout)}s)")

    if has_alarm and timeout > 0:
        prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(int(timeout) + 15)

    try:
        repo_dir = clone_repository(
            repo_name,
            blobless=True,
            timeout=min(90.0, timeout),
            clone_root=clone_root,
        )
        report = analyze_repository(
            repo_dir=repo_dir,
            repo_name=repo_name,
            repo_url=repo_meta.get("url") or f"https://github.com/{repo_name}",
            target_pairs=target_pairs,
            min_commits=min_commits,
            max_commits=max_commits,
            min_files=min_files,
            min_lang_files=min_lang_files,
            min_pairs=min_pairs,
            timeout=timeout,
        )
        elapsed = round(time.time() - t0, 2)
        if report.primary_migration_pair:
            return {
                "outcome": "confirmed",
                "repo_name": repo_name,
                "repo_meta": repo_meta,
                "report": report,
                "elapsed": elapsed,
            }
        status = "Polyglot (Static)" if len(report.all_languages) >= 2 else "No Migration"
        return {
            "outcome": "no_migration",
            "repo_name": repo_name,
            "db_status": status,
            "total_commits": report.total_commits_in_range,
            "repo_head_date": report.repo_head_date,
            "baseline_commits_per_30d": report.baseline_commits_per_30d,
            "elapsed": elapsed,
        }
    except ValueError as ve:
        msg = str(ve)
        if msg.startswith("OUT_OF_BOUNDS"):
            return {"outcome": "skipped", "repo_name": repo_name, "db_status": "Skipped (Out of Bounds)", "reason": msg}
        return {"outcome": "skipped", "repo_name": repo_name, "db_status": "Skipped (Empty)", "reason": msg}
    except Exception as exc:
        return {"outcome": "failed", "repo_name": repo_name, "db_status": "Failed", "reason": str(exc)[:300]}
    finally:
        if has_alarm:
            signal.alarm(0)
            if prev_handler is not None:
                signal.signal(signal.SIGALRM, prev_handler)
        if repo_dir is not None:
            force_rmtree(repo_dir)


def run_mining_campaign(
    db_path: Path,
    target_pairs: Optional[List[Tuple[str, str]]] = None,
    workers: Optional[int] = None,
    limit: Optional[int] = None,
    min_commits: int = 30,
    max_commits: int = 50000,
    min_files: int = 20,
    min_lang_files: int = 10,
    min_pairs: int = 5,
    timeout: float = 150.0,
    drive_sync_path: Optional[Path] = None,
    sync_every_n: int = 25,
    sync_every_seconds: float = 300.0,
    clone_root: Optional[Path] = None,
    shard_index: int = 0,
    shard_total: int = 1,
) -> Dict[str, int]:
    """Mine pending repositories in db_path (optionally filtered to deterministic shard_index/shard_total)."""
    if shard_total < 1 or not (0 <= shard_index < shard_total):
        raise ValueError(f"Invalid shard config: index={shard_index}, total={shard_total}")

    init_db(db_path)
    all_pending = fetch_pending_repos(db_path, limit=None)
    pending = [r for r in all_pending if belongs_to_shard(r["name_with_owner"], shard_index, shard_total)]
    if limit:
        pending = pending[:limit]
    if not pending:
        print(f"[MigTrace] Shard {shard_index}/{shard_total}: 0 pending repos to mine.", flush=True)
        return {"processed": 0, "confirmed": 0, "no_migration": 0, "skipped": 0, "failed": 0}

    n_workers = resolve_worker_count(workers)
    tag = f"Shard {shard_index + 1}/{shard_total} ({n_workers}w)" if shard_total > 1 else f"MigTrace ({n_workers}w)"
    print(f"[MigTrace] Starting {tag} on {len(pending):,} repos (hard timeout={int(timeout)}s/repo)...", flush=True)

    tasks = [
        {
            "repo_meta": r,
            "target_pairs": target_pairs,
            "min_commits": min_commits,
            "max_commits": max_commits,
            "min_files": min_files,
            "min_lang_files": min_lang_files,
            "min_pairs": min_pairs,
            "timeout": timeout,
            "clone_root": str(clone_root) if clone_root else None,
        }
        for r in pending
    ]

    counts = {"processed": 0, "confirmed": 0, "no_migration": 0, "skipped": 0, "failed": 0}
    cohort_live = {"ag": 0, "j2k": 0, "pre": 0}
    syncs_done = 0
    t_start = time.time()
    last_sync_t = t_start
    last_log_t = t_start
    confirmed_since_sync = 0

    def _maybe_sync(force: bool = False) -> None:
        nonlocal last_sync_t, confirmed_since_sync, syncs_done
        if not drive_sync_path:
            return
        if force or confirmed_since_sync >= sync_every_n or (time.time() - last_sync_t) >= sync_every_seconds:
            backup_sqlite_atomic(db_path, drive_sync_path)
            last_sync_t = time.time()
            confirmed_since_sync = 0
            syncs_done += 1

    try:
        if n_workers == 1:
            iterator = (_mine_single_worker(t) for t in tasks)
            pool = None
        else:
            # spawn + maxtasksperchild=50 prevents Jupyter deadlocks & overnight worker RAM creep
            ctx = multiprocessing.get_context("spawn")
            pool = ctx.Pool(processes=n_workers, maxtasksperchild=50)
            iterator = pool.imap_unordered(_mine_single_worker, tasks, chunksize=1)

        try:
            for res in iterator:
                counts["processed"] += 1
                out = res["outcome"]
                if out == "confirmed":
                    save_confirmed_report(db_path, res["report"], repo_meta=res["repo_meta"])
                    counts["confirmed"] += 1
                    confirmed_since_sync += 1
                    cl = (res["report"].episode_summary or {}).get("cohort_label", "")
                    if cl in ("agent_dominant", "human_agent_collab"):
                        cohort_live["ag"] += 1
                    elif cl in ("deterministic_j2k", "deterministic_tool"):
                        cohort_live["j2k"] += 1
                    elif cl == "pre_llm_human":
                        cohort_live["pre"] += 1
                elif out == "no_migration":
                    mark_repo_status(
                        db_path,
                        res["repo_name"],
                        status=res["db_status"],
                        total_commits=res.get("total_commits", 0),
                        repo_head_date=res.get("repo_head_date", ""),
                        baseline_commits_per_30d=res.get("baseline_commits_per_30d", 0.0),
                    )
                    counts["no_migration"] += 1
                elif out == "skipped":
                    mark_repo_status(db_path, res["repo_name"], status=res["db_status"], error_reason=res.get("reason", ""))
                    counts["skipped"] += 1
                else:
                    mark_repo_status(db_path, res["repo_name"], status="Failed", error_reason=res.get("reason", ""))
                    counts["failed"] += 1

                _maybe_sync(force=False)
                now = time.time()
                if counts["processed"] % 50 == 0 or (now - last_log_t) >= 20.0 or counts["processed"] == len(tasks):
                    _print_clean_status(
                        tag, counts["processed"], len(tasks), t_start,
                        counts["confirmed"], cohort_live["ag"], cohort_live["j2k"], cohort_live["pre"],
                        counts["skipped"], counts["failed"], syncs_done,
                    )
                    last_log_t = now
        except KeyboardInterrupt:
            if pool is not None:
                pool.terminate()
                pool.join()
            _maybe_sync(force=True)
            print(f"\n[MigTrace] {tag} interrupted cleanly — checkpoint saved.", flush=True)
            return counts
        finally:
            if pool is not None:
                try:
                    pool.close()
                    pool.join()
                except Exception:
                    pass
    finally:
        _maybe_sync(force=True)

    return counts


def run_streaming_campaign(
    db_path: Path,
    harvest_specs: List[Dict[str, Any]],
    target_pairs: Optional[List[Tuple[str, str]]] = None,
    workers: Optional[int] = None,
    min_commits: int = 30,
    max_commits: int = 50000,
    min_files: int = 20,
    min_lang_files: int = 10,
    min_pairs: int = 5,
    timeout: float = 240.0,
    drive_sync_path: Optional[Path] = None,
    sync_every_n: int = 25,
    sync_every_seconds: float = 300.0,
    clone_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Producer-Consumer campaign: background harvester streams repos straight into the 44-worker pool.

    Zero idle vCPUs: mining starts on the very first harvested page, while coordinator-only
    SQLite writes eliminate all database lock contention.
    """
    init_db(db_path)
    n_workers = resolve_worker_count(workers)

    # Track already-known repos from DB so we never re-mine completed repos on --resume
    with get_conn(db_path) as conn:
        already_done: Set[str] = {
            r[0] for r in conn.execute("SELECT name_with_owner FROM repositories WHERE status != 'Discovered'").fetchall()
        }
        initial_pending = [dict(r) for r in conn.execute("SELECT * FROM repositories WHERE status = 'Discovered' ORDER BY stars DESC").fetchall()]

    discovered_q: queue.Queue[List[Dict[str, Any]]] = queue.Queue()
    harvest_done = threading.Event()
    harvest_stage = ["init"]
    harvest_error: List[str] = []
    harvester_seen: Set[str] = set(already_done) | {r["name_with_owner"] for r in initial_pending}

    def _harvester_thread() -> None:
        try:
            def _on_batch(batch: List[Dict[str, Any]]) -> None:
                for rec in batch:
                    nwo = rec.get("name_with_owner")
                    if nwo:
                        harvester_seen.add(nwo)
                discovered_q.put(batch)

            for spec in harvest_specs:
                label = spec.get("label") or spec.get("mode", "harvest")
                harvest_stage[0] = label
                harvest_candidates(
                    db_path=db_path,
                    mode=spec["mode"],
                    pairs=target_pairs,
                    limit=int(spec.get("limit", 1000)),
                    min_stars=int(spec.get("min_stars", 5)),
                    max_stars=spec.get("max_stars"),
                    max_repo_size_mb=int(spec.get("max_repo_size_mb", 500)),
                    pushed_after=spec.get("pushed_after"),
                    created_before=spec.get("created_before"),
                    include_archived=bool(spec.get("include_archived", False)),
                    repo_list_path=spec.get("repo_list_path"),
                    on_batch=_on_batch,
                    show_progress=False,
                    persist_to_db=False,
                    skip_repos=harvester_seen,
                )
            harvest_stage[0] = "done"
        except Exception as exc:
            harvest_error.append(str(exc))
            harvest_stage[0] = "err"
        finally:
            harvest_done.set()

    ht = threading.Thread(target=_harvester_thread, daemon=True)
    ht.start()

    counts = {"harvested": len(initial_pending), "processed": 0, "confirmed": 0, "no_migration": 0, "skipped": 0, "failed": 0}
    cohort_live = {"ag": 0, "j2k": 0, "pre": 0}
    syncs_done = 0
    last_sync_t = time.time()
    confirmed_since_sync = 0

    def _maybe_sync(force: bool = False) -> None:
        nonlocal last_sync_t, confirmed_since_sync, syncs_done
        if not drive_sync_path:
            return
        if force or confirmed_since_sync >= sync_every_n or (time.time() - last_sync_t) >= sync_every_seconds:
            backup_sqlite_atomic(db_path, drive_sync_path)
            last_sync_t = time.time()
            confirmed_since_sync = 0
            syncs_done += 1

    ready_queue: List[Dict[str, Any]] = list(initial_pending)
    queued_names: Set[str] = set(already_done) | {r["name_with_owner"] for r in initial_pending}
    result_q: queue.Queue[Dict[str, Any]] = queue.Queue()
    inflight = 0
    max_inflight = max(4, n_workers * 2)

    t_start = time.time()
    last_log_t = t_start
    last_logged_state = (-1, -1, "")
    tag = f"MigTrace Stream ({n_workers}w)"
    print(f"[MigTrace] Starting {tag} (parallel harvest + mine, hard timeout={int(timeout)}s/repo)...", flush=True)

    ctx = multiprocessing.get_context("spawn")
    pool = ctx.Pool(processes=n_workers, maxtasksperchild=50)
    try:
        while True:
            # 1. Drain any newly harvested batches into DB (coordinator-only!) and ready_queue
            while True:
                try:
                    batch = discovered_q.get_nowait()
                except queue.Empty:
                    break
                new_recs = [r for r in batch if r["name_with_owner"] not in queued_names]
                if new_recs:
                    upsert_discovered_repos(db_path, new_recs)
                    for r in new_recs:
                        queued_names.add(r["name_with_owner"])
                        ready_queue.append(r)
                    counts["harvested"] += len(new_recs)

            # 2. Dispatch work up to max_inflight
            while inflight < max_inflight and ready_queue:
                rmeta = ready_queue.pop(0)
                task = {
                    "repo_meta": rmeta,
                    "target_pairs": target_pairs,
                    "min_commits": min_commits,
                    "max_commits": max_commits,
                    "min_files": min_files,
                    "min_lang_files": min_lang_files,
                    "min_pairs": min_pairs,
                    "timeout": timeout,
                    "clone_root": str(clone_root) if clone_root else None,
                }
                pool.apply_async(
                    _mine_single_worker,
                    args=(task,),
                    callback=result_q.put,
                    error_callback=lambda err, rn=rmeta["name_with_owner"]: result_q.put(
                        {"outcome": "failed", "repo_name": rn, "db_status": "Failed", "reason": str(err)[:300]}
                    ),
                )
                inflight += 1

            # 3. Process completed results
            processed_any = False
            while True:
                try:
                    res = result_q.get_nowait()
                except queue.Empty:
                    break
                inflight -= 1
                processed_any = True
                counts["processed"] += 1
                out = res["outcome"]
                if out == "confirmed":
                    save_confirmed_report(db_path, res["report"], repo_meta=res["repo_meta"])
                    counts["confirmed"] += 1
                    confirmed_since_sync += 1
                    cl = (res["report"].episode_summary or {}).get("cohort_label", "")
                    if cl in ("agent_dominant", "human_agent_collab"):
                        cohort_live["ag"] += 1
                    elif cl in ("deterministic_j2k", "deterministic_tool"):
                        cohort_live["j2k"] += 1
                    elif cl == "pre_llm_human":
                        cohort_live["pre"] += 1
                elif out == "no_migration":
                    mark_repo_status(
                        db_path,
                        res["repo_name"],
                        status=res["db_status"],
                        total_commits=res.get("total_commits", 0),
                        repo_head_date=res.get("repo_head_date", ""),
                        baseline_commits_per_30d=res.get("baseline_commits_per_30d", 0.0),
                    )
                    counts["no_migration"] += 1
                elif out == "skipped":
                    mark_repo_status(db_path, res["repo_name"], status=res["db_status"], error_reason=res.get("reason", ""))
                    counts["skipped"] += 1
                else:
                    mark_repo_status(db_path, res["repo_name"], status="Failed", error_reason=res.get("reason", ""))
                    counts["failed"] += 1

                _maybe_sync(force=False)

            now = time.time()
            curr_state = (counts["processed"], counts["harvested"], harvest_stage[0])
            changed = curr_state != last_logged_state
            if (changed and (now - last_log_t) >= 20.0) or (now - last_log_t) >= 60.0:
                _print_clean_status(
                    tag, counts["processed"], max(1, counts["harvested"]), t_start,
                    counts["confirmed"], cohort_live["ag"], cohort_live["j2k"], cohort_live["pre"],
                    counts["skipped"], counts["failed"], syncs_done, stage=harvest_stage[0],
                )
                last_log_t = now
                last_logged_state = curr_state

            # 4. Termination check
            if harvest_done.is_set() and discovered_q.empty() and not ready_queue and inflight == 0 and result_q.empty():
                _print_clean_status(
                    tag, counts["processed"], max(1, counts["harvested"]), t_start,
                    counts["confirmed"], cohort_live["ag"], cohort_live["j2k"], cohort_live["pre"],
                    counts["skipped"], counts["failed"], syncs_done, stage="DONE",
                )
                break

            if not processed_any:
                time.sleep(0.25)
    except KeyboardInterrupt:
        pool.terminate()
        pool.join()
        _maybe_sync(force=True)
        print("\n[MigTrace] Stopped cleanly — progress checkpointed to DB/Drive.", flush=True)
        return counts
    finally:
        try:
            pool.close()
            pool.join()
        except Exception:
            pass
        _maybe_sync(force=True)

    counts["harvest_errors"] = harvest_error
    return counts


# --- Level 2 PR Enrichment & Level 3 Cohort Recomputation ---

_PR_SESSION = requests.Session()
_PR_ADAPTER = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
_PR_SESSION.mount("https://", _PR_ADAPTER)

_SUBJECT_PR_RE = re.compile(r"(?:\(#(\d+)\)\s*$|Merge pull request #(\d+)\b)")


def _gh_api_get(url: str, http_get: Optional[Callable[..., Any]] = None) -> Optional[Any]:
    token = get_github_auth_token()
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "MigTrace-PR-Enricher",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    getter = http_get or _PR_SESSION.get
    for attempt in range(6):
        try:
            resp = getter(url, headers=headers, timeout=20)
        except Exception:
            if http_get is not None:
                raise
            time.sleep(min(20, 2 ** attempt) + random.uniform(0.5, 2.0))
            continue
        if resp.status_code == 200:
            if http_get is None:
                rem = resp.headers.get("X-RateLimit-Remaining")
                if rem is not None and str(rem).isdigit() and int(rem) <= 5:
                    reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0") or 0)
                    wait_s = max(5, reset_ts - int(time.time()) + 3) if reset_ts else 60
                    wake_str = datetime.fromtimestamp(time.time() + wait_s).strftime("%H:%M:%S")
                    print(
                        f"[PR Enrich] GitHub core quota low (remaining={rem}) — "
                        f"sleeping {_format_duration(wait_s)} until {wake_str}...",
                        flush=True,
                    )
                    time.sleep(wait_s)
            return resp.json()
        if resp.status_code in (403, 429):
            rem = resp.headers.get("X-RateLimit-Remaining")
            retry_after = int(resp.headers.get("Retry-After", "0") or 0)
            reset_ts = int(resp.headers.get("X-RateLimit-Reset", "0") or 0)
            if rem == "0" and reset_ts > 0:
                # Primary hourly 5,000/hr quota exhausted: wait the FULL reset window so 0 PRs are dropped!
                wait_s = max(5, reset_ts - int(time.time()) + 3)
                wake_str = datetime.fromtimestamp(time.time() + wait_s).strftime("%H:%M:%S")
                print(
                    f"[PR Enrich] GitHub 5,000/hr quota exhausted — "
                    f"sleeping {_format_duration(wait_s)} until {wake_str} (0 PRs dropped)...",
                    flush=True,
                )
                time.sleep(wait_s)
            else:
                # Secondary abuse rate limit: back off gracefully
                wait_s = max(retry_after, 20 * (attempt + 1)) + random.uniform(1.0, 5.0)
                print(
                    f"[PR Enrich] Secondary rate limit ({resp.status_code}) — backing off {int(wait_s)}s...",
                    flush=True,
                )
                time.sleep(min(wait_s, 180))
            continue
        return None
    return None


def enrich_confirmed_prs(
    db_path: Path,
    limit_repos: Optional[int] = None,
    max_commits_per_repo: int = 40,
    drive_sync_path: Optional[Path] = None,
    sync_every_n: int = 25,
    http_get: Optional[Callable[..., Any]] = None,
) -> Dict[str, int]:
    """Fetch GitHub PR metadata & ordered intra-PR commit sequences for confirmed migration repos."""
    with get_conn(db_path) as conn:
        sql = "SELECT repo_name FROM episodes WHERE prs_enriched = 0 ORDER BY total_pairs_count DESC"
        if limit_repos:
            sql += f" LIMIT {int(limit_repos)}"
        repo_names = [r["repo_name"] for r in conn.execute(sql).fetchall()]

    total_repos = len(repo_names)
    stats = {"repos_enriched": 0, "prs_stored": 0, "commits_linked": 0, "api_calls_saved": 0}
    if not repo_names:
        print("[PR Enrich] 0 unenriched episodes remaining.", flush=True)
        return stats

    print(f"[PR Enrich] Starting on {total_repos:,} unenriched episodes (sync every {sync_every_n} repos)...", flush=True)
    t_start = time.time()
    last_log_t = t_start
    since_sync = 0
    syncs_done = 0

    try:
        for idx, repo in enumerate(repo_names, 1):
            with get_conn(db_path) as conn:
                commit_rows = conn.execute(
                    "SELECT * FROM migration_commits WHERE repo_name = ? ORDER BY commit_date ASC",
                    (repo,),
                ).fetchall()

            pr_cache: Dict[int, Dict[str, Any]] = {}
            commit_to_pr: Dict[str, int] = {}
            sha_to_pr_known: Dict[str, int] = {}

            for crow in commit_rows[:max_commits_per_repo]:
                sha = crow["commit_hash"]

                # Fast path 1: SHA already seen inside an earlier PR's /pulls/{pr}/commits response!
                if sha in sha_to_pr_known:
                    commit_to_pr[sha] = sha_to_pr_known[sha]
                    stats["api_calls_saved"] += 1
                    continue

                # Fast path 2: commit subject explicitly references (#PR) or Merge pull request #PR
                chosen = None
                subj = crow["subject"] or ""
                m_pr = _SUBJECT_PR_RE.search(subj)
                if m_pr:
                    cand_num = int(m_pr.group(1) or m_pr.group(2))
                    if cand_num in pr_cache:
                        commit_to_pr[sha] = cand_num
                        stats["api_calls_saved"] += 1
                        continue
                    if http_get is None:
                        pr_obj = _gh_api_get(f"https://api.github.com/repos/{repo}/pulls/{cand_num}", http_get=http_get)
                        if isinstance(pr_obj, dict) and pr_obj.get("number"):
                            chosen = pr_obj

                if chosen is None:
                    pulls = _gh_api_get(f"https://api.github.com/repos/{repo}/commits/{sha}/pulls", http_get=http_get)
                    if not pulls or not isinstance(pulls, list):
                        continue
                    chosen = next((p for p in pulls if p.get("merged_at")), pulls[0])

                pr_num = int(chosen["number"])
                commit_to_pr[sha] = pr_num

                if pr_num not in pr_cache:
                    pr_commits_raw = _gh_api_get(
                        f"https://api.github.com/repos/{repo}/pulls/{pr_num}/commits?per_page=100",
                        http_get=http_get,
                    ) or []
                    norm_commits = []
                    for pc in pr_commits_raw:
                        pc_sha = pc.get("sha")
                        if pc_sha:
                            sha_to_pr_known[pc_sha] = pr_num
                        cm = pc.get("commit") or {}
                        msg = cm.get("message") or ""
                        lines = msg.splitlines()
                        norm_commits.append({
                            "author_name": (cm.get("author") or {}).get("name", ""),
                            "author_email": (cm.get("author") or {}).get("email", ""),
                            "committer_name": (cm.get("committer") or {}).get("name", ""),
                            "committer_email": (cm.get("committer") or {}).get("email", ""),
                            "commit_date": (cm.get("author") or {}).get("date", "") or (cm.get("committer") or {}).get("date", ""),
                            "subject": lines[0] if lines else "",
                            "body": "\n".join(lines[1:]).strip() if len(lines) > 1 else "",
                        })

                    head_ref = (chosen.get("head") or {}).get("ref", "")
                    labels = [lbl.get("name", "") for lbl in (chosen.get("labels") or []) if isinstance(lbl, dict)]
                    pr_title = chosen.get("title") or ""
                    pr_body = chosen.get("body") or ""
                    pr_author = (chosen.get("user") or {}).get("login", "")
                    pr_info = classify_pr_collaboration(head_ref, labels, pr_title, pr_body, norm_commits, pr_author=pr_author)
                    pr_cache[pr_num] = {
                        "pr_number": pr_num,
                        "title": pr_title,
                        "state": chosen.get("state") or "",
                        "merged_at": chosen.get("merged_at") or "",
                        "head_ref": head_ref,
                        "labels": labels,
                        "pr_author": pr_author,
                        "pr_body_snippet": pr_body[:1500],
                        **pr_info,
                    }

            # Reconstruct MigrationCandidate objects to recompute Level-3 cohort with PR context
            cands: List[MigrationCandidate] = []
            for crow in commit_rows:
                attr = CommitAttribution(
                    commit_actor_label=crow["commit_actor_label"],
                    detected_agents=json.loads(crow["detected_agents_json"] or "[]"),
                    detected_tools=json.loads(crow["detected_tools_json"] or "[]"),
                    evidence_sources=json.loads(crow["evidence_sources_json"] or "[]"),
                    has_agent_config_at_sha=bool(crow["has_agent_config_at_sha"]),
                    agent_config_files=json.loads(crow["agent_config_files_json"] or "[]"),
                )
                cands.append(MigrationCandidate(
                    commit_hash=crow["commit_hash"],
                    short_hash=crow["short_hash"],
                    parent_hashes=json.loads(crow["parent_hashes_json"] or "[]"),
                    commit_date=crow["commit_date"],
                    author_name=crow["author_name"],
                    author_email=crow["author_email"],
                    committer_name=crow["committer_name"],
                    committer_email=crow["committer_email"],
                    subject=crow["subject"],
                    body=crow["body"],
                    source_language=crow["source_language"],
                    target_language=crow["target_language"],
                    source_deleted_loc=crow["source_deleted_loc"],
                    target_added_loc=crow["target_added_loc"],
                    files_migrated=int(crow["files_migrated"] or 0),
                    attribution=attr,
                ))

            pr_list = list(pr_cache.values())
            updated_cohort = assign_episode_cohort(cands, pr_records=pr_list, commit_to_pr=commit_to_pr)
            now = datetime.now(timezone.utc).isoformat()

            with get_conn(db_path) as conn:
                conn.execute("DELETE FROM pull_requests WHERE repo_name = ?", (repo,))
                for p in pr_list:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO pull_requests (
                            id, repo_name, pr_number, title, state, merged_at, head_ref,
                            labels_json, pr_actor_pattern, pr_detected_agents_json,
                            pr_detected_tools_json, pr_evidence_sources_json, commit_sequence_json,
                            agent_commits, j2k_commits, human_commits, total_commits,
                            pr_author, pr_body_snippet, pr_evidence_snippet
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            f"{repo}::pr::{p['pr_number']}", repo, p["pr_number"], p["title"], p["state"],
                            p["merged_at"], p["head_ref"], json.dumps(p["labels"]), p["pr_actor_pattern"],
                            json.dumps(p["pr_detected_agents"]), json.dumps(p["pr_detected_tools"]),
                            json.dumps(p["pr_evidence_sources"]), json.dumps(p["commit_sequence"]),
                            p["agent_commits"], p["j2k_commits"], p["human_commits"], p["total_commits"],
                            p.get("pr_author", ""), p.get("pr_body_snippet", ""), p.get("pr_evidence_snippet", ""),
                        ),
                    )
                    stats["prs_stored"] += 1

                for sha, pr_num in commit_to_pr.items():
                    conn.execute(
                        "UPDATE migration_commits SET pr_number = ? WHERE repo_name = ? AND commit_hash = ?",
                        (pr_num, repo, sha),
                    )
                    stats["commits_linked"] += 1

                conn.execute(
                    """
                    UPDATE episodes
                    SET cohort_label = ?, cohort_sublabel = ?, agent_commit_share = ?,
                        agent_loc_share = ?, j2k_commit_share = ?, primary_agent = ?,
                        primary_tool = ?, prs_enriched = 1, updated_at = ?
                    WHERE repo_name = ?
                    """,
                    (
                        updated_cohort["cohort_label"],
                        updated_cohort["cohort_sublabel"],
                        updated_cohort["agent_commit_share"],
                        updated_cohort["agent_loc_share"],
                        updated_cohort["j2k_commit_share"],
                        updated_cohort["primary_agent"],
                        updated_cohort["primary_tool"],
                        now,
                        repo,
                    ),
                )
            stats["repos_enriched"] += 1
            since_sync += 1

            if drive_sync_path and since_sync >= sync_every_n:
                backup_sqlite_atomic(db_path, drive_sync_path)
                since_sync = 0
                syncs_done += 1

            now_t = time.time()
            if idx % 10 == 0 or (now_t - last_log_t) >= 20.0 or idx == total_repos:
                elapsed = max(0.1, now_t - t_start)
                rate = idx / elapsed
                eta = _format_duration((total_repos - idx) / rate) if rate > 0 and idx < total_repos else "--"
                ts = datetime.now().strftime("%H:%M:%S")
                print(
                    f"[{ts}] PR Enrich | {idx:,}/{total_repos:,} ({idx / total_repos * 100:5.1f}%) | "
                    f"{rate:.2f} repo/s | ETA {eta} | PRs: {stats['prs_stored']:,} | "
                    f"Saved API calls: {stats['api_calls_saved']:,} | Drive Syncs: {syncs_done}",
                    flush=True,
                )
                last_log_t = now_t
    except KeyboardInterrupt:
        print("\n[PR Enrich] Stopped cleanly by user — saving final checkpoint to Drive...", flush=True)
    finally:
        if drive_sync_path:
            backup_sqlite_atomic(db_path, drive_sync_path)

    return stats
