"""Pure-Git repository evolution analyzer, 5-point macro validation gate, and episode assembler."""
from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

from migtrace.attribution import assign_episode_cohort, check_agent_config_at_commit
from migtrace.cochange import has_migration_intent, stream_repository_commits
from migtrace.config import is_ignored_file, is_ignored_source_path, is_vendored_or_dependency_path
from migtrace.languages import (
    detect_language,
    get_language_color,
    is_migration_eligible_language,
    is_programming_language,
)
from migtrace.models import (
    CommitPoint,
    EvolutionReport,
    LanguageStat,
    MigrationArchetype,
    MigrationCandidate,
)
from migtrace.stabilization import extract_stabilization_commits


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = ""
    return env


def get_commit_list(repo_dir: Path, max_commits: Optional[int] = None) -> List[Tuple[str, str, str, str, str]]:
    """Return chronological list of (hash, date_iso, author_name, author_email, subject) via git CLI."""
    cmd = [
        "git", "--no-pager", "-C", str(repo_dir), "log",
        "--reverse",
        "--pretty=format:%H%x1f%aI%x1f%an%x1f%ae%x1f%s",
    ]
    if max_commits:
        cmd.extend(["-n", str(max_commits)])
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, env=_git_env())
    if res.returncode != 0:
        return []
    commits = []
    for line in res.stdout.splitlines():
        parts = line.split("\x1f")
        if len(parts) >= 5:
            commits.append((parts[0], parts[1], parts[2], parts[3], parts[4]))
    return commits


def _analyze_tree_at_commit(repo_dir: Path, commit_sha: str) -> Tuple[int, Dict[str, LanguageStat]]:
    """Fast O(1) blobless language file count snapshot at a commit via git ls-tree."""
    res = subprocess.run(
        ["git", "--no-pager", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", commit_sha],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        env=_git_env(),
    )
    if res.returncode != 0:
        return 0, {}

    lang_counts: Dict[str, int] = {}
    total_files = 0
    for raw in res.stdout.splitlines():
        rel = raw.strip()
        if not rel or is_ignored_source_path(rel) or is_vendored_or_dependency_path(rel):
            continue
        p = Path(rel)
        if is_ignored_file(p):
            continue
        spec = detect_language(p.name, p.suffix)
        if not spec or spec.category != "Programming":
            continue
        total_files += 1
        lang_counts[spec.name] = lang_counts.get(spec.name, 0) + 1

    stats: Dict[str, LanguageStat] = {}
    for lang_name, cnt in lang_counts.items():
        pct = round((cnt / max(1, total_files)) * 100.0, 2)
        stats[lang_name] = LanguageStat(
            name=lang_name,
            category="Programming",
            color=get_language_color(lang_name),
            file_count=cnt,
            code_lines=cnt,
            file_percentage=pct,
            code_percentage=pct,
        )
    return total_files, stats


def _calc_pearson_r(xs: List[int], ys: List[int]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return num / (dx * dy)


def _passes_low_transition_trajectory_gate(
    s_series: List[int],
    t_series: List[int],
    max_total_files: int,
    repl_cnt: int,
) -> bool:
    """5-point macro trajectory gate for low-pair (<10) migrations."""
    if repl_cnt >= 10 or max_total_files < 15 or len(s_series) < 3:
        return True

    s_peak = max(s_series) if s_series else 0
    t_peak = max(t_series) if t_series else 0
    s_final = s_series[-1] if s_series else 0
    t_final = t_series[-1] if t_series else 0
    if s_peak <= 0:
        return False

    if t_peak > s_peak * 2.0 and s_series.index(s_peak) > t_series.index(t_peak):
        return False

    min_lead_abs = 10 if max_total_files >= 50 else 5
    min_diff = 8 if max_total_files >= 50 else 3

    s_clearly_led_t = any(
        s >= max(min_lead_abs, int(t * 1.3)) and (s - t) >= min_diff
        for s, t in zip(s_series, t_series)
    )
    if not s_clearly_led_t:
        return False
    if t_final < max(min_lead_abs, int(s_final * 1.3)):
        return False

    r_full = _calc_pearson_r(s_series, t_series)
    peak_idx = s_series.index(s_peak)
    r_active = _calc_pearson_r(s_series[peak_idx:], t_series[peak_idx:]) if len(s_series[peak_idx:]) >= 3 else r_full
    if r_full >= 0.30 or r_active >= 0.15:
        return False

    contraction_pct = ((s_peak - s_final) / s_peak) * 100.0
    req_contr = 75.0 if repl_cnt <= 3 else 50.0
    if contraction_pct < req_contr:
        return False

    if t_final <= t_series[peak_idx]:
        return False

    drops = [(s_series[i - 1] - s_series[i], i) for i in range(1, len(s_series))]
    if drops:
        max_drop, drop_idx = max(drops, key=lambda x: x[0])
        if max_drop > 0 and t_series[drop_idx] < t_series[drop_idx - 1]:
            return False

    half_idx = len(s_series) // 2
    s_second_half = s_series[half_idx:]
    if s_second_half and s_final >= min_lead_abs and s_final > min(s_second_half) * 1.4 and s_final >= max(s_second_half) * 0.9:
        return False

    return True


def determine_primary_migration_pair(
    checkpoints: List[CommitPoint],
    candidates: List[MigrationCandidate],
    target_pairs: Optional[List[Tuple[str, str]]] = None,
    min_pairs: int = 1,
) -> Optional[Dict[str, Any]]:
    """Select and validate the primary (source -> target) migration pair from verified replacement evidence."""
    if not candidates:
        return None

    pair_stats: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for c in candidates:
        for p in c.replacement_pairs:
            k = (p.source_language, p.target_language)
            if not is_migration_eligible_language(k[0]) or not is_migration_eligible_language(k[1]):
                continue
            st = pair_stats.setdefault(k, {
                "pairs": 0,
                "non_sample_pairs": 0,
                "commits": set(),
                "strangler": 0,
                "consolidation": 0,
                "decomposition": 0,
                "intent_commits": 0,
                "conf_sum": 0.0,
            })
            st["pairs"] += 1
            if not p.is_sample:
                st["non_sample_pairs"] += 1
            st["commits"].add(c.commit_hash)
            st["conf_sum"] += c.confidence
            if p.match_type.startswith("strangler") or p.strangler_commit_lag > 0:
                st["strangler"] += 1
            if "consolidation" in p.match_type:
                st["consolidation"] += 1
            if "decomposition" in p.match_type:
                st["decomposition"] += 1
            if has_migration_intent(c.message):
                st["intent_commits"] += 1

    if not pair_stats:
        return None

    # Filter to target_pairs if explicitly requested
    if target_pairs:
        req = {(s.lower(), t.lower()) for s, t in target_pairs}
        filtered = {k: v for k, v in pair_stats.items() if (k[0].lower(), k[1].lower()) in req}
        if not filtered:
            return None
        pair_stats = filtered

    max_total_files = max((cp.total_files for cp in checkpoints), default=0)

    # Evaluate pairs by descending verified pair count
    ranked = sorted(pair_stats.items(), key=lambda kv: (kv[1]["pairs"], len(kv[1]["commits"])), reverse=True)
    for (src, tgt), st in ranked:
        s_series = [cp.language_files.get(src, 0) for cp in checkpoints]
        t_series = [cp.language_files.get(tgt, 0) for cp in checkpoints]

        s_peak = max(s_series) if s_series else 0
        s_final = s_series[-1] if s_series else 0
        t_final = t_series[-1] if t_series else 0
        contraction_pct = round(((s_peak - s_final) / s_peak) * 100.0, 2) if s_peak > 0 else 0.0

        # Guard: Minimum non-sample/non-docs migrated file pairs (rejects toy 1-4 file swaps & pure docs/sample repos)
        if min_pairs > 1 and st["non_sample_pairs"] < min_pairs:
            continue

        # Guard: Target must exist at HEAD (unless repo is tiny/partial with strong direct replacements)
        if t_final == 0 and st["pairs"] < 3:
            continue

        # Guard: Reject accidental multi-commit Strangler noise with ~0% source contraction and zero migration intent
        if st["strangler"] > st["pairs"] * 0.5 and contraction_pct < 5.0 and st["intent_commits"] == 0:
            continue

        # Guard: Persistent target dominance + strong co-growth without enough pairs
        if checkpoints and not _passes_low_transition_trajectory_gate(s_series, t_series, max_total_files, st["pairs"]):
            continue

        # Assign primary archetype
        if st["consolidation"] > st["pairs"] * 0.5:
            archetype = MigrationArchetype.N_TO_ONE_CONSOLIDATION
        elif st["decomposition"] > st["pairs"] * 0.5:
            archetype = MigrationArchetype.ONE_TO_N_DECOMPOSITION
        elif st["strangler"] > st["pairs"] * 0.5:
            archetype = MigrationArchetype.STRANGLER_FIG
        else:
            archetype = MigrationArchetype.DIRECT_REPLACEMENT

        return {
            "source_language": src,
            "target_language": tgt,
            "archetype": archetype,
            "file_replacements_count": st["pairs"],
            "candidate_commits_count": len(st["commits"]),
            "strangler_count": st["strangler"],
            "consolidation_count": st["consolidation"],
            "decomposition_count": st["decomposition"],
            "source_contraction_pct": contraction_pct,
            "confidence_avg": round(st["conf_sum"] / max(1, st["pairs"]), 2),
        }

    return None


def analyze_repository(
    repo_dir: Path,
    repo_name: str,
    repo_url: str = "",
    target_pairs: Optional[List[Tuple[str, str]]] = None,
    num_samples: int = 10,
    min_commits: int = 30,
    max_commits: int = 15000,
    min_files: int = 20,
    min_lang_files: int = 0,
    min_pairs: int = 1,
    timeout: float = 240.0,
) -> EvolutionReport:
    """End-to-end repository analysis: checkpoints -> cochange -> attribution -> stabilization."""
    commits = get_commit_list(repo_dir)
    total_commits = len(commits)
    if total_commits == 0:
        raise ValueError("EMPTY_REPO")
    if min_commits and total_commits < min_commits:
        raise ValueError(f"OUT_OF_BOUNDS_COMMITS:{total_commits}")
    if max_commits and total_commits > max_commits:
        raise ValueError(f"OUT_OF_BOUNDS_COMMITS:{total_commits}")

    # Sample equidistant checkpoints (0%, 10%, ..., 100%)
    if total_commits <= num_samples + 1:
        sampled = [(i, round((i / max(1, total_commits - 1)) * 100.0, 1), commits[i]) for i in range(total_commits)]
    else:
        sampled = []
        for i in range(num_samples + 1):
            idx = max(0, min(total_commits - 1, int(round((i * (total_commits - 1)) / num_samples))))
            if not sampled or sampled[-1][0] != idx:
                sampled.append((idx, round((i / num_samples) * 100.0, 1), commits[idx]))

    checkpoints: List[CommitPoint] = []
    all_langs: Set[str] = set()
    for step_i, pct, (c_hash, c_date, c_auth, c_email, c_subj) in sampled:
        tot_files, lang_stats = _analyze_tree_at_commit(repo_dir, c_hash)
        for ln in lang_stats:
            all_langs.add(ln)
        checkpoints.append(CommitPoint(
            commit_hash=c_hash,
            short_hash=c_hash[:8],
            commit_date=c_date,
            author_name=c_auth,
            author_email=c_email,
            message=c_subj,
            percentile=pct,
            step_index=step_i,
            total_files=tot_files,
            total_lines=tot_files,
            total_code_lines=tot_files,
            language_loc={k: v.code_lines for k, v in lang_stats.items()},
            language_files={k: v.file_count for k, v in lang_stats.items()},
            language_share={k: v.file_percentage for k, v in lang_stats.items()},
            languages=lang_stats,
        ))

    max_cp_files = max((cp.total_files for cp in checkpoints), default=0)
    if min_files and max_cp_files < min_files:
        raise ValueError(f"OUT_OF_BOUNDS_FILES:{max_cp_files}")

    # Quick pre-filter: if target_pairs requested and neither language appears in any checkpoint, skip full log
    if target_pairs:
        allowed_langs = {l.lower() for pair in target_pairs for l in pair}
        if not any(l.lower() in allowed_langs for l in all_langs):
            return EvolutionReport(
                repo_name=repo_name,
                repo_url=repo_url or f"https://github.com/{repo_name}",
                timestamp=datetime.now(timezone.utc).isoformat(),
                start_ref=commits[0][0],
                end_ref=commits[-1][0],
                repo_head_date=commits[-1][1],
                total_commits_in_range=total_commits,
                baseline_commits_per_30d=0.0,
                checkpoints=checkpoints,
                all_languages=sorted(all_langs),
                primary_migration_pair=None,
            )
        if min_lang_files > 0:
            max_pair_lang_files = max(
                (
                    max(cp.language_files.get(src, 0) + cp.language_files.get(tgt, 0) for src, tgt in target_pairs)
                    for cp in checkpoints
                ),
                default=0,
            )
            if max_pair_lang_files < min_lang_files:
                raise ValueError(f"OUT_OF_BOUNDS_LANG_FILES:{max_pair_lang_files}")

    # Full-body single-pass commit mining (zero-blob --raw mode for sub-second speed on blobless clones)
    all_candidates, commit_timeline, baseline_per_30d = stream_repository_commits(
        repo_dir=repo_dir,
        use_numstat=False,
        timeout=timeout,
    )

    primary_pair = determine_primary_migration_pair(
        checkpoints,
        all_candidates,
        target_pairs=target_pairs,
        min_pairs=min_pairs,
    )

    scoped_candidates: List[MigrationCandidate] = []
    stab_commits = []
    episode_summary: Dict[str, Any] = {}

    if primary_pair:
        p_src = primary_pair["source_language"]
        p_tgt = primary_pair["target_language"]
        for c in all_candidates:
            sp = [p for p in c.replacement_pairs if p.source_language == p_src and p.target_language == p_tgt]
            sb = [b for b in c.decomposition_bundles if b.source_language == p_src and b.target_language == p_tgt]
            if sp or sb:
                c.source_language = p_src
                c.target_language = p_tgt
                c.replacement_pairs = sp
                c.decomposition_bundles = sb
                c.includes_tests = any(p.is_test for p in sp)
                scoped_candidates.append(c)

        # Point-in-time agent config check on migration commits (sample up to first/mid/last if huge)
        check_indices = (
            range(len(scoped_candidates))
            if len(scoped_candidates) <= 15
            else sorted({0, len(scoped_candidates) // 4, len(scoped_candidates) // 2, (3 * len(scoped_candidates)) // 4, len(scoped_candidates) - 1})
        )
        for idx in check_indices:
            c = scoped_candidates[idx]
            has_cfg, cfg_files = check_agent_config_at_commit(repo_dir, c.commit_hash)
            c.attribution.has_agent_config_at_sha = has_cfg
            c.attribution.agent_config_files = cfg_files

        # Level-3 episode attribution summary
        cohort_info = assign_episode_cohort(scoped_candidates)

        # Post-migration stabilization (+30d / +60d)
        stab_commits, stab_summary = extract_stabilization_commits(
            repo_name=repo_name,
            source_lang=p_src,
            target_lang=p_tgt,
            candidates=scoped_candidates,
            commit_timeline=commit_timeline,
            repo_head_date=commits[-1][1],
        )

        # Episode trajectory metrics (RQ2)
        first_d = cohort_info["first_migration_date"]
        last_d = cohort_info["last_migration_date"]
        duration_days = 0.0
        if first_d and last_d:
            try:
                d0 = datetime.fromisoformat(first_d)
                d1 = datetime.fromisoformat(last_d)
                duration_days = round(max(0.0, (d1 - d0).total_seconds() / 86400.0), 2)
            except Exception:
                pass

        test_comig_commits = sum(1 for c in scoped_candidates if c.includes_tests)
        test_comig_rate = round((test_comig_commits / max(1, len(scoped_candidates))) * 100.0, 2)

        episode_summary = {
            **cohort_info,
            **stab_summary,
            "primary_archetype": primary_pair["archetype"],
            "source_language": p_src,
            "target_language": p_tgt,
            "duration_days": duration_days,
            "migration_commits_count": len(scoped_candidates),
            "total_pairs_count": primary_pair["file_replacements_count"],
            "strangler_pairs_count": primary_pair["strangler_count"],
            "consolidation_count": primary_pair["consolidation_count"],
            "decomposition_count": primary_pair["decomposition_count"],
            "source_contraction_pct": primary_pair["source_contraction_pct"],
            "confidence_avg": primary_pair["confidence_avg"],
            "test_comigration_rate": test_comig_rate,
        }

    return EvolutionReport(
        repo_name=repo_name,
        repo_url=repo_url or f"https://github.com/{repo_name}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        start_ref=commits[0][0],
        end_ref=commits[-1][0],
        repo_head_date=commits[-1][1],
        total_commits_in_range=total_commits,
        baseline_commits_per_30d=baseline_per_30d,
        checkpoints=checkpoints,
        all_languages=sorted(all_langs),
        primary_migration_pair=primary_pair,
        migration_candidates=scoped_candidates,
        stabilization_commits=stab_commits,
        episode_summary=episode_summary,
    )
