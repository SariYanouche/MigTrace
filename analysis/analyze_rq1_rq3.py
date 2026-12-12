"""RQ1-RQ3 statistical analysis suite on the locked MigTrace corpus.

Implements:
  - RQ1: Scale, tempo, archetypes, test co-migration, migration-intent rate, agent tool breakdown,
         structural match-type breakdown (Kruskal-Wallis, pairwise MWU + Cliff's delta +
         Holm-Bonferroni, commit_explicit sensitivity).
  - RQ2: Clean PR collaboration patterns & post-migration actor attribution
         (true human-after-agent vs agent-after-agent follow-up and bugfix commits).
  - RQ3: 30d/60d stabilization & bugfix tax (strictly non-censored) with FOUR confounder controls:
         1. Duration-matched big-bang subgroup (duration_days <= 7)
         2. Multivariate OLS with HC3 heteroskedasticity-robust SEs controlling for all 7 cohort dummies
            (ref = pure pre_llm_human) + log(stars), log(pairs), log(duration),
            log(baseline_commits_per_30d), log(pairs_per_commit)
         3. File-level analysis (strict commit-explicit + full Tier-1 commit+PR effective J2K/Agent pools)
            with 2,000x repo-clustered bootstrap 95% CIs
         4. Within-repo longitudinal paired Wilcoxon signed-rank test (exact same repository!)

Usage:
    python scripts/analyze_rq1_rq3.py
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_DIR = REPO_ROOT / "data" / "clean_locked"
SOURCE_DB = REPO_ROOT / "data" / "migtrace_screened.db"
OUT_DIR = REPO_ROOT / "data" / "rq1_rq3_results"

BOOT_SEED = 20270310
BOOT_REPS = 2000


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    """Compute Cliff's delta (positive => x > y) using MWU rank identity and Romano magnitude."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan"), "na"
    u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    d = (2.0 * u) / (nx * ny) - 1.0
    ad = abs(d)
    mag = "negligible" if ad < 0.147 else "small" if ad < 0.33 else "medium" if ad < 0.474 else "large"
    return float(d), mag


def mwu_cliffs(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    xa = xa[~np.isnan(xa)]
    ya = ya[~np.isnan(ya)]
    if len(xa) == 0 or len(ya) == 0:
        return {
            "nx": len(xa), "ny": len(ya),
            "med_x": float("nan"), "med_y": float("nan"),
            "mean_x": float("nan"), "mean_y": float("nan"),
            "delta": float("nan"), "mag": "na", "p": float("nan"),
        }
    res = stats.mannwhitneyu(xa, ya, alternative="two-sided")
    d, mag = cliffs_delta(xa, ya)
    return {
        "nx": int(len(xa)),
        "ny": int(len(ya)),
        "med_x": float(np.median(xa)),
        "med_y": float(np.median(ya)),
        "mean_x": float(np.mean(xa)),
        "mean_y": float(np.mean(ya)),
        "delta": round(d, 4),
        "mag": mag,
        "p": float(res.pvalue),
    }


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda t: (1.0 if math.isnan(t[1]) else t[1]))
    adj = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        if math.isnan(p):
            adj[orig_i] = float("nan")
        else:
            val = min(1.0, p * (m - rank))
            running_max = max(running_max, val)
            adj[orig_i] = running_max
    return adj


def sig_stars(p: float) -> str:
    if math.isnan(p):
        return "na"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def ols_hc3(y: np.ndarray, X: np.ndarray, col_names: List[str]) -> Dict[str, Any]:
    """Ordinary Least Squares with HC3 heteroskedasticity-robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h = np.sum((X @ XtX_inv) * X, axis=1)
    h = np.clip(h, 0.0, 0.999)
    w = (resid / (1.0 - h)) ** 2
    meat = X.T @ (X * w[:, None])
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(1e-18, np.diag(cov_hc3)))
    t_stat = beta / se
    df = max(1, n - k)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=df)
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - k)
    rows = []
    for name, b, s, t, p in zip(col_names, beta, se, t_stat, p_vals):
        rows.append({
            "term": name,
            "coef": round(float(b), 4),
            "se_hc3": round(float(s), 4),
            "t": round(float(t), 3),
            "p": float(p),
            "sig": sig_stars(float(p)),
        })
    return {"n": int(n), "k": int(k), "r2": round(r2, 4), "adj_r2": round(adj_r2, 4), "terms": rows}


def repo_cluster_bootstrap_rate(
    df_grp: pd.DataFrame,
    num_col: str,
    reps: int = BOOT_REPS,
    seed: int = BOOT_SEED,
) -> Dict[str, float]:
    """Compute pooled file rate & 95% CI via repo-level cluster bootstrap."""
    if df_grp.empty:
        return {"n_repos": 0, "n_files": 0, "rate": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"), "repo_macro_mean": float("nan")}
    g = df_grp.groupby("repo_name", sort=False).agg(
        n_files=(num_col, "size"),
        num_sum=(num_col, "sum"),
    )
    nums = g["num_sum"].to_numpy(dtype=float)
    dens = g["n_files"].to_numpy(dtype=float)
    n_repos = len(nums)
    pooled = float(nums.sum() / dens.sum())
    macro = float(np.mean(nums / dens))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_repos, size=(reps, n_repos))
    boot_rates = nums[idx].sum(axis=1) / np.maximum(1.0, dens[idx].sum(axis=1))
    lo, hi = np.percentile(boot_rates, [2.5, 97.5])
    return {
        "n_repos": int(n_repos),
        "n_files": int(dens.sum()),
        "rate": float(pooled),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "repo_macro_mean": float(macro),
    }


def fmt_med_iqr(s: pd.Series, dec: int = 1) -> str:
    arr = s.dropna().to_numpy(dtype=float)
    if len(arr) == 0:
        return "n=0"
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return f"{med:.{dec}f} ({q25:.{dec}f}–{q75:.{dec}f})"


def main() -> None:
    global LOCK_DIR, SOURCE_DB, OUT_DIR
    ap = argparse.ArgumentParser(description="Run RQ1-RQ3 statistical analyses on the locked MigTrace corpus.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset root containing clean_locked/ and screened DB")
    ap.add_argument("--db", type=Path, default=None, help="Optional override path to screened SQLite DB")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for report and stats JSON")
    args = ap.parse_args()
    LOCK_DIR = (args.data_dir / "clean_locked").resolve()
    SOURCE_DB = (args.db or (args.data_dir / "migtrace_screened.db")).resolve()
    OUT_DIR = (args.out_dir or (args.data_dir / "rq1_rq3_results")).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ep = pd.read_csv(LOCK_DIR / "episodes_clean.csv")
    prs = pd.read_csv(LOCK_DIR / "pull_requests_clean.csv")
    fps = pd.read_csv(LOCK_DIR / "file_pairs_clean.csv", low_memory=False)

    ep["cmts_30d_per_file"] = ep["stabilization_30d_commits"] / ep["migrated_target_files_count"].clip(lower=1)
    ep["cmts_30d_norm_baseline"] = ep["stabilization_30d_commits"] / ep["baseline_commits_per_30d"].clip(lower=1.0)
    ep["has_revert"] = (ep["reverts_count"] > 0).astype(int)
    ep["has_java_reintro"] = (ep["reintro_java_60d_commits"] > 0).astype(int)
    ep["is_strangler"] = (ep["primary_archetype"] == "Strangler Fig (Multi-Commit)").astype(int)

    md: List[str] = []
    out_json: Dict[str, Any] = {
        "lock_dir": str(LOCK_DIR),
        "n_episodes": int(len(ep)),
        "n_prs": int(len(prs)),
        "n_file_pairs": int(len(fps)),
    }

    lock_ver = json.loads((LOCK_DIR / "LOCK_MANIFEST.json").read_text(encoding="utf-8")).get("lock_version", "j2k_full_v2")
    md.append(f"# RQ1–RQ3 Statistical Results (`{lock_ver}`)")
    md.append(f"- Canonical deduplicated episodes: **{len(ep):,d}** | Clean PRs: **{len(prs):,d}** (100% PR-enriched) | Canonical file pairs: **{len(fps):,d}**")
    md.append("- Uniform v2 quality gates across all cohorts: `stars >= 5`, `commits 30..50,000`, `files >= 25`, `java+kotlin >= 15`, `pairs >= 5`, `<20%` contamination quarantine (`legacy_with_late_agent` / `legacy_with_partial_j2k`).")
    md.append("- All pairwise tests use two-sided Mann–Whitney U with **Cliff's $\\delta$** and **Holm–Bonferroni** adjustment (`p_holm`).\n")

    # ==================================================================
    # RQ1: PREVALENCE, SCALE, TEMPO, ARCHETYPES & STRUCTURAL MATCH TYPES
    # ==================================================================
    md.append("## RQ1 — Migration Scale, Tempo, Archetypes & Test Co-Migration\n")
    cohort_order = [
        "agent_dominant",
        "human_agent_collab",
        "deterministic_j2k",
        "pre_llm_human",
        "recent_unattributed",
        "transition_2022_2024",
        "legacy_with_late_agent",
        "legacy_with_partial_j2k",
    ]
    md.append("### Table 1A: Episode-Level Medians (IQR) Across All 8 Locked Cohorts")
    md.append("| Cohort | N | Stars | File Pairs | Mig Commits | Pairs/Commit | Duration (d) | Contraction (%) | Test Co-Mig (%) | Intent Cmts (%) | Strangler (%) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rq1_desc: Dict[str, Any] = {}
    for coh in cohort_order:
        sub = ep[ep["clean_cohort_label"] == coh]
        if len(sub) == 0:
            continue
        rq1_desc[coh] = {
            "n": int(len(sub)),
            "stars_med": float(sub["stars"].median()),
            "pairs_med": float(sub["total_pairs_count"].median()),
            "cmts_med": float(sub["migration_commits_count"].median()),
            "ppc_med": float(sub["pairs_per_commit"].median()),
            "dur_med": float(sub["duration_days"].median()),
            "contr_med": float(sub["source_contraction_pct"].median()),
            "test_med": float(sub["test_comigration_rate_pct"].median()),
            "test_mean": float(sub["test_comigration_rate_pct"].mean()),
            "intent_med": float(sub["pct_commits_with_migration_intent"].median()),
            "strangler_pct": round(100.0 * float(sub["is_strangler"].mean()), 2),
        }
        md.append(
            f"| `{coh}` | {len(sub):,d} | {fmt_med_iqr(sub['stars'], 0)} | {fmt_med_iqr(sub['total_pairs_count'], 0)} | "
            f"{fmt_med_iqr(sub['migration_commits_count'], 0)} | {fmt_med_iqr(sub['pairs_per_commit'], 2)} | "
            f"{fmt_med_iqr(sub['duration_days'], 0)} | {fmt_med_iqr(sub['source_contraction_pct'], 1)} | "
            f"{fmt_med_iqr(sub['test_comigration_rate_pct'], 1)} | {fmt_med_iqr(sub['pct_commits_with_migration_intent'], 1)} | "
            f"{100*sub['is_strangler'].mean():.1f}% |"
        )
    out_json["rq1_descriptives"] = rq1_desc

    primary_4 = ["agent_dominant", "human_agent_collab", "deterministic_j2k", "pre_llm_human"]
    rq1_metrics = [
        ("total_pairs_count", "File pairs"),
        ("migration_commits_count", "Migration commits"),
        ("pairs_per_commit", "Pairs / commit"),
        ("duration_days", "Duration (days)"),
        ("source_contraction_pct", "Source contraction (%)"),
        ("test_comigration_rate_pct", "Test co-migration (%)"),
    ]
    kw_rq1 = {}
    md.append("\n### Table 1B: Omnibus Kruskal–Wallis (4 Primary Cohorts) & Pairwise Holm–Bonferroni Contrasts")
    for col, lbl in rq1_metrics:
        groups = [ep.loc[ep["clean_cohort_label"] == c, col].dropna().to_numpy() for c in primary_4]
        h_stat, kw_p = stats.kruskal(*groups)
        kw_rq1[col] = {"H": round(float(h_stat), 3), "p": float(kw_p), "sig": sig_stars(float(kw_p))}
        md.append(f"- **Kruskal–Wallis `{lbl}`:** $H = {h_stat:.2f}$, $p = {kw_p:.3g}$ ({sig_stars(float(kw_p))})")
    out_json["rq1_kruskal"] = kw_rq1

    pairwise_specs = [
        ("agent_dominant", "pre_llm_human"),
        ("agent_dominant", "recent_unattributed"),
        ("agent_dominant", "human_agent_collab"),
        ("agent_dominant", "deterministic_j2k"),
        ("human_agent_collab", "pre_llm_human"),
        ("deterministic_j2k", "pre_llm_human"),
    ]

    def run_pairwise_block(df_in: pd.DataFrame, metrics: List[Tuple[str, str]], strict_only: bool = False) -> Dict[str, Any]:
        res_block: Dict[str, Any] = {}
        for col, _ in metrics:
            raw_results = []
            for c1, c2 in pairwise_specs:
                s1 = df_in[df_in["clean_cohort_label"] == c1]
                s2 = df_in[df_in["clean_cohort_label"] == c2]
                if strict_only:
                    if c1 in ("agent_dominant", "human_agent_collab", "deterministic_j2k"):
                        s1 = s1[s1["attribution_tier"] == "commit_explicit"]
                    if c2 in ("agent_dominant", "human_agent_collab", "deterministic_j2k"):
                        s2 = s2[s2["attribution_tier"] == "commit_explicit"]
                r = mwu_cliffs(s1[col], s2[col])
                r["pair"] = f"{c1} vs {c2}"
                raw_results.append(r)
            p_adj = holm_bonferroni([r["p"] for r in raw_results])
            for r, pa in zip(raw_results, p_adj):
                r["p_holm"] = float(pa)
                r["sig_holm"] = sig_stars(float(pa))
            res_block[col] = raw_results
        return res_block

    rq1_pw_all = run_pairwise_block(ep, rq1_metrics, strict_only=False)
    rq1_pw_strict = run_pairwise_block(ep, rq1_metrics, strict_only=True)
    out_json["rq1_pairwise_primary"] = rq1_pw_all
    out_json["rq1_pairwise_strict_commit_explicit"] = rq1_pw_strict

    md.append("\n| Contrast | Metric | Med X vs Y | Cliff's δ (mag) | p_holm (Primary) | δ / p_holm (Strict Commit-Only) |")
    md.append("|---|---|---:|---:|---:|---:|")
    for col, lbl in rq1_metrics:
        for r_all, r_st in zip(rq1_pw_all[col], rq1_pw_strict[col]):
            if r_all["p_holm"] < 0.05 or r_st["p_holm"] < 0.05 or r_all["pair"].startswith("agent_dominant vs pre_llm"):
                md.append(
                    f"| `{r_all['pair']}` | {lbl} | {r_all['med_x']:.1f} vs {r_all['med_y']:.1f} | "
                    f"{r_all['delta']:+.3f} ({r_all['mag']}) | {r_all['p_holm']:.3g} ({r_all['sig_holm']}) | "
                    f"{r_st['delta']:+.3f} / {r_st['p_holm']:.3g} ({r_st['sig_holm']}) |"
                )

    ag_ep = ep[ep["clean_cohort_label"].isin(["agent_dominant", "human_agent_collab"])]
    md.append(f"\n### Table 1C: Breakdown by Primary Coding Agent (Tier-1 AI Agent, N={len(ag_ep)})")
    md.append("| Agent | Total | Agent-Dominant | Collab | Commit-Explicit | Has Agent Config | Med Pairs | Med Pairs/Cmt | Med Dur (d) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    ag_tool_stats = {}
    for ag_name, g in ag_ep.groupby("clean_primary_agent"):
        ag_tool_stats[ag_name] = {
            "n": int(len(g)),
            "agent_dominant": int((g["clean_cohort_label"] == "agent_dominant").sum()),
            "human_agent_collab": int((g["clean_cohort_label"] == "human_agent_collab").sum()),
            "commit_explicit": int((g["attribution_tier"] == "commit_explicit").sum()),
            "has_config": int(g["has_agent_config_during_migration"].sum()),
            "med_pairs": float(g["total_pairs_count"].median()),
            "med_ppc": float(g["pairs_per_commit"].median()),
            "med_dur": float(g["duration_days"].median()),
        }
    for ag_name, st in sorted(ag_tool_stats.items(), key=lambda kv: -kv[1]["n"]):
        md.append(
            f"| {ag_name} | {st['n']} | {st['agent_dominant']} | {st['human_agent_collab']} | "
            f"{st['commit_explicit']} | {st['has_config']} | {st['med_pairs']:.0f} | {st['med_ppc']:.1f} | {st['med_dur']:.0f} |"
        )
    out_json["rq1_by_agent_tool"] = ag_tool_stats

    def classify_fp_strict(row: pd.Series) -> str:
        lbl = row["clean_commit_actor_label"]
        dt = str(row["commit_date"])[:10]
        if lbl in ("explicit_agent_trailer", "explicit_agent_author"):
            return "explicit_ai_agent"
        if lbl == "explicit_j2k_tool":
            return "explicit_j2k"
        if dt <= "2022-10-31":
            return "pre_llm_human"
        if dt >= "2025-01-01":
            return "recent_2025_unattributed"
        return "transition_2022_2024"

    def classify_fp_effective(row: pd.Series) -> str:
        lbl = row["clean_effective_actor_label"]
        dt = str(row["commit_date"])[:10]
        if lbl in ("explicit_agent_trailer", "explicit_agent_author", "pr_attributed_agent"):
            return "effective_ai_agent"
        if lbl in ("explicit_j2k_tool", "pr_attributed_j2k"):
            return "effective_j2k"
        if dt <= "2022-10-31":
            return "pre_llm_human"
        if dt >= "2025-01-01":
            return "recent_2025_unattributed"
        return "transition_2022_2024"

    fps["actor_group_strict"] = fps.apply(classify_fp_strict, axis=1)
    fps["actor_group_eff"] = fps.apply(classify_fp_effective, axis=1)

    md.append("\n### Table 1D: Structural File-Matching Modes by Migrating Commit Actor (Full Tier-1 Commit+PR)")
    md.append("| Migrating Actor (Commit+PR) | File Pairs | Exact Basename | Renamed (Subtoken/Norm) | Phased Strangler (1:1) | Structural Restruct (N:1 / 1:N) | Test Pairs (%) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    fp_match_summary = {}
    for grp in ["effective_ai_agent", "effective_j2k", "pre_llm_human", "recent_2025_unattributed", "transition_2022_2024"]:
        sub = fps[fps["actor_group_eff"] == grp]
        n = len(sub)
        if n == 0:
            continue
        exact = (sub["match_type"] == "same_basename").mean() * 100
        ren = sub["match_type"].isin(["subtoken_similarity", "normalized_stem"]).mean() * 100
        strang = sub["match_type"].isin(["strangler_exact", "strangler_subtoken", "strangler_normalized"]).mean() * 100
        struct = sub["match_type"].isin(["strangler_consolidation", "strangler_decomposition", "1_to_n_decomposition", "n_to_1_consolidation", "header_impl_consolidation"]).mean() * 100
        tst = sub["is_test"].mean() * 100
        fp_match_summary[grp] = {
            "n": int(n), "exact_pct": round(exact, 2), "renamed_pct": round(ren, 2),
            "strangler_pct": round(strang, 2), "restruct_pct": round(struct, 2), "test_pct": round(tst, 2),
        }
        md.append(f"| `{grp}` | {n:,d} | {exact:.1f}% | {ren:.1f}% | {strang:.1f}% | {struct:.1f}% | {tst:.1f}% |")
    out_json["rq1_structural_match_types"] = fp_match_summary

    # ==================================================================
    # RQ2: HUMAN-AGENT COLLABORATION (PRs + POST-MIGRATION ACTOR SPLIT)
    # ==================================================================
    md.append("\n## RQ2 — Human–Agent Collaboration Workflows & Post-Migration Cleanup Ownership\n")
    md.append("### Table 2A: Clean PR Collaboration Patterns (`pull_requests_clean.csv`)")
    pr_pat_stats = {}
    md.append("| Clean PR Pattern | PRs | Share (All) | Share (Agent PRs) | Med Total Cmts | Med Agent Cmts | Med Human Cmts |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    agent_pr_pats = {"agent_only", "human_agent_interleaved", "agent_then_human", "agent_pr_unattributed_commits"}
    n_agent_prs = int(prs["clean_pr_actor_pattern"].isin(agent_pr_pats).sum())
    for pat, g in sorted(prs.groupby("clean_pr_actor_pattern"), key=lambda kv: -len(kv[1])):
        sh_all = 100.0 * len(g) / len(prs)
        sh_ag = f"{100.0 * len(g) / max(1, n_agent_prs):.1f}%" if pat in agent_pr_pats else "—"
        pr_pat_stats[pat] = {
            "n": int(len(g)),
            "share_all_pct": round(sh_all, 2),
            "med_total_cmts": float(g["total_commits"].median()),
            "med_agent_cmts": float(g["agent_commits"].median()),
            "med_human_cmts": float(g["human_commits"].median()),
        }
        md.append(
            f"| `{pat}` | {len(g):,d} | {sh_all:.2f}% | {sh_ag} | {g['total_commits'].median():.1f} | "
            f"{g['agent_commits'].median():.1f} | {g['human_commits'].median():.1f} |"
        )
    out_json["rq2_pr_patterns"] = pr_pat_stats

    canonical_set = set(ep["repo_name"])
    ep_cohort_map = dict(zip(ep["repo_name"], ep["clean_cohort_label"]))

    fps_sorted = fps.sort_values("commit_date")
    first_fp = fps_sorted.drop_duplicates(subset=["repo_name", "target_file"], keep="first")
    file_actor_strict_map = dict(zip(zip(first_fp["repo_name"], first_fp["target_file"]), first_fp["actor_group_strict"]))

    bugfix_re = re.compile(
        r"\b(fix(es|ed|ing)?|bug(fix)?|crash|npe|nullpointer|null\s*safety|revert(ed|ing)?|error|broken|hotfix|patch|regression)\b",
        re.I,
    )

    followup_owner: Dict[str, Counter] = defaultdict(Counter)
    followup_bugfix_owner: Dict[str, Counter] = defaultdict(Counter)

    con = sqlite3.connect(f"file:{SOURCE_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    for r in con.execute(
        "SELECT repo_name, target_file, commit_date, subject, is_revert, reintroduces_source_lang, actor_label "
        "FROM stabilization_commits WHERE days_after_migration <= 60"
    ):
        rn = r["repo_name"]
        if rn not in canonical_set:
            continue
        if file_actor_strict_map.get((rn, r["target_file"])) != "explicit_ai_agent":
            continue
        coh = ep_cohort_map.get(rn, "other")
        dt10 = (r["commit_date"] or "")[:10]
        al = r["actor_label"]
        owner = "ai_agent" if (al in ("explicit_agent_trailer", "explicit_agent_author") and dt10 >= "2023-01-01") else "human_unattributed"
        followup_owner[coh][owner] += 1
        followup_owner["ALL_AGENT_FILES"][owner] += 1
        is_bf = bool(r["is_revert"]) or bool(r["reintroduces_source_lang"]) or bool(bugfix_re.search(r["subject"] or ""))
        if is_bf:
            followup_bugfix_owner[coh][owner] += 1
            followup_bugfix_owner["ALL_AGENT_FILES"][owner] += 1
    con.close()

    md.append("\n### Table 2B: Who Modifies / Fixes Explicit AI-Agent-Migrated Files Within 60 Days?")
    md.append("| Cohort | 60d File-Touch Events | Human Follow-Up (%) | AI Agent Follow-Up (%) | 60d Bugfix/Revert Events | Human Bugfix (%) | AI Agent Bugfix (%) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    rq2_followup = {}
    for k in ["ALL_AGENT_FILES", "agent_dominant", "human_agent_collab", "legacy_with_late_agent"]:
        tot = sum(followup_owner[k].values())
        h = followup_owner[k]["human_unattributed"]
        a = followup_owner[k]["ai_agent"]
        btot = sum(followup_bugfix_owner[k].values())
        bh = followup_bugfix_owner[k]["human_unattributed"]
        ba = followup_bugfix_owner[k]["ai_agent"]
        rq2_followup[k] = {
            "total_events_60d": int(tot),
            "human_pct": round(100.0 * h / max(1, tot), 1),
            "agent_pct": round(100.0 * a / max(1, tot), 1),
            "bugfix_events_60d": int(btot),
            "human_bugfix_pct": round(100.0 * bh / max(1, btot), 1),
            "agent_bugfix_pct": round(100.0 * ba / max(1, btot), 1),
        }
        md.append(
            f"| `{k}` | {tot:,d} | {100*h/max(1,tot):.1f}% | {100*a/max(1,tot):.1f}% | "
            f"{btot:,d} | {100*bh/max(1,btot):.1f}% | {100*ba/max(1,btot):.1f}% |"
        )
    out_json["rq2_post_migration_followup_ownership"] = rq2_followup

    ag_nc60 = ep[
        (ep["clean_cohort_label"].isin(["agent_dominant", "human_agent_collab"]))
        & (ep["attribution_tier"] == "commit_explicit")
        & (ep["right_censored_60d"] == 0)
    ]
    md.append(
        f"\n- Across **{len(ag_nc60)}** non-censored (>=60d) commit-explicit AI-agent episodes: "
        f"**{100*(ag_nc60['true_human_after_agent_fix_commits_60d'] > 0).mean():.1f}%** have >=1 human follow-up commit on agent-migrated files "
        f"(median `{ag_nc60['true_human_after_agent_fix_commits_60d'].median():.1f}` commits), while "
        f"**{100*(ag_nc60['true_agent_after_agent_fix_commits_60d'] > 0).mean():.1f}%** have >=1 agent self-follow-up commit "
        f"(median `{ag_nc60['true_agent_after_agent_fix_commits_60d'].median():.1f}` commits)."
    )

    # ==================================================================
    # RQ3: POST-MIGRATION STABILIZATION & 4 CONFOUNDER CONTROLS
    # ==================================================================
    md.append("\n## RQ3 — Post-Migration Stabilization, Rework & Bugfix Tax (Strictly Non-Censored)\n")
    ep30 = ep[(ep["right_censored_30d"] == 0) & (ep["migrated_target_files_count"] > 0)].copy()
    ep60 = ep[(ep["right_censored_60d"] == 0) & (ep["migrated_target_files_count"] > 0)].copy()

    md.append("### Table 3A: Episode-Level Non-Censored 30d & 60d Stabilization")
    md.append("| Cohort | n30 | 30d Touched (%) | 30d Bugfix/Rev Files (%) | 30d Cmts/File | Baseline Cmts/30d | 30d Norm/Baseline | Has Revert (%) | n60 | 60d Touched (%) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    rq3_desc = {}
    for coh in cohort_order:
        s30 = ep30[ep30["clean_cohort_label"] == coh]
        s60 = ep60[ep60["clean_cohort_label"] == coh]
        if len(s30) == 0 and len(s60) == 0:
            continue
        rq3_desc[coh] = {
            "n30": int(len(s30)),
            "n60": int(len(s60)),
            "t30_med": float(s30["stabilization_30d_touched_pct"].median()) if len(s30) else float("nan"),
            "bf30_med": float(s30["stabilization_30d_bugfix_pct"].median()) if len(s30) else float("nan"),
            "cpf30_med": float(s30["cmts_30d_per_file"].median()) if len(s30) else float("nan"),
            "base30_med": float(s30["baseline_commits_per_30d"].median()) if len(s30) else float("nan"),
            "norm30_med": float(s30["cmts_30d_norm_baseline"].median()) if len(s30) else float("nan"),
            "rev_pct": round(100.0 * float(s30["has_revert"].mean()), 1) if len(s30) else float("nan"),
            "t60_med": float(s60["stabilization_60d_touched_pct"].median()) if len(s60) else float("nan"),
        }
        md.append(
            f"| `{coh}` | {len(s30):,d} | {fmt_med_iqr(s30['stabilization_30d_touched_pct'], 1)} | "
            f"{fmt_med_iqr(s30['stabilization_30d_bugfix_pct'], 1)} | {fmt_med_iqr(s30['cmts_30d_per_file'], 2)} | "
            f"{fmt_med_iqr(s30['baseline_commits_per_30d'], 1)} | {fmt_med_iqr(s30['cmts_30d_norm_baseline'], 2)} | "
            f"{100*s30['has_revert'].mean():.1f}% | {len(s60):,d} | {fmt_med_iqr(s60['stabilization_60d_touched_pct'], 1)} |"
        )
    out_json["rq3_episode_descriptives"] = rq3_desc

    rq3_metrics_30 = [
        ("stabilization_30d_touched_pct", "30d touched (%)"),
        ("stabilization_30d_bugfix_pct", "30d bugfix/revert files (%)"),
        ("cmts_30d_per_file", "30d commits / file"),
        ("cmts_30d_norm_baseline", "30d cmts / baseline"),
    ]
    rq3_pw30_all = run_pairwise_block(ep30, rq3_metrics_30, strict_only=False)
    rq3_pw30_strict = run_pairwise_block(ep30, rq3_metrics_30, strict_only=True)
    rq3_pw60_all = run_pairwise_block(ep60, [("stabilization_60d_touched_pct", "60d touched (%)")], strict_only=False)
    rq3_pw60_strict = run_pairwise_block(ep60, [("stabilization_60d_touched_pct", "60d touched (%)")], strict_only=True)
    out_json["rq3_pairwise_30d_primary"] = rq3_pw30_all
    out_json["rq3_pairwise_30d_strict"] = rq3_pw30_strict
    out_json["rq3_pairwise_60d_primary"] = rq3_pw60_all
    out_json["rq3_pairwise_60d_strict"] = rq3_pw60_strict

    md.append("\n### Table 3B: RQ3 Pairwise Holm–Bonferroni Contrasts (Primary vs Strict Commit-Explicit)")
    md.append("| Contrast | Metric | Med X vs Y | Cliff's δ (mag) | p_holm (Primary) | δ / p_holm (Strict Commit-Only) |")
    md.append("|---|---|---:|---:|---:|---:|")
    for col, lbl in rq3_metrics_30:
        for r_all, r_st in zip(rq3_pw30_all[col], rq3_pw30_strict[col]):
            md.append(
                f"| `{r_all['pair']}` | {lbl} | {r_all['med_x']:.2f} vs {r_all['med_y']:.2f} | "
                f"{r_all['delta']:+.3f} ({r_all['mag']}) | {r_all['p_holm']:.3g} ({r_all['sig_holm']}) | "
                f"{r_st['delta']:+.3f} / {r_st['p_holm']:.3g} ({r_st['sig_holm']}) |"
            )
    for r_all, r_st in zip(rq3_pw60_all["stabilization_60d_touched_pct"], rq3_pw60_strict["stabilization_60d_touched_pct"]):
        md.append(
            f"| `{r_all['pair']}` | 60d touched (%) | {r_all['med_x']:.1f} vs {r_all['med_y']:.1f} | "
            f"{r_all['delta']:+.3f} ({r_all['mag']}) | {r_all['p_holm']:.3g} ({r_all['sig_holm']}) | "
            f"{r_st['delta']:+.3f} / {r_st['p_holm']:.3g} ({r_st['sig_holm']}) |"
        )

    # ---- Confounder Control 1: Big-Bang Duration-Matched (duration_days <= 7) ----
    bb30 = ep30[ep30["duration_days"] <= 7]
    md.append("\n### Confounder Control 1 — Duration-Matched Big-Bang Subgroup (`duration_days <= 7`, non-censored 30d)")
    md.append("| Contrast (Big-Bang <=7d) | nX vs nY | 30d Touched Med X vs Y | δ (p) | 30d Bugfix Med X vs Y | δ (p) | 30d Cmts/File Med X vs Y | δ (p) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    bb_out = []
    for c1, c2 in [
        ("agent_dominant", "pre_llm_human"),
        ("agent_dominant", "recent_unattributed"),
        ("agent_dominant", "deterministic_j2k"),
    ]:
        s1 = bb30[bb30["clean_cohort_label"] == c1]
        s2 = bb30[bb30["clean_cohort_label"] == c2]
        rt = mwu_cliffs(s1["stabilization_30d_touched_pct"], s2["stabilization_30d_touched_pct"])
        rb = mwu_cliffs(s1["stabilization_30d_bugfix_pct"], s2["stabilization_30d_bugfix_pct"])
        rc = mwu_cliffs(s1["cmts_30d_per_file"], s2["cmts_30d_per_file"])
        bb_out.append({"pair": f"{c1} vs {c2}", "touched_30d": rt, "bugfix_30d": rb, "cmts_per_file": rc})
        md.append(
            f"| `{c1}` vs `{c2}` | {rt['nx']} vs {rt['ny']} | {rt['med_x']:.1f}% vs {rt['med_y']:.1f}% | "
            f"{rt['delta']:+.3f} ({rt['p']:.3g} {sig_stars(rt['p'])}) | {rb['med_x']:.1f}% vs {rb['med_y']:.1f}% | "
            f"{rb['delta']:+.3f} ({rb['p']:.3g} {sig_stars(rb['p'])}) | {rc['med_x']:.2f} vs {rc['med_y']:.2f} | "
            f"{rc['delta']:+.3f} ({rc['p']:.3g} {sig_stars(rc['p'])}) |"
        )
    out_json["rq3_confounder1_bigbang"] = bb_out

    # ---- Confounder Control 2: Multivariate OLS with HC3 Robust SEs (all 7 non-ref dummies!) ----
    md.append("\n### Confounder Control 2 — Multivariate OLS (HC3 Robust SEs, ref = pure `pre_llm_human`, non-censored 30d)")
    reg_df = ep30.copy()
    reg_df["d_agent_dominant"] = (reg_df["clean_cohort_label"] == "agent_dominant").astype(float)
    reg_df["d_human_agent_collab"] = (reg_df["clean_cohort_label"] == "human_agent_collab").astype(float)
    reg_df["d_deterministic_j2k"] = (reg_df["clean_cohort_label"] == "deterministic_j2k").astype(float)
    reg_df["d_legacy_late_agent"] = (reg_df["clean_cohort_label"] == "legacy_with_late_agent").astype(float)
    reg_df["d_legacy_partial_j2k"] = (reg_df["clean_cohort_label"] == "legacy_with_partial_j2k").astype(float)
    reg_df["d_recent_unattributed"] = (reg_df["clean_cohort_label"] == "recent_unattributed").astype(float)
    reg_df["d_transition"] = (reg_df["clean_cohort_label"] == "transition_2022_2024").astype(float)
    reg_df["log_stars"] = np.log1p(reg_df["stars"].clip(lower=0))
    reg_df["log_pairs"] = np.log1p(reg_df["total_pairs_count"].clip(lower=0))
    reg_df["log_duration"] = np.log1p(reg_df["duration_days"].clip(lower=0))
    reg_df["log_baseline_30d"] = np.log1p(reg_df["baseline_commits_per_30d"].clip(lower=0))
    reg_df["log_pairs_per_cmt"] = np.log1p(reg_df["pairs_per_commit"].clip(lower=0))

    x_cols = [
        "d_agent_dominant", "d_human_agent_collab", "d_deterministic_j2k",
        "d_legacy_late_agent", "d_legacy_partial_j2k", "d_recent_unattributed", "d_transition",
        "log_stars", "log_pairs", "log_duration", "log_baseline_30d", "log_pairs_per_cmt",
    ]
    X = np.column_stack([np.ones(len(reg_df))] + [reg_df[c].to_numpy(dtype=float) for c in x_cols])
    col_names = ["intercept"] + x_cols

    reg_results = {}
    for dv_name, y_vec in [
        ("stabilization_30d_touched_pct", reg_df["stabilization_30d_touched_pct"].to_numpy(dtype=float)),
        ("stabilization_30d_bugfix_pct", reg_df["stabilization_30d_bugfix_pct"].to_numpy(dtype=float)),
        ("log1p_cmts_30d_per_file", np.log1p(reg_df["cmts_30d_per_file"].to_numpy(dtype=float))),
    ]:
        fit = ols_hc3(y_vec, X, col_names)
        reg_results[dv_name] = fit
        md.append(f"\n**Model DV = `{dv_name}`** ($N = {fit['n']:,d}$, $R^2 = {fit['r2']:.3f}$, Adj $R^2 = {fit['adj_r2']:.3f}$):")
        md.append("| Term | Coef | HC3 SE | t | p | Sig |")
        md.append("|---|---:|---:|---:|---:|---|")
        for t in fit["terms"]:
            md.append(f"| `{t['term']}` | {t['coef']:+.3f} | {t['se_hc3']:.3f} | {t['t']:+.2f} | {t['p']:.3g} | {t['sig']} |")
    out_json["rq3_confounder2_ols_hc3"] = reg_results

    # ---- Confounder Control 3: File-Level Analysis (Full Tier-1 Effective + Strict Commit-Explicit) ----
    ufp = first_fp.copy()
    ufp30 = ufp[ufp["file_right_censored_30d"] == 0].copy()
    ufp30["touched_30d"] = (ufp30["file_stab_30d_commits"] > 0).astype(float)
    ufp30["bugfix_30d"] = (ufp30["file_bugfix_30d_commits"] > 0).astype(float)
    ufp30["ep_cohort"] = ufp30["repo_name"].map(ep_cohort_map)

    md.append("\n### Confounder Control 3 — Unique File-Level Stabilization (Non-Censored >=30d, 2,000x Repo-Clustered Bootstrap 95% CI)")
    md.append("| Migrating Actor (Full Tier-1 Commit+PR) | Repos | Unique Files | Touched 30d (Cluster 95% CI) | Repo-Macro Mean | Bugfix/Revert 30d (Cluster 95% CI) | Mean 30d Touches |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    file_cluster_out = {}
    for grp in ["effective_j2k", "effective_ai_agent", "pre_llm_human", "recent_2025_unattributed", "transition_2022_2024"]:
        sub = ufp30[ufp30["actor_group_eff"] == grp]
        bt = repo_cluster_bootstrap_rate(sub, "touched_30d")
        bb = repo_cluster_bootstrap_rate(sub, "bugfix_30d")
        mean_c = float(sub["file_stab_30d_commits"].mean()) if len(sub) else float("nan")
        file_cluster_out[grp] = {"touched_30d": bt, "bugfix_30d": bb, "mean_30d_touches": round(mean_c, 3)}
        md.append(
            f"| `{grp}` | {bt['n_repos']:,d} | {bt['n_files']:,d} | "
            f"**{100*bt['rate']:.1f}%** [{100*bt['ci_lo']:.1f}–{100*bt['ci_hi']:.1f}%] | {100*bt['repo_macro_mean']:.1f}% | "
            f"**{100*bb['rate']:.1f}%** [{100*bb['ci_lo']:.1f}–{100*bb['ci_hi']:.1f}%] | {mean_c:.2f} |"
        )
    for sub_coh in ["agent_dominant", "human_agent_collab", "legacy_with_late_agent"]:
        sub = ufp30[(ufp30["actor_group_eff"] == "effective_ai_agent") & (ufp30["ep_cohort"] == sub_coh)]
        bt = repo_cluster_bootstrap_rate(sub, "touched_30d")
        bb = repo_cluster_bootstrap_rate(sub, "bugfix_30d")
        mean_c = float(sub["file_stab_30d_commits"].mean()) if len(sub) else float("nan")
        key = f"effective_ai_agent__{sub_coh}"
        file_cluster_out[key] = {"touched_30d": bt, "bugfix_30d": bb, "mean_30d_touches": round(mean_c, 3)}
        md.append(
            f"| `  ↳ {sub_coh}` | {bt['n_repos']:,d} | {bt['n_files']:,d} | "
            f"**{100*bt['rate']:.1f}%** [{100*bt['ci_lo']:.1f}–{100*bt['ci_hi']:.1f}%] | {100*bt['repo_macro_mean']:.1f}% | "
            f"**{100*bb['rate']:.1f}%** [{100*bb['ci_lo']:.1f}–{100*bb['ci_hi']:.1f}%] | {mean_c:.2f} |"
        )
    # Also store strict commit-explicit J2K & AI Agent file-level sensitivity
    for grp in ["explicit_j2k", "explicit_ai_agent"]:
        sub = ufp30[ufp30["actor_group_strict"] == grp]
        bt = repo_cluster_bootstrap_rate(sub, "touched_30d")
        bb = repo_cluster_bootstrap_rate(sub, "bugfix_30d")
        mean_c = float(sub["file_stab_30d_commits"].mean()) if len(sub) else float("nan")
        file_cluster_out[f"strict__{grp}"] = {"touched_30d": bt, "bugfix_30d": bb, "mean_30d_touches": round(mean_c, 3)}
        md.append(
            f"| `strict_commit_only: {grp}` | {bt['n_repos']:,d} | {bt['n_files']:,d} | "
            f"**{100*bt['rate']:.1f}%** [{100*bt['ci_lo']:.1f}–{100*bt['ci_hi']:.1f}%] | {100*bt['repo_macro_mean']:.1f}% | "
            f"**{100*bb['rate']:.1f}%** [{100*bb['ci_lo']:.1f}–{100*bb['ci_hi']:.1f}%] | {mean_c:.2f} |"
        )
    out_json["rq3_confounder3_file_cluster_bootstrap"] = file_cluster_out

    # ---- Confounder Control 4: Within-Repo Longitudinal Natural Experiment (Paired Wilcoxon) ----
    md.append("\n### Confounder Control 4 — Within-Repo Longitudinal Paired Comparison (Same Repository: Explicit AI Agent vs Pre-LLM Human)")
    paired_rows = []
    for rn, g in ufp30.groupby("repo_name"):
        g_ag = g[g["actor_group_strict"] == "explicit_ai_agent"]
        g_pre = g[g["actor_group_strict"] == "pre_llm_human"]
        if len(g_ag) > 0 and len(g_pre) > 0:
            paired_rows.append({
                "repo_name": rn,
                "clean_cohort": ep_cohort_map.get(rn, ""),
                "n_ag_files": int(len(g_ag)),
                "n_pre_files": int(len(g_pre)),
                "ag_touched_30d_pct": 100.0 * float(g_ag["touched_30d"].mean()),
                "pre_touched_30d_pct": 100.0 * float(g_pre["touched_30d"].mean()),
                "ag_bugfix_30d_pct": 100.0 * float(g_ag["bugfix_30d"].mean()),
                "pre_bugfix_30d_pct": 100.0 * float(g_pre["bugfix_30d"].mean()),
                "ag_mean_cmts": float(g_ag["file_stab_30d_commits"].mean()),
                "pre_mean_cmts": float(g_pre["file_stab_30d_commits"].mean()),
            })
    pdf = pd.DataFrame(paired_rows)
    wilcox_out: Dict[str, Any] = {"n_paired_repos": int(len(pdf))}
    if len(pdf) > 0:
        for m, c_ag, c_pre in [
            ("30d_touched_pct", "ag_touched_30d_pct", "pre_touched_30d_pct"),
            ("30d_bugfix_pct", "ag_bugfix_30d_pct", "pre_bugfix_30d_pct"),
            ("mean_30d_touches", "ag_mean_cmts", "pre_mean_cmts"),
        ]:
            diff = (pdf[c_ag] - pdf[c_pre]).to_numpy()
            nz = diff[diff != 0]
            if len(nz) > 0:
                w_res = stats.wilcoxon(pdf[c_ag], pdf[c_pre], zero_method="wilcox")
                wp = float(w_res.pvalue)
                wstat = float(w_res.statistic)
            else:
                wp, wstat = 1.0, 0.0
            wilcox_out[m] = {
                "ag_med": round(float(pdf[c_ag].median()), 2),
                "pre_med": round(float(pdf[c_pre].median()), 2),
                "ag_mean": round(float(pdf[c_ag].mean()), 2),
                "pre_mean": round(float(pdf[c_pre].mean()), 2),
                "med_diff": round(float(np.median(diff)), 2),
                "wilcoxon_W": round(wstat, 2),
                "p": wp,
                "sig": sig_stars(wp),
            }
            md.append(
                f"- **{m}** ($n = {len(pdf)}$ paired repos): AI Agent med `{pdf[c_ag].median():.1f}` (mean `{pdf[c_ag].mean():.1f}`) "
                f"vs Pre-LLM Human med `{pdf[c_pre].median():.1f}` (mean `{pdf[c_pre].mean():.1f}`) | "
                f"median paired diff = `{np.median(diff):+.2f}` | Wilcoxon $W = {wstat:.1f}$, $p = {wp:.3g}$ ({sig_stars(wp)})"
            )
        pdf.to_csv(OUT_DIR / "within_repo_longitudinal_pairs.csv", index=False)
    out_json["rq3_confounder4_within_repo_wilcoxon"] = wilcox_out

    report_path = OUT_DIR / "rq1_rq3_report.md"
    json_path = OUT_DIR / "rq1_rq3_stats.json"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    print("\n".join(md))
    print(f"\n[OK] Saved report to {report_path} and JSON to {json_path}")


if __name__ == "__main__":
    main()
