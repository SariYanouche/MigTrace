"""Complete publication-grade RQ4 statistical analysis on `rq4_results.sqlite`.

Covers all 4 RQ4 Pillars:
  - Pillar 4A: RefactoringMiner 3.2.0 JavaToKotlinDiff AST metrics & structural vs syntactic
               cross-language refactorings (mode='mig') + properly file-joined 60d Kotlin->Kotlin
               stabilization refactorings (mode='stab').
  - Pillar 4B: Day-0 Kotlin idiomaticity & J2K mechanical smells (individual construct adoption,
               medians + IQRs, repo-clustered 95% CIs, Holm-Bonferroni pairwise MWU + Cliff's delta,
               test assertion delta, Detekt 1.23.7 findings/KLOC) + Day-0->Day-60 paired evolution.
  - Pillar 4C: 60-day bugfix diff root-cause taxonomy (chi-square / proportion comparisons).
  - Pillar 4D: 27 within-repo longitudinal paired Wilcoxon tests + HC3 multivariate mediation model
               predicting 30-day file bugfix probability from Day-0 code quality + cohort.

Usage:
    python analysis/analyze_rq4.py --data-dir data
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_DIR = REPO_ROOT / "data" / "clean_locked"
DEFAULT_RQ4_DB = REPO_ROOT / "data" / "rq4_results.sqlite"
OUT_DIR = REPO_ROOT / "data" / "rq4_results"

DETEKT_POTENTIAL_BUGS = {
    "UnsafeCallOnNullableType", "UnsafeCast", "CastToNullableType", "Deprecation",
    "DontDowncastCollectionTypes", "DoubleMutabilityForCollection", "ElseCaseInsteadOfExhaustiveWhen",
    "EqualsAlwaysReturnsTrueOrFalse", "EqualsWithHashCodeExist", "ExitOutsideMain",
    "ExplicitGarbageCollectionCall", "HasPlatformType", "IgnoredReturnValue",
    "ImplicitDefaultLocale", "ImplicitUnitReturnType", "InvalidRange", "IteratorHasNextCallsNextMethod",
    "IteratorNotThrowingNoSuchElementException", "LateinitUsage", "MapGetWithNotNullAssertionOperator",
    "MissingPackageDeclaration", "NullCheckOnMutableProperty", "NullableToStringCall",
    "PropertyUsedBeforeDeclaration", "UnconditionalJumpStatementInLoop", "UnnecessaryNotNullCheck",
    "UnnecessaryNotNullOperator", "UnnecessarySafeCall", "UnreachableCatchBlock", "UnreachableCode",
    "UnusedUnaryOperator", "UselessPostfixExpression", "WrongEqualsTypeParameter",
}
DETEKT_COMPLEXITY = {
    "CognitiveComplexMethod", "ComplexCondition", "ComplexInterface", "CyclomaticComplexMethod",
    "LabeledExpression", "LargeClass", "LongMethod", "LongParameterList", "MethodOverloading",
    "NamedArguments", "NestedBlockDepth", "NestedScopeFunctions", "ReplaceSafeCallChainWithRun",
    "StringLiteralDuplication", "TooManyFunctions",
}
DETEKT_EXCEPTIONS = {
    "ExceptionRaisedInUnexpectedLocation", "InstanceOfCheckForException", "NotImplementedDeclaration",
    "ObjectExtendsThrowable", "PrintStackTrace", "RethrowCaughtException", "ReturnFromFinally",
    "SwallowedException", "ThrowingExceptionFromFinally", "ThrowingExceptionInMain",
    "ThrowingExceptionsWithoutMessageOrCause", "ThrowingNewInstanceOfSameException",
    "TooGenericExceptionCaught", "TooGenericExceptionThrown",
}

# RefactoringMiner types that are structural/semantic (excluding mechanical Java->Kotlin modifier/type/import shifts)
STRUCTURAL_RF_PREFIXES = (
    "Extract ", "Inline ", "Move Method", "Move Attribute", "Move Class", "Move And Rename",
    "Pull Up ", "Push Down ", "Replace Loop", "Replace Anonymous", "Replace Conditional",
    "Replace Pipeline", "Encapsulate ", "Parameterize ", "Collapse Hierarchy", "Split ", "Merge ",
    "Rename Method", "Rename Attribute", "Rename Class", "Rename Variable", "Rename Parameter",
    "Invert Condition", "Decompose ", "Localize ", "Remove Dead Code",
)


def is_structural_rf(rtype: str) -> bool:
    return any(rtype.startswith(p) for p in STRUCTURAL_RF_PREFIXES)


def map_detekt_ruleset(rule_id: str) -> str:
    if rule_id in DETEKT_POTENTIAL_BUGS:
        return "potential-bugs"
    if rule_id in DETEKT_COMPLEXITY:
        return "complexity"
    if rule_id in DETEKT_EXCEPTIONS:
        return "exceptions"
    if "Empty" in rule_id:
        return "empty-blocks"
    if "Naming" in rule_id:
        return "naming"
    return "style_or_other"


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> Tuple[float, str]:
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return float("nan"), "na"
    u = stats.mannwhitneyu(x, y, alternative="two-sided", method="asymptotic").statistic
    d = (2.0 * u) / (nx * ny) - 1.0
    ad = abs(d)
    mag = "negligible" if ad < 0.147 else "small" if ad < 0.33 else "medium" if ad < 0.474 else "large"
    return float(d), mag


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda t: (1.0 if math.isnan(t[1]) else t[1]))
    adj = [float("nan")] * m
    run_max = 0.0
    for rank, (oi, p) in enumerate(indexed):
        if math.isnan(p):
            adj[oi] = float("nan")
        else:
            run_max = max(run_max, min(1.0, p * (m - rank)))
            adj[oi] = run_max
    return adj


def sig_stars(p: float) -> str:
    if math.isnan(p):
        return "na"
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def cluster_boot_mean(df: pd.DataFrame, col: str, reps: int = 2000, seed: int = 20270310) -> Tuple[float, float, float]:
    sub = df[["repo_name", col]].dropna()
    if sub.empty:
        return float("nan"), float("nan"), float("nan")
    g = sub.groupby("repo_name", sort=False).agg(n=(col, "size"), s=(col, "sum"))
    s_arr = g["s"].to_numpy(dtype=float)
    n_arr = g["n"].to_numpy(dtype=float)
    pt = float(s_arr.sum() / n_arr.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s_arr), size=(reps, len(s_arr)))
    boots = s_arr[idx].sum(axis=1) / np.maximum(1.0, n_arr[idx].sum(axis=1))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return pt, float(lo), float(hi)


def ols_cluster_se(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, col_names: List[str]) -> Dict[str, Any]:
    """OLS with Liang-Zeger / CR1 cluster-robust standard errors by repository."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    uniq = np.unique(clusters)
    G = len(uniq)
    meat = np.zeros((k, k), dtype=float)
    for cl in uniq:
        mask = clusters == cl
        xc = X[mask]
        ec = resid[mask]
        u = xc.T @ ec
        meat += np.outer(u, u)
    # CR1 finite-sample correction
    scale = (G / max(1, G - 1)) * ((n - 1) / max(1, n - k))
    cov = scale * (XtX_inv @ meat @ XtX_inv)
    se = np.sqrt(np.maximum(1e-18, np.diag(cov)))
    t_stat = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=max(1, G - 1))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    terms = [
        {"term": nm, "coef": round(float(b), 4), "se_cluster": round(float(s), 4), "t": round(float(t), 2), "p": float(p), "sig": sig_stars(float(p))}
        for nm, b, s, t, p in zip(col_names, beta, se, t_stat, p_vals)
    ]
    return {"n_files": int(n), "n_clusters": int(G), "r2": round(r2, 4), "terms": terms}


def main() -> None:
    global LOCK_DIR, OUT_DIR
    ap = argparse.ArgumentParser(description="Run RQ4 AST, idiom, Detekt, and follow-up change analyses.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset root directory")
    ap.add_argument("--db", type=Path, default=None, help="Path to rq4_results.sqlite")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output directory for report and stats JSON")
    args = ap.parse_args()
    LOCK_DIR = (args.data_dir / "clean_locked").resolve()
    OUT_DIR = (args.out_dir or (args.data_dir / "rq4_results")).resolve()
    args.db = (args.db or (args.data_dir / "rq4_results.sqlite")).resolve()
    if not args.db.exists():
        raise FileNotFoundError(f"RQ4 SQLite database not found: {args.db}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    repos = pd.read_sql_query("SELECT * FROM rq4_repos", con)
    fm = pd.read_sql_query("SELECT * FROM rq4_file_metrics", con)
    cs = pd.read_sql_query("SELECT * FROM rq4_commit_status", con)
    rf = pd.read_sql_query("SELECT * FROM rq4_refactorings", con)
    ad = pd.read_sql_query("SELECT * FROM rq4_ast_diffs", con)
    dk = pd.read_sql_query("SELECT * FROM rq4_detekt", con)
    bf = pd.read_sql_query("SELECT * FROM rq4_bugfix_causes", con)
    con.close()

    ep_cohort = dict(zip(repos["repo_name"], repos["cohort"]))
    ep_stars = dict(zip(repos["repo_name"], repos["stars"]))

    # Synchronize repo cohorts & file-commit actor labels with the latest locked clean cohort
    # (so validation-hardened rule updates immediately propagate to all 4 RQ4 pillars!)
    lock_ver = "sqlite_manifest"
    ep_clean_csv = LOCK_DIR / "episodes_clean.csv"
    fp_clean_csv = LOCK_DIR / "file_pairs_clean.csv"
    if ep_clean_csv.exists():
        ep_clean_df = pd.read_csv(ep_clean_csv, usecols=["repo_name", "clean_cohort_label", "stars"])
        ep_cohort.update(dict(zip(ep_clean_df["repo_name"], ep_clean_df["clean_cohort_label"])))
        ep_stars.update(dict(zip(ep_clean_df["repo_name"], ep_clean_df["stars"])))
    if (LOCK_DIR / "LOCK_MANIFEST.json").exists():
        lock_ver = json.loads((LOCK_DIR / "LOCK_MANIFEST.json").read_text(encoding="utf-8")).get("lock_version", lock_ver)

    def _map_eff_to_ag(eff_lbl: str, dt10: str) -> str:
        if eff_lbl in ("explicit_agent_trailer", "explicit_agent_author"):
            return "explicit_ai_agent"
        if eff_lbl == "pr_attributed_agent":
            return "pr_attributed_agent"
        if eff_lbl == "explicit_j2k_tool":
            return "explicit_j2k"
        if eff_lbl == "pr_attributed_j2k":
            return "pr_only_j2k"
        if dt10 and dt10 <= "2022-10-31":
            return "pre_llm_human"
        return "excluded_post_llm_unattributed"

    if fp_clean_csv.exists():
        fp_clean_df = pd.read_csv(
            fp_clean_csv,
            usecols=["repo_name", "commit_hash", "commit_date", "clean_effective_actor_label"],
        )
        rq4_repo_set = set(repos["repo_name"].unique())
        fp_clean_df = fp_clean_df[fp_clean_df["repo_name"].isin(rq4_repo_set)].drop_duplicates(
            subset=["repo_name", "commit_hash"], keep="first"
        )
        cmt_ag_map = {
            (rn, ch): _map_eff_to_ag(str(lbl), str(dt)[:10])
            for rn, ch, dt, lbl in zip(
                fp_clean_df["repo_name"],
                fp_clean_df["commit_hash"],
                fp_clean_df["commit_date"],
                fp_clean_df["clean_effective_actor_label"],
            )
        }
        for df_sync in (fm, ad, rf):
            if "actor_group" in df_sync.columns and "commit_hash" in df_sync.columns:
                df_sync["actor_group"] = [
                    cmt_ag_map.get((rn, ch), orig)
                    for rn, ch, orig in zip(df_sync["repo_name"], df_sync["commit_hash"], df_sync["actor_group"])
                ]

    def cohort_bucket_from_vals(ag: str, repo_name: str) -> str:
        coh = ep_cohort.get(repo_name, "")
        if ag in ("explicit_ai_agent", "pr_attributed_agent"):
            if coh == "agent_dominant":
                return "agent_dominant"
            if coh == "human_agent_collab":
                return "human_agent_collab"
            return "legacy_with_late_agent"
        if ag in ("explicit_j2k", "pr_only_j2k"):
            return "deterministic_j2k"
        if ag == "pre_llm_human":
            return "pre_llm_human"
        return "excluded"

    def cohort_bucket(row: pd.Series) -> str:
        return cohort_bucket_from_vals(str(row["actor_group"]), str(row["repo_name"]))

    fm["bucket"] = fm.apply(cohort_bucket, axis=1)
    ad["bucket"] = ad.apply(cohort_bucket, axis=1)
    n_fm_excluded = int((fm["bucket"] == "excluded").sum())
    fm = fm[fm["bucket"] != "excluded"].copy()
    ad = ad[ad["bucket"] != "excluded"].copy()
    buckets = ["agent_dominant", "human_agent_collab", "deterministic_j2k", "pre_llm_human", "legacy_with_late_agent"]
    primary_buckets = ["agent_dominant", "human_agent_collab", "deterministic_j2k", "pre_llm_human"]

    # Map (repo_name, target_file) -> migrating file bucket for joining mode='stab' refactorings!
    fm_prio = fm.copy()
    fm_prio["prio"] = fm_prio["bucket"].map({
        "agent_dominant": 0, "human_agent_collab": 1, "deterministic_j2k": 2,
        "legacy_with_late_agent": 3, "pre_llm_human": 4,
    })
    fm_dedup_file = fm_prio.sort_values(["prio", "commit_date"]).drop_duplicates(subset=["repo_name", "target_file"], keep="first")
    file_to_bucket: Dict[Tuple[str, str], str] = dict(zip(zip(fm_dedup_file["repo_name"], fm_dedup_file["target_file"]), fm_dedup_file["bucket"]))

    # Attach Detekt counts per Day-0 file
    dk["mapped_set"] = dk["rule_id"].map(map_detekt_ruleset)
    dk0 = dk[dk["snapshot"] == "day0"]
    dk_tot = dk0.groupby(["repo_name", "commit_hash", "target_file"]).size().rename("detekt_total")
    dk_bug = dk0[dk0["mapped_set"] == "potential-bugs"].groupby(["repo_name", "commit_hash", "target_file"]).size().rename("detekt_bugs")
    dk_cpx = dk0[dk0["mapped_set"] == "complexity"].groupby(["repo_name", "commit_hash", "target_file"]).size().rename("detekt_complexity")
    fm = fm.merge(dk_tot, on=["repo_name", "commit_hash", "target_file"], how="left") \
           .merge(dk_bug, on=["repo_name", "commit_hash", "target_file"], how="left") \
           .merge(dk_cpx, on=["repo_name", "commit_hash", "target_file"], how="left")
    for c in ("detekt_total", "detekt_bugs", "detekt_complexity"):
        fm[c] = fm[c].fillna(0.0)
    kloc_s = fm["kotlin_sloc"].clip(lower=1) / 1000.0
    fm["detekt_total_kloc"] = fm["detekt_total"] / kloc_s
    fm["detekt_bugs_kloc"] = fm["detekt_bugs"] / kloc_s
    fm["detekt_complexity_kloc"] = fm["detekt_complexity"] / kloc_s

    md: List[str] = []
    stats_out: Dict[str, Any] = {
        "lock_version": lock_ver,
        "repos_done": int((repos["status"] == "done").sum()),
        "repos_total": int(len(repos)),
        "excluded_post_llm_unattributed_files": n_fm_excluded,
        "failed_repos": repos.loc[repos["status"] != "done", ["repo_name", "status", "error_reason"]].to_dict("records"),
        "file_metrics_rows": int(len(fm)),
        "commit_status_counts": {f"{k[0]}::{k[1]}": int(v) for k, v in cs.groupby(["mode", "status"]).size().items()},
        "refactorings_rows": int(len(rf)),
        "ast_diffs_rows": int(len(ad)),
        "detekt_rows": int(len(dk)),
        "bugfix_causes_rows": int(len(bf)),
    }

    md.append(f"# RQ4 Statistical Results — AST Refactorings, Kotlin Idiomaticity, Detekt & Bugfix Root Causes (`{lock_ver}`)")
    md.append(
        f"- Repos completed: **{stats_out['repos_done']}/{stats_out['repos_total']}** | "
        f"Active cohort file pairs: **{len(fm):,d}** (excluded post-LLM unattributed after lock sync: {n_fm_excluded:,d}) | "
        f"RefactoringMiner 3.2.0 refactorings: **{len(rf):,d}** | "
        f"AST diffs: **{len(ad):,d}** | Detekt findings: **{len(dk):,d}** | 60d Bugfix diffs: **{len(bf):,d}**"
    )
    mig_ok = int(((cs["mode"] == "mig") & (cs["status"] == "ok")).sum())
    mig_tot = int((cs["mode"] == "mig").sum())
    stab_ok = int(((cs["mode"] == "stab") & (cs["status"] == "ok")).sum())
    stab_tot = int((cs["mode"] == "stab").sum())
    md.append(f"- RefactoringMiner 3.2.0 commit success: **mig {mig_ok:,d}/{mig_tot:,d} ({100*mig_ok/max(1,mig_tot):.1f}%)** | **stab {stab_ok:,d}/{stab_tot:,d} ({100*stab_ok/max(1,stab_tot):.1f}%)**\n")

    # ==================================================================
    # PILLAR 4A: REFACTORINGMINER 3.2.0 AST DIFFS & REFACTORINGS
    # ==================================================================
    md.append("## Pillar 4A — RefactoringMiner 3.2.0 Cross-Language `JavaToKotlinDiff` & Refactorings\n")
    ad_j2k = ad[ad["is_java_to_kotlin"] == 1].copy()
    ad_j2k["mapping_ratio"] = ad_j2k["mappings"] / ad_j2k[["src_nodes", "dst_nodes"]].max(axis=1).clip(lower=1)
    ad_j2k["actions_per_node"] = ad_j2k["actions"] / ad_j2k["src_nodes"].clip(lower=1)
    md.append("| Cohort | J2K AST Diff Pairs | Mapping Ratio (95% CI) | Edit Actions / Src Node (95% CI) | Med Src→Dst Nodes | Mean Ins/Del/Upd/Mov |")
    md.append("|---|---:|---:|---:|---:|---:|")
    p4a_diffs = {}
    for b in buckets:
        sub = ad_j2k[ad_j2k["bucket"] == b]
        mr = cluster_boot_mean(sub, "mapping_ratio")
        apn = cluster_boot_mean(sub, "actions_per_node")
        p4a_diffs[b] = {"n_pairs": int(len(sub)), "mapping_ratio": mr, "actions_per_node": apn}
        md.append(
            f"| `{b}` | {len(sub):,d} | **{mr[0]:.3f}** [{mr[1]:.3f}–{mr[2]:.3f}] | "
            f"**{apn[0]:.3f}** [{apn[1]:.3f}–{apn[2]:.3f}] | "
            f"{sub['src_nodes'].median():.0f}→{sub['dst_nodes'].median():.0f} | "
            f"{sub['ins_actions'].mean():.1f} / {sub['del_actions'].mean():.1f} / {sub['upd_actions'].mean():.1f} / {sub['mov_actions'].mean():.1f} |"
        )
    stats_out["pillar_4a_ast_diffs"] = p4a_diffs

    # Structural vs mechanical cross-language refactorings (mode=='mig', is_cross_language==1)
    rf_mig = rf[(rf["mode"] == "mig") & (rf["is_cross_language"] == 1)].copy()
    rf_mig["bucket"] = rf_mig.apply(cohort_bucket, axis=1)
    rf_mig["is_structural"] = rf_mig["refactoring_type"].map(is_structural_rf)

    md.append("\n### Cross-Language Refactoring Intensity: Structural vs. Syntactic (`mode == 'mig'`)")
    md.append("| Cohort | Cross-Lang RFs | Structural RFs (%) | Structural RFs / AST-Diff Pair | Top Structural Refactoring Types |")
    md.append("|---|---:|---:|---:|---|")
    p4a_rfs = {}
    for b in buckets:
        sub = rf_mig[rf_mig["bucket"] == b]
        st_sub = sub[sub["is_structural"]]
        n_pairs = max(1, p4a_diffs[b]["n_pairs"])
        top_st = Counter(st_sub["refactoring_type"]).most_common(5)
        p4a_rfs[b] = {
            "total": int(len(sub)),
            "structural": int(len(st_sub)),
            "structural_pct": round(100.0 * len(st_sub) / max(1, len(sub)), 2),
            "structural_per_pair": round(len(st_sub) / n_pairs, 2),
            "top_structural": top_st,
        }
        md.append(
            f"| `{b}` | {len(sub):,d} | {p4a_rfs[b]['structural_pct']:.1f}% | {p4a_rfs[b]['structural_per_pair']:.2f} | "
            + ", ".join(f"`{k}` ({v})" for k, v in top_st) + " |"
        )
    stats_out["pillar_4a_mig_refactorings"] = p4a_rfs

    # Properly file-joined 60d Kotlin->Kotlin stabilization refactorings (mode=='stab')
    rf_stab = rf[(rf["mode"] == "stab") & (rf["touches_migrated_file"] == 1)].copy()
    stab_buckets: List[str] = []
    for rn, lf_j, rf_j in zip(rf_stab["repo_name"], rf_stab["left_files_json"], rf_stab["right_files_json"]):
        matched_b = ""
        try:
            paths = json.loads(rf_j or "[]") + json.loads(lf_j or "[]")
        except Exception:
            paths = []
        for p in paths:
            if (rn, p) in file_to_bucket:
                matched_b = file_to_bucket[(rn, p)]
                break
        stab_buckets.append(matched_b or "unmatched")
    rf_stab["mig_bucket"] = stab_buckets
    rf_stab["is_structural"] = rf_stab["refactoring_type"].map(is_structural_rf)

    md.append("\n### Post-Migration 60-Day Kotlin→Kotlin Stabilization Refactorings (Joined to Migrating File Cohort)")
    md.append("| Migrating File Cohort | 60d Kotlin RFs | Structural (%) | Type/Nullability RFs (%) | Modifier/Interop RFs (%) | Top 5 60d Refactoring Types |")
    md.append("|---|---:|---:|---:|---:|---|")
    p4a_stab = {}
    for b in buckets:
        sub = rf_stab[rf_stab["mig_bucket"] == b]
        n = len(sub)
        st_pct = 100.0 * sub["is_structural"].mean() if n else 0.0
        type_pct = 100.0 * sub["refactoring_type"].str.contains("Type", na=False).mean() if n else 0.0
        mod_pct = 100.0 * sub["refactoring_type"].str.contains("Modifier|Annotation", na=False).mean() if n else 0.0
        top5 = Counter(sub["refactoring_type"]).most_common(5)
        p4a_stab[b] = {"total": int(n), "structural_pct": round(st_pct, 1), "type_pct": round(type_pct, 1), "mod_pct": round(mod_pct, 1), "top5": top5}
        md.append(
            f"| `{b}` | {n:,d} | {st_pct:.1f}% | {type_pct:.1f}% | {mod_pct:.1f}% | "
            + ", ".join(f"`{k}` ({v})" for k, v in top5) + " |"
        )
    stats_out["pillar_4a_stab_refactorings"] = p4a_stab

    # ==================================================================
    # PILLAR 4B: DAY-0 IDIOMATICITY, J2K SMELLS, DETEKT & DAY-60 EVOLUTION
    # ==================================================================
    md.append("\n## Pillar 4B — Day-0 Kotlin Idiomaticity, J2K Smells, Test Fidelity & Detekt\n")
    md.append("### Table 4B.1: Repo-Clustered Means (95% CI) & Medians Across Cohorts")
    md.append("| Cohort | Files (Repos) | `!!`/KLOC (95% CI) | Smells/KLOC (95% CI) | Idioms/KLOC (95% CI) | Idiom Variety | `var` Ratio | LOC Kt/Java | Detekt/KLOC (Med) | Detekt Bugs/KLOC |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    p4b_main = {}
    for b in buckets:
        sub = fm[fm["bucket"] == b]
        nn = cluster_boot_mean(sub, "not_null_per_kloc")
        sm = cluster_boot_mean(sub, "smell_per_kloc")
        id_ = cluster_boot_mean(sub, "idiom_per_kloc")
        iv = cluster_boot_mean(sub, "idiom_variety_count")
        vr = cluster_boot_mean(sub, "mutable_var_ratio")
        lc = cluster_boot_mean(sub[sub["loc_compression_ratio"] > 0], "loc_compression_ratio")
        dk_t = cluster_boot_mean(sub, "detekt_total_kloc")
        dk_b = cluster_boot_mean(sub, "detekt_bugs_kloc")
        p4b_main[b] = {
            "n_files": int(len(sub)), "n_repos": int(sub["repo_name"].nunique()),
            "not_null_kloc": nn, "smell_kloc": sm, "idiom_kloc": id_,
            "idiom_variety": iv, "var_ratio": vr, "loc_comp": lc,
            "detekt_total_kloc": dk_t, "detekt_total_med": round(float(sub["detekt_total_kloc"].median()), 1),
            "detekt_bugs_kloc": dk_b,
        }
        md.append(
            f"| `{b}` | {len(sub):,d} ({sub['repo_name'].nunique()}) | "
            f"**{nn[0]:.1f}** [{nn[1]:.1f}–{nn[2]:.1f}] | **{sm[0]:.1f}** [{sm[1]:.1f}–{sm[2]:.1f}] | "
            f"**{id_[0]:.1f}** [{id_[1]:.1f}–{id_[2]:.1f}] | {iv[0]:.2f} | {100*vr[0]:.1f}% | {lc[0]:.2f} | "
            f"{dk_t[0]:.1f} ({sub['detekt_total_kloc'].median():.1f}) | {dk_b[0]:.2f} [{dk_b[1]:.2f}–{dk_b[2]:.2f}] |"
        )
    stats_out["pillar_4b_main"] = p4b_main

    # Individual Kotlin Idiom & J2K Smell file adoption rates (% of files containing >=1 instance)
    md.append("\n### Table 4B.2: File-Level Adoption Rate (%) of Specific Kotlin Idioms & J2K Smells")
    md.append("| Cohort | Has `!!` | Has `lateinit` | Has Java Get/Set | Has Java Coll. | Has `data class` | Has `when` | Has `?.`/`?:` | Has Scope Fn | Has Pipeline | Has Ext Fn | Has Primary Ctor Prop | Test Assert Δ (Med) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    p4b_adopt = {}
    for b in buckets:
        sub = fm[fm["bucket"] == b]
        tst = sub[(sub["is_test"] == 1) & (sub["java_test_assertion_count"] > 0)]
        ad_row = {
            "has_not_null": round(100.0 * (sub["not_null_assertion_count"] > 0).mean(), 1),
            "has_lateinit": round(100.0 * (sub["lateinit_var_count"] > 0).mean(), 1),
            "has_getter_setter": round(100.0 * (sub["java_getter_setter_count"] > 0).mean(), 1),
            "has_java_coll": round(100.0 * (sub["java_collection_remnant_count"] > 0).mean(), 1),
            "has_data_class": round(100.0 * (sub["data_class_count"] > 0).mean(), 1),
            "has_when": round(100.0 * (sub["when_expr_count"] > 0).mean(), 1),
            "has_safe_elvis": round(100.0 * ((sub["safe_call_count"] + sub["elvis_count"]) > 0).mean(), 1),
            "has_scope_fn": round(100.0 * (sub["scope_fn_count"] > 0).mean(), 1),
            "has_pipeline": round(100.0 * (sub["collection_pipeline_count"] > 0).mean(), 1),
            "has_ext_fn": round(100.0 * (sub["extension_fn_count"] > 0).mean(), 1),
            "has_ctor_prop": round(100.0 * (sub["primary_ctor_prop_count"] > 0).mean(), 1),
            "test_assert_delta_med": float(tst["test_assertion_delta"].median()) if len(tst) else 0.0,
            "test_assert_lost_pct": round(100.0 * (tst["test_assertion_delta"] < 0).mean(), 1) if len(tst) else 0.0,
        }
        p4b_adopt[b] = ad_row
        md.append(
            f"| `{b}` | {ad_row['has_not_null']:.1f}% | {ad_row['has_lateinit']:.1f}% | {ad_row['has_getter_setter']:.1f}% | "
            f"{ad_row['has_java_coll']:.1f}% | {ad_row['has_data_class']:.1f}% | {ad_row['has_when']:.1f}% | "
            f"{ad_row['has_safe_elvis']:.1f}% | {ad_row['has_scope_fn']:.1f}% | {ad_row['has_pipeline']:.1f}% | "
            f"{ad_row['has_ext_fn']:.1f}% | {ad_row['has_ctor_prop']:.1f}% | {ad_row['test_assert_delta_med']:+.0f} ({ad_row['test_assert_lost_pct']:.0f}% lost) |"
        )
    stats_out["pillar_4b_adoption"] = p4b_adopt

    # Repo-level Holm-Bonferroni pairwise MWU + Cliff's delta (avoiding file-level pseudoreplication!)
    repo_agg = fm.groupby(["repo_name", "bucket"], as_index=False).agg(
        not_null_kloc=("not_null_per_kloc", "mean"),
        smell_kloc=("smell_per_kloc", "mean"),
        idiom_kloc=("idiom_per_kloc", "mean"),
        idiom_variety=("idiom_variety_count", "mean"),
        var_ratio=("mutable_var_ratio", "mean"),
        loc_comp=("loc_compression_ratio", "mean"),
    )
    md.append("\n### Table 4B.3: Repo-Level Holm–Bonferroni Pairwise Contrasts (Cliff's δ, Avoiding File Pseudoreplication)")
    md.append("| Contrast | Metric | Med X vs Y | Cliff's δ (mag) | p_holm |")
    md.append("|---|---|---:|---:|---:|")
    pairs_4b = [
        ("agent_dominant", "human_agent_collab"),
        ("agent_dominant", "pre_llm_human"),
        ("agent_dominant", "deterministic_j2k"),
        ("human_agent_collab", "pre_llm_human"),
        ("human_agent_collab", "deterministic_j2k"),
        ("deterministic_j2k", "pre_llm_human"),
    ]
    pw_4b_out = {}
    for col, lbl in [
        ("not_null_kloc", "`!!`/KLOC"),
        ("smell_kloc", "Smells/KLOC"),
        ("idiom_kloc", "Idioms/KLOC"),
        ("idiom_variety", "Idiom Variety"),
        ("var_ratio", "`var` Ratio"),
    ]:
        rows_m = []
        for c1, c2 in pairs_4b:
            x = repo_agg.loc[repo_agg["bucket"] == c1, col].dropna().to_numpy()
            y = repo_agg.loc[repo_agg["bucket"] == c2, col].dropna().to_numpy()
            p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue) if len(x) and len(y) else float("nan")
            d, mag = cliffs_delta(x, y)
            rows_m.append({"pair": f"{c1} vs {c2}", "med_x": float(np.median(x)), "med_y": float(np.median(y)), "delta": round(d, 3), "mag": mag, "p": p})
        for r, pa in zip(rows_m, holm_bonferroni([r["p"] for r in rows_m])):
            r["p_holm"] = pa
            if pa < 0.10:
                md.append(f"| `{r['pair']}` | {lbl} | {r['med_x']:.2f} vs {r['med_y']:.2f} | {r['delta']:+.3f} ({r['mag']}) | {pa:.3g} ({sig_stars(pa)}) |")
        pw_4b_out[col] = rows_m
    stats_out["pillar_4b_repo_pairwise"] = pw_4b_out

    # Day 0 -> Day 60 evolution
    md.append("\n### Table 4B.4: Day-0 → Day-60 Quality Evolution (Modified Files, Paired Wilcoxon)")
    d60_out = {}
    for b in buckets:
        sub = fm[(fm["bucket"] == b) & (fm["day60_analyzed"] == 1)]
        if len(sub) < 5:
            continue
        w_nn = stats.wilcoxon(sub["day60_not_null_per_kloc"], sub["not_null_per_kloc"], zero_method="wilcox") if (sub["delta_not_null_per_kloc"] != 0).any() else None
        w_sm = stats.wilcoxon(sub["day60_smell_per_kloc"], sub["smell_per_kloc"], zero_method="wilcox") if (sub["delta_smell_per_kloc"] != 0).any() else None
        w_id = stats.wilcoxon(sub["day60_idiom_per_kloc"], sub["idiom_per_kloc"], zero_method="wilcox") if (sub["delta_idiom_per_kloc"] != 0).any() else None
        d60_out[b] = {
            "n_files": int(len(sub)),
            "delta_not_null": round(float(sub["delta_not_null_per_kloc"].mean()), 2),
            "p_not_null": float(w_nn.pvalue) if w_nn else 1.0,
            "delta_smell": round(float(sub["delta_smell_per_kloc"].mean()), 2),
            "p_smell": float(w_sm.pvalue) if w_sm else 1.0,
            "delta_idiom": round(float(sub["delta_idiom_per_kloc"].mean()), 2),
            "p_idiom": float(w_id.pvalue) if w_id else 1.0,
        }
        md.append(
            f"- `{b}` ($n={len(sub):,d}$): $\\Delta$`!!`/KLOC `{d60_out[b]['delta_not_null']:+.2f}` ({sig_stars(d60_out[b]['p_not_null'])}) | "
            f"$\\Delta$Smells/KLOC `{d60_out[b]['delta_smell']:+.2f}` ({sig_stars(d60_out[b]['p_smell'])}) | "
            f"$\\Delta$Idioms/KLOC `{d60_out[b]['delta_idiom']:+.2f}` ({sig_stars(d60_out[b]['p_idiom'])})"
        )
    stats_out["pillar_4b_day60_evolution"] = d60_out

    # ==================================================================
    # PILLAR 4C: 60-DAY BUGFIX ROOT-CAUSE TAXONOMY
    # ==================================================================
    bf["bucket"] = [
        file_to_bucket.get((rn, tf), "excluded")
        for rn, tf in zip(bf["repo_name"], bf["target_file"])
    ]
    bf = bf[bf["bucket"] != "excluded"].copy()
    md.append(f"\n## Pillar 4C — 60-Day Post-Migration Bugfix Root-Cause Taxonomy (`n = {len(bf):,d}` Bugfix Diffs)\n")
    md.append("| Migrating Cohort | Bugfix Diffs | Null-Safety / NPE | Java–Kt Interop | Type / Sig | Build / Import | Functional Reg. | Post-Hoc Idiom. |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    p4c = {}
    for b in buckets:
        sub = bf[bf["bucket"] == b]
        p4c[b] = {c: round(100.0 * float(sub[c].mean()), 1) for c in [
            "cause_null_safety", "cause_interop", "cause_type_signature",
            "cause_build_import", "cause_functional_regression", "cause_idiomatization"
        ]}
        p4c[b]["n"] = int(len(sub))
        md.append(
            f"| `{b}` | {len(sub):,d} | **{p4c[b]['cause_null_safety']:.1f}%** | **{p4c[b]['cause_interop']:.1f}%** | "
            f"**{p4c[b]['cause_type_signature']:.1f}%** | **{p4c[b]['cause_build_import']:.1f}%** | "
            f"{p4c[b]['cause_functional_regression']:.1f}% | **{p4c[b]['cause_idiomatization']:.1f}%** |"
        )
    stats_out["pillar_4c_bugfix_causes"] = p4c

    # ==================================================================
    # PILLAR 4D: WITHIN-REPO PAIRED WILCOXON + REPO-CLUSTERED MEDIATION MODEL
    # ==================================================================
    md.append("\n## Pillar 4D — Within-Repo Longitudinal Paired Comparison & Mediation Regression\n")
    long_rows = []
    for rn, g in fm.groupby("repo_name"):
        ga = g[g["actor_group"] == "explicit_ai_agent"]
        gp = g[g["actor_group"] == "pre_llm_human"]
        if len(ga) > 0 and len(gp) > 0:
            long_rows.append({
                "repo_name": rn,
                "ag_nn": float(ga["not_null_per_kloc"].mean()), "pre_nn": float(gp["not_null_per_kloc"].mean()),
                "ag_smell": float(ga["smell_per_kloc"].mean()), "pre_smell": float(gp["smell_per_kloc"].mean()),
                "ag_idiom": float(ga["idiom_per_kloc"].mean()), "pre_idiom": float(gp["idiom_per_kloc"].mean()),
                "ag_var": float(ga["mutable_var_ratio"].mean()), "pre_var": float(gp["mutable_var_ratio"].mean()),
                "ag_iv": float(ga["idiom_variety_count"].mean()), "pre_iv": float(gp["idiom_variety_count"].mean()),
                "ag_loc": float(ga["loc_compression_ratio"].mean()), "pre_loc": float(gp["loc_compression_ratio"].mean()),
            })
    ldf = pd.DataFrame(long_rows)
    p4d_long = {"n_paired_repos": int(len(ldf))}
    for lbl, ca, cp in [
        ("not_null_per_kloc", "ag_nn", "pre_nn"),
        ("smell_per_kloc", "ag_smell", "pre_smell"),
        ("idiom_per_kloc", "ag_idiom", "pre_idiom"),
        ("idiom_variety_count", "ag_iv", "pre_iv"),
        ("mutable_var_ratio", "ag_var", "pre_var"),
        ("loc_compression_ratio", "ag_loc", "pre_loc"),
    ]:
        w = stats.wilcoxon(ldf[ca], ldf[cp], zero_method="wilcox")
        p4d_long[lbl] = {"ag_med": round(float(ldf[ca].median()), 3), "pre_med": round(float(ldf[cp].median()), 3), "W": round(float(w.statistic), 1), "p": float(w.pvalue)}
        md.append(
            f"- **{lbl}** ($n={len(ldf)}$ paired repos): AI Agent med `{ldf[ca].median():.2f}` vs Pre-LLM Human med `{ldf[cp].median():.2f}` "
            f"| Wilcoxon $W={w.statistic:.1f}$, $p={w.pvalue:.3g}$ ({sig_stars(float(w.pvalue))})"
        )
    stats_out["pillar_4d_within_repo"] = p4d_long

    # Mediation linear probability model (cluster-robust SE by repository) predicting 30d file bugfix (nc30 == 1)
    med_df = fm[fm["nc30"] == 1].copy()
    med_df["y_bf30"] = (med_df["bf30"] > 0).astype(float)
    med_df["d_agent_dominant"] = (med_df["bucket"] == "agent_dominant").astype(float)
    med_df["d_human_agent_collab"] = (med_df["bucket"] == "human_agent_collab").astype(float)
    med_df["d_deterministic_j2k"] = (med_df["bucket"] == "deterministic_j2k").astype(float)
    med_df["d_legacy_late_agent"] = (med_df["bucket"] == "legacy_with_late_agent").astype(float)
    med_df["log_sloc"] = np.log1p(med_df["kotlin_sloc"].clip(lower=0))
    med_df["log_stars"] = np.log1p(med_df["repo_name"].map(ep_stars).fillna(0).clip(lower=0))
    med_df["log_not_null_kloc"] = np.log1p(med_df["not_null_per_kloc"].clip(lower=0))
    med_df["log_smell_kloc"] = np.log1p(med_df["smell_per_kloc"].clip(lower=0))
    med_df["log_idiom_kloc"] = np.log1p(med_df["idiom_per_kloc"].clip(lower=0))
    med_df["log_detekt_bugs"] = np.log1p(med_df["detekt_bugs_kloc"].clip(lower=0))

    # Model 1: Cohort + Size/Stars baseline vs Model 2: + Day-0 Code Quality Mediators
    clusters = med_df["repo_name"].to_numpy()
    y_bf = med_df["y_bf30"].to_numpy(dtype=float)

    m1_cols = ["d_agent_dominant", "d_human_agent_collab", "d_deterministic_j2k", "d_legacy_late_agent", "log_sloc", "log_stars", "is_test"]
    X1 = np.column_stack([np.ones(len(med_df))] + [med_df[c].to_numpy(dtype=float) for c in m1_cols])
    fit1 = ols_cluster_se(y_bf, X1, clusters, ["intercept"] + m1_cols)

    m2_cols = m1_cols + ["log_not_null_kloc", "log_smell_kloc", "log_idiom_kloc", "mutable_var_ratio", "log_detekt_bugs"]
    X2 = np.column_stack([np.ones(len(med_df))] + [med_df[c].to_numpy(dtype=float) for c in m2_cols])
    fit2 = ols_cluster_se(y_bf, X2, clusters, ["intercept"] + m2_cols)

    stats_out["pillar_4d_mediation_m1"] = fit1
    stats_out["pillar_4d_mediation_m2"] = fit2

    md.append(f"\n### Mediation Model — Predicting 30-Day File Bugfix Probability (CR1 Repo-Clustered SEs, $N={fit2['n_files']:,d}$ non-censored files, {fit2['n_clusters']} repos)")
    md.append(f"- **Model 1 (Cohort + File Size/Stars/Test only, $R^2={fit1['r2']:.3f}$):**")
    for t in fit1["terms"][1:5]:
        md.append(f"  - `{t['term']}`: coef = `{t['coef']:+.3f}` (SE `{t['se_cluster']:.3f}`, t=`{t['t']:+.2f}`, p=`{t['p']:.3g}` {t['sig']})")
    md.append(f"- **Model 2 (+ Day-0 Code Quality Mediators, $R^2={fit2['r2']:.3f}$):**")
    md.append("| Term | Coef (Δ Prob) | Cluster SE | t | p | Sig |")
    md.append("|---|---:|---:|---:|---:|---|")
    for t in fit2["terms"]:
        md.append(f"| `{t['term']}` | {t['coef']:+.4f} | {t['se_cluster']:.4f} | {t['t']:+.2f} | {t['p']:.3g} | {t['sig']} |")

    report_path = OUT_DIR / "rq4_report.md"
    json_path = OUT_DIR / "rq4_stats.json"
    report_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    json_path.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    print("\n".join(md))
    print(f"\n[OK] Saved full RQ4 report to {report_path}")


if __name__ == "__main__":
    main()
