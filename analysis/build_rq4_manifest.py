"""Build the compact, deterministic v2 RQ4 target manifest (`rq4_manifest_v2.json.gz`).

Selects canonical repositories from `data/clean_locked/` for deep AST analysis:
  1. 100% of ALL 68 Tier-1 AI-agent repos (50 agent_dominant + 18 human_agent_collab,
     both commit_explicit and pr_only) + all commit-explicit agent commits in legacy_with_late_agent
  2. 100% of ALL 29 effective JetBrains J2K repos (10 deterministic_j2k + 14 legacy_with_partial_j2k
     + hybrid repos with explicit/PR J2K commits -> ~590 J2K .java -> .kt file pairs!)
  3. 100% of ALL 26 strict within-repo longitudinal repos (including their pre-Nov-2022 human commits,
     up to 40 commits/repo)
  4. 68 propensity-matched cross-repo pre_llm_human control repos (1:1 nearest-neighbor on
     standardized [log1p(stars), log1p(total_pairs_count)] to all 50 agent_dominant + 18 human_agent_collab)

Writes:
  - manifests/rq4_manifest.json.gz
  - data/rq4_manifest_summary.json

Usage:
    python analysis/build_rq4_manifest.py --data-dir data
"""
from __future__ import annotations

from collections import Counter, defaultdict
import argparse
from datetime import datetime, timezone
import gzip
import json
import math
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCK_DIR = REPO_ROOT / "data" / "clean_locked"
SOURCE_DB = REPO_ROOT / "data" / "migtrace_screened.db"

OUT_MANIFEST = REPO_ROOT / "manifests" / "rq4_manifest.json.gz"
OUT_SUMMARY = REPO_ROOT / "data" / "rq4_manifest_summary.json"

SEED = 20270310
BUGFIX_RE = re.compile(
    r"\b(fix(es|ed|ing)?|bug(fix)?|crash|npe|nullpointer|null\s*safety|revert(ed|ing)?|error|broken|hotfix|patch|regression)\b",
    re.IGNORECASE,
)


def actor_group_from_effective(eff_lbl: str, dt: str) -> str:
    dt10 = str(dt)[:10]
    if eff_lbl in ("explicit_agent_trailer", "explicit_agent_author"):
        return "explicit_ai_agent"
    if eff_lbl == "pr_attributed_agent":
        return "pr_attributed_agent"
    if eff_lbl == "explicit_j2k_tool":
        return "explicit_j2k"
    if eff_lbl == "pr_attributed_j2k":
        return "pr_only_j2k"
    if dt10 <= "2022-10-31":
        return "pre_llm_human"
    if dt10 >= "2025-01-01":
        return "recent_2025_unattributed"
    return "transition_2022_2024"


def propensity_match_pre_llm(
    ep: pd.DataFrame,
    treated: pd.DataFrame,
    exclude_repos: Set[str],
) -> List[Tuple[str, str]]:
    """1:1 nearest-neighbor matching without replacement on standardized [log1p(stars), log1p(total_pairs_count)]."""
    pool = ep[(ep["clean_cohort_label"] == "pre_llm_human") & (~ep["repo_name"].isin(exclude_repos))].copy()
    pool = pool.sort_values("repo_name").reset_index(drop=True)

    comb = pd.concat([treated[["stars", "total_pairs_count"]], pool[["stars", "total_pairs_count"]]], ignore_index=True)
    x1_all = np.log1p(comb["stars"].clip(lower=0).to_numpy(dtype=float))
    x2_all = np.log1p(comb["total_pairs_count"].clip(lower=0).to_numpy(dtype=float))
    m1, s1 = float(x1_all.mean()), float(max(1e-6, x1_all.std()))
    m2, s2 = float(x2_all.mean()), float(max(1e-6, x2_all.std()))

    pool_v1 = (np.log1p(pool["stars"].clip(lower=0).to_numpy(dtype=float)) - m1) / s1
    pool_v2 = (np.log1p(pool["total_pairs_count"].clip(lower=0).to_numpy(dtype=float)) - m2) / s2
    pool_names = pool["repo_name"].tolist()

    used: Set[int] = set()
    matched: List[Tuple[str, str]] = []
    for _, row in treated.sort_values(["clean_cohort_label", "repo_name"]).iterrows():
        t1 = (math.log1p(max(0.0, float(row["stars"]))) - m1) / s1
        t2 = (math.log1p(max(0.0, float(row["total_pairs_count"]))) - m2) / s2
        dists = (pool_v1 - t1) ** 2 + (pool_v2 - t2) ** 2
        best_i = -1
        best_d = float("inf")
        for i in range(len(pool_names)):
            if i in used:
                continue
            if dists[i] < best_d:
                best_d = float(dists[i])
                best_i = i
        if best_i >= 0:
            used.add(best_i)
            matched.append((pool_names[best_i], str(row["repo_name"])))
    return matched


def main() -> None:
    global LOCK_DIR, SOURCE_DB, OUT_MANIFEST, OUT_SUMMARY
    ap = argparse.ArgumentParser(description="Build stratified 180-repo RQ4 target manifest.")
    ap.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data", help="Dataset root directory")
    ap.add_argument("--db", type=Path, default=None, help="Optional override path to screened SQLite DB")
    ap.add_argument("--out-manifest", type=Path, default=OUT_MANIFEST)
    args = ap.parse_args()
    LOCK_DIR = (args.data_dir / "clean_locked").resolve()
    SOURCE_DB = (args.db or (args.data_dir / "migtrace_screened.db")).resolve()
    OUT_MANIFEST = args.out_manifest.resolve()
    OUT_SUMMARY = (args.data_dir / "rq4_manifest_summary.json").resolve()
    ep = pd.read_csv(LOCK_DIR / "episodes_clean.csv")
    fp = pd.read_csv(LOCK_DIR / "file_pairs_clean.csv", low_memory=False)

    fp["actor_group"] = [
        actor_group_from_effective(l, d)
        for l, d in zip(fp["clean_effective_actor_label"], fp["commit_date"])
    ]
    ep_map = {r["repo_name"]: dict(r) for _, r in ep.iterrows()}

    # 1. Identify exact v2 RQ4 repository slices
    ag_tier1_repos = set(ep.loc[ep["clean_cohort_label"].isin(["agent_dominant", "human_agent_collab"]), "repo_name"])
    ag_explicit_repos = set(fp.loc[fp["actor_group"] == "explicit_ai_agent", "repo_name"])
    ag_pr_repos = set(fp.loc[fp["actor_group"] == "pr_attributed_agent", "repo_name"]) & ag_tier1_repos
    j2k_explicit_repos = set(fp.loc[fp["actor_group"] == "explicit_j2k", "repo_name"])
    j2k_pr_repos = set(fp.loc[fp["actor_group"] == "pr_only_j2k", "repo_name"])
    long_repos = set(ep.loc[ep["is_longitudinal_strict"] == 1, "repo_name"])

    # Propensity-matched cross-repo pre_llm_human controls (1:1 to all 68 Tier-1 AI-agent repos!)
    treated_for_match = ep[ep["clean_cohort_label"].isin(["agent_dominant", "human_agent_collab"])].copy()
    core_repos = ag_tier1_repos | ag_explicit_repos | j2k_explicit_repos | j2k_pr_repos | long_repos
    matched_pairs = propensity_match_pre_llm(ep, treated_for_match, exclude_repos=core_repos)
    matched_ctrl_map = {ctrl: trt for ctrl, trt in matched_pairs}
    matched_ctrl_repos = set(matched_ctrl_map.keys())

    all_target_repos = sorted(core_repos | matched_ctrl_repos)

    # 2. Index file pairs by repo -> commit_hash
    fp_target = fp[fp["repo_name"].isin(all_target_repos)].copy()
    repo_cmt_pairs: Dict[str, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for _, r in fp_target.iterrows():
        rn = r["repo_name"]
        ch = r["commit_hash"]
        parent = str(r["parent_hash"]) if pd.notna(r["parent_hash"]) else ""
        if not parent:
            continue
        repo_cmt_pairs[rn][ch].append({
            "p": parent,
            "dt": str(r["commit_date"])[:19],
            "ag": r["actor_group"],
            "sf": r["source_file"],
            "tf": r["target_file"],
            "mt": r["match_type"],
            "tst": int(r["is_test"]),
            "nc30": 1 - int(r["file_right_censored_30d"]),
            "nc60": 1 - int(r["file_right_censored_60d"]),
            "bf30": int(r["file_bugfix_30d_commits"]),
        })

    # 3. Load <=60d stabilization commits for all target repos from merged v2 DB
    stab_by_repo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    con = sqlite3.connect(f"file:{SOURCE_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    ph = ",".join("?" for _ in all_target_repos)
    sql = (
        f"SELECT repo_name, target_file, commit_hash, commit_date, days_after_migration, "
        f"subject, is_revert, reintroduces_source_lang, actor_label "
        f"FROM stabilization_commits WHERE days_after_migration <= 60 AND repo_name IN ({ph})"
    )
    for r in con.execute(sql, all_target_repos):
        stab_by_repo[r["repo_name"]].append(dict(r))
    con.close()

    # 4. Assemble compact manifest per repo
    manifest_repos: List[Dict[str, Any]] = []
    totals = Counter()

    for rn in all_target_repos:
        e = ep_map[rn]
        slices: List[str] = []
        if rn in ag_explicit_repos:
            slices.append("explicit_ai_agent")
        if rn in ag_pr_repos and rn not in ag_explicit_repos:
            slices.append("pr_attributed_agent")
        if rn in j2k_explicit_repos:
            slices.append("explicit_j2k")
        if rn in j2k_pr_repos:
            slices.append("pr_only_j2k")
        if rn in long_repos:
            slices.append("longitudinal_paired")
        if rn in matched_ctrl_repos:
            slices.append("matched_pre_llm_control")

        cmt_dict = repo_cmt_pairs.get(rn, {})
        selected_commits: List[Dict[str, Any]] = []
        selected_shas: Set[str] = set()

        def add_commits_for_group(groups: Set[str], cap: int | None = None) -> None:
            cands = []
            for ch, plist in cmt_dict.items():
                if ch in selected_shas:
                    continue
                if any(x["ag"] in groups for x in plist):
                    cands.append((len(plist), plist[0]["dt"], ch, plist))
            cands.sort(key=lambda t: (-t[0], t[1], t[2]))
            if cap is not None:
                cands = cands[:cap]
            for _, dt, ch, plist in cands:
                selected_shas.add(ch)
                selected_commits.append({
                    "sha": ch,
                    "parent": plist[0]["p"],
                    "dt": dt,
                    "actor_group": plist[0]["ag"],
                    "pairs": [
                        {
                            "sf": x["sf"],
                            "tf": x["tf"],
                            "mt": x["mt"],
                            "tst": x["tst"],
                            "nc30": x["nc30"],
                            "nc60": x["nc60"],
                            "bf30": x["bf30"],
                        }
                        for x in plist
                    ],
                })

        # 100% of explicit agent, PR-attributed Tier-1 agent, and explicit/PR J2K commits
        if rn in ag_explicit_repos:
            add_commits_for_group({"explicit_ai_agent"}, cap=None)
        if rn in ag_tier1_repos:
            add_commits_for_group({"pr_attributed_agent"}, cap=None)
        if rn in j2k_explicit_repos:
            add_commits_for_group({"explicit_j2k"}, cap=None)
        if rn in j2k_pr_repos:
            add_commits_for_group({"pr_only_j2k"}, cap=None)
        # Longitudinal pre-LLM human commits (up to 40/repo)
        if rn in long_repos:
            add_commits_for_group({"pre_llm_human"}, cap=40)
        # Matched cross-repo control pre-LLM human commits (up to 20/repo)
        if rn in matched_ctrl_repos:
            add_commits_for_group({"pre_llm_human"}, cap=20)

        if not selected_commits:
            continue

        # Target files covered + latest <=60d commit SHA per target file (for Day-60 evolution!)
        target_files_set: Set[str] = set()
        file_actor_in_manifest: Dict[str, str] = {}
        treatment_groups = {"explicit_ai_agent", "pr_attributed_agent", "explicit_j2k", "pr_only_j2k"}
        for cm in selected_commits:
            for p in cm["pairs"]:
                target_files_set.add(p["tf"])
                if p["tf"] not in file_actor_in_manifest or cm["actor_group"] in treatment_groups:
                    file_actor_in_manifest[p["tf"]] = cm["actor_group"]

        file_latest_60d: Dict[str, Tuple[float, str]] = {}
        stab_commit_meta: Dict[str, Dict[str, Any]] = {}
        for s in stab_by_repo.get(rn, []):
            tf = s["target_file"]
            if tf not in target_files_set:
                continue
            d = float(s["days_after_migration"])
            ch = s["commit_hash"]
            if tf not in file_latest_60d or d > file_latest_60d[tf][0]:
                file_latest_60d[tf] = (d, ch)
            is_bf = bool(s["is_revert"]) or bool(s["reintroduces_source_lang"]) or bool(BUGFIX_RE.search(s["subject"] or ""))
            dt10 = (s["commit_date"] or "")[:10]
            al = s["actor_label"]
            if al in ("explicit_agent_trailer", "explicit_agent_author") and dt10 < "2023-01-01":
                al = "human_unattributed"
            if ch not in stab_commit_meta:
                stab_commit_meta[ch] = {
                    "sha": ch,
                    "dt": (s["commit_date"] or "")[:19],
                    "days": round(d, 2),
                    "actor": al,
                    "is_bf": int(is_bf),
                    "is_rev": int(bool(s["is_revert"])),
                    "reintro": int(bool(s["reintroduces_source_lang"])),
                    "subj": (s["subject"] or "")[:140],
                    "files": [],
                    "touches_treatment": 0,
                }
            if tf not in stab_commit_meta[ch]["files"]:
                stab_commit_meta[ch]["files"].append(tf)
            if is_bf:
                stab_commit_meta[ch]["is_bf"] = 1
            if file_actor_in_manifest.get(tf) in treatment_groups:
                stab_commit_meta[ch]["touches_treatment"] = 1

        stab_list = list(stab_commit_meta.values())
        stab_list.sort(key=lambda x: (-x["touches_treatment"], -x["is_bf"], x["days"], x["sha"]))
        is_treatment_repo = bool(rn in ag_tier1_repos or rn in ag_explicit_repos or rn in j2k_explicit_repos or rn in j2k_pr_repos)
        stab_cap = 80 if is_treatment_repo else 35
        stab_selected = stab_list[:stab_cap]

        for cm in selected_commits:
            for p in cm["pairs"]:
                p["d60"] = file_latest_60d[p["tf"]][1] if p["tf"] in file_latest_60d else ""

        totals["repos"] += 1
        totals["mig_commits"] += len(selected_commits)
        totals["file_pairs"] += sum(len(cm["pairs"]) for cm in selected_commits)
        totals["stab_commits"] += len(stab_selected)
        totals["stab_bugfix_commits"] += sum(x["is_bf"] for x in stab_selected)
        for cm in selected_commits:
            totals[f"mig_cmts__{cm['actor_group']}"] += 1
            totals[f"pairs__{cm['actor_group']}"] += len(cm["pairs"])

        manifest_repos.append({
            "repo_name": rn,
            "url": e["url"],
            "stars": int(e["stars"]),
            "cohort": e["clean_cohort_label"],
            "attribution_tier": e["attribution_tier"],
            "primary_agent": str(e["clean_primary_agent"] or "") if pd.notna(e["clean_primary_agent"]) else "",
            "primary_tool": str(e["clean_primary_tool"] or "") if pd.notna(e["clean_primary_tool"]) else "",
            "slices": slices,
            "matched_to": matched_ctrl_map.get(rn, ""),
            "mig_commits": selected_commits,
            "stab_commits": stab_selected,
        })

    payload = {
        "manifest_version": "rq4_v2_from_j2k_full_v2_clean_lock_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "summary": dict(totals),
        "repos": manifest_repos,
    }

    OUT_MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT_MANIFEST, "wt", encoding="utf-8", compresslevel=9) as gz:
        json.dump(payload, gz, separators=(",", ":"))

    summary_doc = {
        "manifest_version": payload["manifest_version"],
        "generated_at_utc": payload["generated_at_utc"],
        "manifest_path": str(OUT_MANIFEST),
        "manifest_bytes_gz": OUT_MANIFEST.stat().st_size,
        "summary": dict(totals),
        "slice_repo_counts": dict(Counter(s for r in manifest_repos for s in r["slices"])),
        "cohort_repo_counts": dict(Counter(r["cohort"] for r in manifest_repos)),
    }
    OUT_SUMMARY.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    print("=" * 84)
    print(f"RQ4 v2 MANIFEST BUILT: {OUT_MANIFEST} ({OUT_MANIFEST.stat().st_size / 1024:.1f} KB)")
    print("=" * 84)
    for k, v in sorted(totals.items()):
        print(f"  {k:<32s}: {v:>7,d}")
    print("\nSlice repo counts :", summary_doc["slice_repo_counts"])
    print("Cohort repo counts:", summary_doc["cohort_repo_counts"])


if __name__ == "__main__":
    main()
