"""Multi-worker RQ4 AST Refactoring, Kotlin Idiomaticity, Detekt, and Follow-Up Diff Runner.

Designed for multi-core CPU machines with local temporary storage and atomic checkpointing:
  - Coordinator-only SQLite writes on local disk (/tmp/rq4_results.sqlite) + optional atomic sync
  - Full resume support (skips repos already completed in rq4_repos)
  - Per-repo `git clone --no-checkout` (deleted immediately after processing to keep disk clean)
  - Long-lived JVM `RQ4RefactoringRunner` per repo (RefactoringMiner 3.2.0: JavaToKotlinDiff + Kt->Kt)
  - Batch `detekt-cli` XML static analysis on Day-0 and Day-60 migrated .kt files
  - `tree-sitter` Kotlin/Java AST idiom & J2K pattern extraction at Day-0 and Day-60
  - 60-day follow-up bugfix diff extraction + 6-category change classification

Usage:
    python -m migtrace.rq4_runner \\
        --manifest manifests/rq4_manifest.json.gz \\
        --out-db /tmp/rq4_results.sqlite \\
        --rm-cp "/tmp/rq4_classes:/tmp/rm320/RefactoringMiner-3.2.0/lib/*" \\
        --detekt-jar /tmp/detekt-cli-1.23.7-all.jar \\
        --workers 6
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gzip
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

from migtrace.db import backup_sqlite_atomic
from migtrace.rq4_idioms import analyze_file_pair, classify_bugfix_diff, has_tree_sitter
from migtrace.scanner import get_github_auth_token

RQ4_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rq4_repos (
    repo_name TEXT PRIMARY KEY,
    url TEXT,
    stars INTEGER,
    cohort TEXT,
    attribution_tier TEXT,
    primary_agent TEXT,
    primary_tool TEXT,
    slices_json TEXT,
    matched_to TEXT,
    status TEXT,
    error_reason TEXT,
    elapsed_sec REAL,
    mig_commits_done INTEGER DEFAULT 0,
    stab_commits_done INTEGER DEFAULT 0,
    file_pairs_done INTEGER DEFAULT 0,
    updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS rq4_file_metrics (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    parent_hash TEXT NOT NULL,
    commit_date TEXT,
    actor_group TEXT NOT NULL,
    source_file TEXT NOT NULL,
    target_file TEXT NOT NULL,
    match_type TEXT,
    is_test INTEGER DEFAULT 0,
    nc30 INTEGER DEFAULT 0,
    nc60 INTEGER DEFAULT 0,
    bf30 INTEGER DEFAULT 0,
    day60_sha TEXT DEFAULT '',
    java_sloc INTEGER, java_class_count INTEGER, java_method_count INTEGER,
    java_test_assertion_count INTEGER, java_parse_errors INTEGER,
    kotlin_sloc INTEGER, kotlin_class_count INTEGER, kotlin_fn_count INTEGER,
    kotlin_test_assertion_count INTEGER, kotlin_parse_errors INTEGER,
    not_null_assertion_count INTEGER, lateinit_var_count INTEGER,
    val_count INTEGER, var_count INTEGER, mutable_var_ratio REAL,
    java_getter_setter_count INTEGER, java_collection_remnant_count INTEGER,
    explicit_null_check_count INTEGER, jvm_interop_annotation_count INTEGER,
    redundant_semicolon_count INTEGER, unsafe_cast_count INTEGER,
    data_class_count INTEGER, sealed_type_count INTEGER, object_decl_count INTEGER,
    companion_object_count INTEGER, when_expr_count INTEGER, safe_call_count INTEGER,
    elvis_count INTEGER, safe_cast_count INTEGER, scope_fn_count INTEGER,
    collection_pipeline_count INTEGER, extension_fn_count INTEGER, default_param_count INTEGER,
    string_template_count INTEGER, primary_ctor_prop_count INTEGER, suspend_fn_count INTEGER,
    expression_body_fn_count INTEGER, nullable_type_count INTEGER,
    smell_total INTEGER, smell_per_kloc REAL, not_null_per_kloc REAL,
    idiom_total INTEGER, idiom_per_kloc REAL, idiom_variety_count INTEGER,
    loc_compression_ratio REAL, method_preservation_ratio REAL, test_assertion_delta INTEGER,
    day60_analyzed INTEGER, day60_kotlin_sloc INTEGER,
    day60_not_null_assertion_count INTEGER, day60_not_null_per_kloc REAL,
    day60_smell_per_kloc REAL, day60_idiom_per_kloc REAL,
    day60_idiom_variety_count INTEGER, day60_mutable_var_ratio REAL,
    delta_not_null_per_kloc REAL, delta_smell_per_kloc REAL, delta_idiom_per_kloc REAL
);

CREATE TABLE IF NOT EXISTS rq4_commit_status (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    mode TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    actor_group TEXT,
    status TEXT,
    elapsed_ms INTEGER,
    refactorings_count INTEGER DEFAULT 0,
    diffs_count INTEGER DEFAULT 0,
    error_msg TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS rq4_refactorings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name TEXT NOT NULL,
    mode TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    actor_group TEXT,
    refactoring_type TEXT NOT NULL,
    description TEXT,
    left_files_json TEXT,
    right_files_json TEXT,
    is_cross_language INTEGER DEFAULT 0,
    touches_migrated_file INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS rq4_ast_diffs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    actor_group TEXT,
    src_path TEXT,
    dst_path TEXT,
    src_nodes INTEGER,
    dst_nodes INTEGER,
    mappings INTEGER,
    actions INTEGER,
    ins_actions INTEGER,
    del_actions INTEGER,
    upd_actions INTEGER,
    mov_actions INTEGER,
    is_java_to_kotlin INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS rq4_detekt (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_name TEXT NOT NULL,
    snapshot TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    target_file TEXT NOT NULL,
    actor_group TEXT,
    rule_set TEXT,
    rule_id TEXT,
    severity TEXT,
    line_num INTEGER,
    message TEXT
);

CREATE TABLE IF NOT EXISTS rq4_bugfix_causes (
    id TEXT PRIMARY KEY,
    repo_name TEXT NOT NULL,
    commit_hash TEXT NOT NULL,
    commit_date TEXT,
    days_after_migration REAL,
    stab_actor TEXT,
    target_file TEXT NOT NULL,
    migrating_actor_group TEXT,
    is_revert INTEGER DEFAULT 0,
    reintroduces_java INTEGER DEFAULT 0,
    subject TEXT,
    lines_added INTEGER,
    lines_removed INTEGER,
    cause_null_safety INTEGER,
    cause_interop INTEGER,
    cause_type_signature INTEGER,
    cause_build_import INTEGER,
    cause_functional_regression INTEGER,
    cause_idiomatization INTEGER,
    rf_types_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_rq4_fm_repo ON rq4_file_metrics(repo_name);
CREATE INDEX IF NOT EXISTS idx_rq4_fm_actor ON rq4_file_metrics(actor_group);
CREATE INDEX IF NOT EXISTS idx_rq4_rf_repo ON rq4_refactorings(repo_name, mode);
CREATE INDEX IF NOT EXISTS idx_rq4_ad_repo ON rq4_ast_diffs(repo_name);
CREATE INDEX IF NOT EXISTS idx_rq4_dk_repo ON rq4_detekt(repo_name, snapshot);
CREATE INDEX IF NOT EXISTS idx_rq4_bf_repo ON rq4_bugfix_causes(repo_name);
"""


def init_rq4_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA synchronous = NORMAL;")
        con.executescript(RQ4_SCHEMA_SQL)
        con.commit()
    finally:
        con.close()


def _git_env() -> Dict[str, str]:
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git_show_blob(repo_dir: Path, sha: str, rel_path: str) -> Optional[str]:
    if not sha or not rel_path:
        return None
    try:
        res = subprocess.run(
            ["git", "--no-pager", "-C", str(repo_dir), "show", f"{sha}:{rel_path}"],
            capture_output=True,
            timeout=15,
            env=_git_env(),
        )
        if res.returncode != 0:
            return None
        return res.stdout.decode("utf-8", errors="replace")
    except Exception:
        return None


def _git_diff_file(repo_dir: Path, sha: str, rel_path: str) -> str:
    try:
        res = subprocess.run(
            ["git", "--no-pager", "-C", str(repo_dir), "diff", "-U0", f"{sha}~1", sha, "--", rel_path],
            capture_output=True,
            timeout=15,
            env=_git_env(),
        )
        if res.returncode != 0:
            return ""
        return res.stdout.decode("utf-8", errors="replace")[:50000]
    except Exception:
        return ""


def _run_detekt_batch(
    detekt_jar: Optional[str],
    export_dir: Path,
    file_meta_map: Dict[str, Tuple[str, str, str, str]],  # rel_export_path -> (snapshot, commit_hash, target_file, actor_group)
    repo_name: str,
    timeout_sec: int = 120,
) -> List[Dict[str, Any]]:
    """Run detekt-cli once on exported .kt files and parse Checkstyle XML findings."""
    if not detekt_jar or not Path(detekt_jar).exists() or not file_meta_map:
        return []
    xml_out = export_dir.parent / "detekt_report.xml"
    try:
        cmd = [
            "java", "-Xmx1536m", "-jar", str(detekt_jar),
            "--input", str(export_dir),
            "--report", f"xml:{xml_out}",
            "--parallel",
        ]
        subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec)
        if not xml_out.exists():
            return []
        tree = ET.parse(xml_out)
        root = tree.getroot()
        findings: List[Dict[str, Any]] = []
        exp_prefix = str(export_dir.resolve()).replace("\\", "/").rstrip("/") + "/"
        for fnode in root.findall("file"):
            fname = (fnode.attrib.get("name") or "").replace("\\", "/")
            rel = fname[len(exp_prefix):] if fname.startswith(exp_prefix) else Path(fname).name
            meta = file_meta_map.get(rel)
            if not meta:
                # Fallback match by basename suffix
                for k, v in file_meta_map.items():
                    if fname.endswith("/" + k) or fname.endswith(k):
                        meta = v
                        break
            if not meta:
                continue
            snap, chash, target_file, ag = meta
            for err in fnode.findall("error"):
                source = err.attrib.get("source", "")
                # detekt source format: "detekt.<ruleId>" or "detekt.<ruleSet>.<ruleId>"
                parts = source.split(".")
                rule_id = parts[-1] if parts else source
                rule_set = parts[1] if len(parts) >= 3 else "detekt"
                findings.append({
                    "repo_name": repo_name,
                    "snapshot": snap,
                    "commit_hash": chash,
                    "target_file": target_file,
                    "actor_group": ag,
                    "rule_set": rule_set,
                    "rule_id": rule_id,
                    "severity": err.attrib.get("severity", "warning"),
                    "line_num": int(err.attrib.get("line", "0") or 0),
                    "message": (err.attrib.get("message") or "")[:300],
                })
        return findings
    except Exception:
        return []


def _process_single_repo(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker entrypoint: clones one repo, runs Idioms + Detekt + RefactoringMiner + Bugfix Diffs."""
    t0 = time.time()
    rec = task["repo"]
    rn = rec["repo_name"]
    url = rec["url"]
    rm_cp = task["rm_cp"]
    detekt_jar = task["detekt_jar"]
    rm_timeout = int(task["rm_timeout"])
    repo_timeout = int(task["repo_timeout"])
    run_rm = bool(task["run_rm"])
    run_detekt = bool(task["run_detekt"])

    result: Dict[str, Any] = {
        "repo": rec,
        "status": "done",
        "error_reason": "",
        "elapsed_sec": 0.0,
        "file_metrics": [],
        "commit_status": [],
        "refactorings": [],
        "ast_diffs": [],
        "detekt": [],
        "bugfix_causes": [],
    }

    work_dir = Path(tempfile.mkdtemp(prefix="rq4_repo_"))
    repo_dir = work_dir / "repo.git"
    try:
        # 1. Clone full commit/blob history with --no-checkout (fast & compact; JGit opens bare/no-checkout cleanly)
        token = get_github_auth_token()
        clone_cmd = ["git"]
        if token and url.startswith("https://github.com/"):
            import base64
            b64 = base64.b64encode(f"x-access-token:{token}".encode()).decode()
            clone_cmd += ["-c", f"http.https://github.com/.extraHeader=Authorization: Basic {b64}"]
        clone_cmd += ["clone", "--no-checkout", "--quiet", url, str(repo_dir)]
        c_res = subprocess.run(clone_cmd, capture_output=True, text=True, timeout=240, env=_git_env())
        if c_res.returncode != 0:
            result["status"] = "clone_failed"
            result["error_reason"] = (c_res.stderr or "git clone failed")[:300]
            result["elapsed_sec"] = round(time.time() - t0, 2)
            return result

        # 2. Extract Day-0 & Day-60 blobs -> Idioms/Smells + Stage for Detekt batch
        detekt_dir = work_dir / "detekt_kt"
        detekt_dir.mkdir(parents=True, exist_ok=True)
        detekt_map: Dict[str, Tuple[str, str, str, str]] = {}
        file_actor_lookup: Dict[str, str] = {}
        migrated_target_files: Set[str] = set()
        seen_file_metric_ids: Set[str] = set()

        detekt_idx = 0
        for cm in rec.get("mig_commits", []):
            ch = cm["sha"]
            par = cm["parent"]
            dt = cm["dt"]
            ag = cm["actor_group"]
            for p in cm.get("pairs", []):
                sf = p["sf"]
                tf = p["tf"]
                d60 = p.get("d60") or ""
                migrated_target_files.add(tf)
                if tf not in file_actor_lookup or ag in ("explicit_ai_agent", "explicit_j2k"):
                    file_actor_lookup[tf] = ag

                fm_id = f"{rn}::{ch}::{tf}"
                if fm_id in seen_file_metric_ids:
                    continue
                seen_file_metric_ids.add(fm_id)

                java_src = _git_show_blob(repo_dir, par, sf)
                kt0_src = _git_show_blob(repo_dir, ch, tf)
                kt60_src = _git_show_blob(repo_dir, d60, tf) if d60 else None

                if kt0_src is None:
                    continue
                metrics = analyze_file_pair(java_src, kt0_src, kt60_src)
                metrics.update({
                    "id": fm_id,
                    "repo_name": rn,
                    "commit_hash": ch,
                    "parent_hash": par,
                    "commit_date": dt,
                    "actor_group": ag,
                    "source_file": sf,
                    "target_file": tf,
                    "match_type": p.get("mt", ""),
                    "is_test": int(p.get("tst", 0)),
                    "nc30": int(p.get("nc30", 0)),
                    "nc60": int(p.get("nc60", 0)),
                    "bf30": int(p.get("bf30", 0)),
                    "day60_sha": d60,
                })
                result["file_metrics"].append(metrics)

                if run_detekt and kt0_src:
                    # Preserve original relative package directory & filename so Detekt does not
                    # false-fire MatchingDeclarationName or InvalidPackageDeclaration.
                    clean_tf = tf.lstrip("/").replace("\\", "/")
                    rel0 = f"day0/{ch[:8]}/{clean_tf}"
                    p0 = detekt_dir / rel0
                    p0.parent.mkdir(parents=True, exist_ok=True)
                    p0.write_text(kt0_src, encoding="utf-8", errors="replace")
                    detekt_map[rel0] = ("day0", ch, tf, ag)
                    if kt60_src:
                        rel60 = f"day60/{d60[:8]}/{clean_tf}"
                        p60 = detekt_dir / rel60
                        p60.parent.mkdir(parents=True, exist_ok=True)
                        p60.write_text(kt60_src, encoding="utf-8", errors="replace")
                        detekt_map[rel60] = ("day60", d60, tf, ag)

        # 3. Run Detekt CLI batch once per repo
        if run_detekt and detekt_map:
            result["detekt"] = _run_detekt_batch(detekt_jar, detekt_dir, detekt_map, rn, timeout_sec=120)

        # 4. Run RefactoringMiner 3.2.0 long-lived JVM once per repo (mig + stab commits)
        stab_rf_types_by_sha: Dict[str, List[str]] = defaultdict(list)
        if run_rm and rm_cp:
            tsv_path = work_dir / "rm_commits.tsv"
            jsonl_path = work_dir / "rm_out.jsonl"
            commit_actor_map: Dict[Tuple[str, str], str] = {}
            lines: List[str] = []
            for cm in rec.get("mig_commits", []):
                lines.append(f"mig\t{cm['sha']}")
                commit_actor_map[("mig", cm["sha"])] = cm["actor_group"]
            for sc in rec.get("stab_commits", []):
                lines.append(f"stab\t{sc['sha']}")
                commit_actor_map[("stab", sc["sha"])] = sc["actor"]
            if lines:
                tsv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                try:
                    subprocess.run(
                        [
                            "java", "-Xmx4g", "-cp", str(rm_cp), "RQ4RefactoringRunner",
                            "--repo", str(repo_dir),
                            "--commits", str(tsv_path),
                            "--out", str(jsonl_path),
                            "--timeout", str(rm_timeout),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=repo_timeout,
                    )
                except subprocess.TimeoutExpired:
                    result["error_reason"] = f"rm_repo_timeout_{repo_timeout}s"

                if jsonl_path.exists():
                    for raw_ln in jsonl_path.read_text(encoding="utf-8", errors="replace").splitlines():
                        if not raw_ln.strip():
                            continue
                        try:
                            obj = json.loads(raw_ln)
                        except Exception:
                            continue
                        mode = obj.get("mode", "")
                        sha = obj.get("sha", "")
                        ag = commit_actor_map.get((mode, sha), "")
                        rfs = obj.get("refactorings") or []
                        diffs = obj.get("diffs") or []
                        result["commit_status"].append({
                            "id": f"{rn}::{mode}::{sha}",
                            "repo_name": rn,
                            "mode": mode,
                            "commit_hash": sha,
                            "actor_group": ag,
                            "status": obj.get("status", ""),
                            "elapsed_ms": int(obj.get("elapsed_ms", 0)),
                            "refactorings_count": len(rfs),
                            "diffs_count": len(diffs),
                            "error_msg": (obj.get("error") or "")[:300],
                        })
                        for r_item in rfs:
                            lfiles = r_item.get("left_files") or []
                            rfiles = r_item.get("right_files") or []
                            touches = int(any(f in migrated_target_files for f in rfiles) or any(f in migrated_target_files for f in lfiles))
                            rtype = r_item.get("type", "")
                            if mode == "stab" and touches:
                                stab_rf_types_by_sha[sha].append(rtype)
                            result["refactorings"].append({
                                "repo_name": rn,
                                "mode": mode,
                                "commit_hash": sha,
                                "actor_group": ag,
                                "refactoring_type": rtype,
                                "description": (r_item.get("desc") or "")[:500],
                                "left_files_json": json.dumps(lfiles),
                                "right_files_json": json.dumps(rfiles),
                                "is_cross_language": int(bool(r_item.get("cross_lang"))),
                                "touches_migrated_file": touches,
                            })
                        for d_item in diffs:
                            sp = d_item.get("src") or ""
                            dp = d_item.get("dst") or ""
                            is_j2k = int(sp.endswith(".java") and dp.endswith(".kt"))
                            result["ast_diffs"].append({
                                "repo_name": rn,
                                "commit_hash": sha,
                                "actor_group": ag,
                                "src_path": sp,
                                "dst_path": dp,
                                "src_nodes": int(d_item.get("src_nodes", 0)),
                                "dst_nodes": int(d_item.get("dst_nodes", 0)),
                                "mappings": int(d_item.get("mappings", 0)),
                                "actions": int(d_item.get("actions", 0)),
                                "ins_actions": int(d_item.get("ins", 0)),
                                "del_actions": int(d_item.get("del", 0)),
                                "upd_actions": int(d_item.get("upd", 0)),
                                "mov_actions": int(d_item.get("mov", 0)),
                                "is_java_to_kotlin": is_j2k,
                            })

        # 5. Extract & classify 60d bugfix diffs touching migrated target files
        for sc in rec.get("stab_commits", []):
            if not sc.get("is_bf"):
                continue
            sha = sc["sha"]
            rft = stab_rf_types_by_sha.get(sha, [])
            for tf in sc.get("files", []):
                diff_txt = _git_diff_file(repo_dir, sha, tf)
                cls = classify_bugfix_diff(
                    subject=sc.get("subj", ""),
                    diff_text=diff_txt,
                    rf_types=rft,
                    is_revert=bool(sc.get("is_rev")),
                    reintroduces_source_lang=bool(sc.get("reintro")),
                )
                result["bugfix_causes"].append({
                    "id": f"{rn}::{sha}::{tf}",
                    "repo_name": rn,
                    "commit_hash": sha,
                    "commit_date": sc.get("dt", ""),
                    "days_after_migration": float(sc.get("days", 0.0)),
                    "stab_actor": sc.get("actor", ""),
                    "target_file": tf,
                    "migrating_actor_group": file_actor_lookup.get(tf, ""),
                    "is_revert": int(sc.get("is_rev", 0)),
                    "reintroduces_java": int(sc.get("reintro", 0)),
                    "subject": sc.get("subj", ""),
                    **cls,
                    "rf_types_json": json.dumps(sorted(set(rft))),
                })

    except Exception as exc:
        result["status"] = "failed"
        result["error_reason"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        result["elapsed_sec"] = round(time.time() - t0, 2)
    return result


def _persist_repo_result(db_path: Path, res: Dict[str, Any]) -> None:
    rec = res["repo"]
    rn = rec["repo_name"]
    now = datetime.now(timezone.utc).isoformat()
    con = sqlite3.connect(str(db_path), timeout=60.0)
    try:
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA synchronous = NORMAL;")
        # Clear any partial prior rows for this repo before inserting
        for tbl in ("rq4_file_metrics", "rq4_commit_status", "rq4_refactorings", "rq4_ast_diffs", "rq4_detekt", "rq4_bugfix_causes"):
            con.execute(f"DELETE FROM {tbl} WHERE repo_name = ?", (rn,))

        fm_rows = res["file_metrics"]
        if fm_rows:
            cols = list(fm_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT OR REPLACE INTO rq4_file_metrics ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in fm_rows],
            )

        cs_rows = res["commit_status"]
        if cs_rows:
            cols = list(cs_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT OR REPLACE INTO rq4_commit_status ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in cs_rows],
            )

        rf_rows = res["refactorings"]
        if rf_rows:
            cols = list(rf_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT INTO rq4_refactorings ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in rf_rows],
            )

        ad_rows = res["ast_diffs"]
        if ad_rows:
            cols = list(ad_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT INTO rq4_ast_diffs ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in ad_rows],
            )

        dk_rows = res["detekt"]
        if dk_rows:
            cols = list(dk_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT INTO rq4_detekt ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in dk_rows],
            )

        bf_rows = res["bugfix_causes"]
        if bf_rows:
            cols = list(bf_rows[0].keys())
            ph = ",".join("?" for _ in cols)
            con.executemany(
                f"INSERT OR REPLACE INTO rq4_bugfix_causes ({','.join(cols)}) VALUES ({ph})",
                [[r[c] for c in cols] for r in bf_rows],
            )

        mig_done = sum(1 for c in cs_rows if c["mode"] == "mig" and c["status"] == "ok")
        stab_done = sum(1 for c in cs_rows if c["mode"] == "stab" and c["status"] == "ok")
        con.execute(
            """
            INSERT OR REPLACE INTO rq4_repos (
                repo_name, url, stars, cohort, attribution_tier, primary_agent, primary_tool,
                slices_json, matched_to, status, error_reason, elapsed_sec,
                mig_commits_done, stab_commits_done, file_pairs_done, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rn, rec["url"], rec["stars"], rec["cohort"], rec["attribution_tier"],
                rec["primary_agent"], rec["primary_tool"], json.dumps(rec["slices"]),
                rec["matched_to"], res["status"], res["error_reason"], res["elapsed_sec"],
                mig_done, stab_done, len(fm_rows), now,
            ),
        )
        con.commit()
    finally:
        con.close()


def run_rq4(
    manifest_path: Path,
    out_db: Path,
    rm_cp: Optional[str] = None,
    detekt_jar: Optional[str] = None,
    drive_sync: Optional[Path] = None,
    workers: int = 5,
    rm_timeout: int = 90,
    repo_timeout: int = 900,
    sync_every: int = 5,
    limit: Optional[int] = None,
    only_repos: Optional[List[str]] = None,
    shard_index: Optional[int] = None,
    shard_count: Optional[int] = None,
    skip_rm: bool = False,
    skip_detekt: bool = False,
) -> Dict[str, Any]:
    init_rq4_db(out_db)
    with gzip.open(manifest_path, "rt", encoding="utf-8") as gz:
        manifest = json.load(gz)

    repos = list(manifest["repos"])
    if only_repos:
        wanted = set(only_repos)
        repos = [r for r in repos if r["repo_name"] in wanted]

    # Sort deterministically by total commit workload descending BEFORE sharding so every shard gets
    # an equal ~50/50 mix of heavy & light repos AND identical membership across disconnects/resumes.
    repos.sort(key=lambda r: (-(len(r["mig_commits"]) + len(r["stab_commits"])), r["repo_name"]))
    shard_tag = ""
    if shard_count is not None and shard_count > 1:
        if shard_index is None or shard_index < 1 or shard_index > shard_count:
            raise ValueError(f"--shard-index must be in 1..{shard_count}, got {shard_index}")
        # Serpentine round-robin (0,1,1,0,0,1,...) balances total commit work even tighter than plain modulo
        sharded = []
        for idx, r in enumerate(repos):
            block = idx // shard_count
            pos = idx % shard_count
            assigned = pos if (block % 2 == 0) else (shard_count - 1 - pos)
            if assigned == (shard_index - 1):
                sharded.append(r)
        repos = sharded
        shard_tag = f" [shard {shard_index}/{shard_count}]"

    con = sqlite3.connect(str(out_db), timeout=60.0)
    done_repos = {r[0] for r in con.execute("SELECT repo_name FROM rq4_repos WHERE status = 'done'").fetchall()}
    con.close()

    pending = [r for r in repos if r["repo_name"] not in done_repos]
    if limit is not None and limit > 0:
        pending = pending[:limit]

    print(
        f"[RQ4{shard_tag}] Loaded manifest ({len(repos)} shard repos, {len(repos) - len(pending)} already done, {len(pending)} pending) | "
        f"workers={workers} | tree_sitter={has_tree_sitter()} | rm={bool(rm_cp and not skip_rm)} | detekt={bool(detekt_jar and not skip_detekt)}",
        flush=True,
    )
    if not pending:
        return {"pending": 0, "done": len(repos), "shard_index": shard_index, "shard_count": shard_count}

    tasks = [
        {
            "repo": r,
            "rm_cp": rm_cp,
            "detekt_jar": detekt_jar,
            "rm_timeout": rm_timeout,
            "repo_timeout": repo_timeout,
            "run_rm": not skip_rm,
            "run_detekt": not skip_detekt,
        }
        for r in pending
    ]

    t_start = time.time()
    last_sync = t_start
    completed = 0
    failed = 0
    tot_fm = 0
    tot_rf = 0
    tot_ad = 0
    tot_dk = 0
    tot_bf = 0
    syncs = 0

    def _maybe_sync(force: bool = False) -> None:
        nonlocal last_sync, syncs
        if not drive_sync:
            return
        if force or (completed % max(1, sync_every) == 0) or (time.time() - last_sync >= 300.0):
            backup_sqlite_atomic(out_db, drive_sync)
            last_sync = time.time()
            syncs += 1

    ctx = multiprocessing.get_context("spawn")
    n_w = min(max(1, workers), len(tasks))
    try:
        with ctx.Pool(processes=n_w, maxtasksperchild=15) as pool:
            for res in pool.imap_unordered(_process_single_repo, tasks):
                _persist_repo_result(out_db, res)
                completed += 1
                if res["status"] != "done":
                    failed += 1
                tot_fm += len(res["file_metrics"])
                tot_rf += len(res["refactorings"])
                tot_ad += len(res["ast_diffs"])
                tot_dk += len(res["detekt"])
                tot_bf += len(res["bugfix_causes"])
                _maybe_sync(force=False)

                elapsed = time.time() - t_start
                rate = completed / max(elapsed, 1e-6)
                eta_min = ((len(tasks) - completed) / max(rate, 1e-6)) / 60.0
                rn = res["repo"]["repo_name"]
                print(
                    f"[{datetime.now().strftime('%H:%M:%S')}] RQ4 {completed:>3d}/{len(tasks)} ({100*completed/len(tasks):5.1f}%) | "
                    f"ETA {eta_min:5.1f}m | {rn:<34s} [{res['status']}, {res['elapsed_sec']:.1f}s] | "
                    f"files={tot_fm:,d} rfs={tot_rf:,d} diffs={tot_ad:,d} detekt={tot_dk:,d} bf={tot_bf:,d} syncs={syncs}",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n[RQ4] Interrupted cleanly — saving final Drive checkpoint...", flush=True)
        _maybe_sync(force=True)
        raise
    finally:
        _maybe_sync(force=True)

    return {
        "completed": completed,
        "failed": failed,
        "file_metrics": tot_fm,
        "refactorings": tot_rf,
        "ast_diffs": tot_ad,
        "detekt_findings": tot_dk,
        "bugfix_causes": tot_bf,
        "elapsed_sec": round(time.time() - t_start, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MigTrace RQ4 AST Refactoring, Idiomaticity & Detekt Runner")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-db", type=Path, required=True)
    ap.add_argument("--rm-cp", type=str, default=None, help="Java classpath (<classes>:<rm_lib>/*) for RQ4RefactoringRunner")
    ap.add_argument("--detekt-jar", type=str, default=None)
    ap.add_argument("--drive-sync", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--rm-timeout", type=int, default=90)
    ap.add_argument("--repo-timeout", type=int, default=900)
    ap.add_argument("--sync-every", type=int, default=5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--repos", type=str, default=None, help="Comma-separated owner/repo subset for smoke tests")
    ap.add_argument("--shard-index", type=int, default=None, help="1-based shard index (e.g. 1 or 2)")
    ap.add_argument("--shard-count", type=int, default=None, help="Total number of parallel shards (e.g. 2)")
    ap.add_argument("--skip-rm", action="store_true")
    ap.add_argument("--skip-detekt", action="store_true")
    args = ap.parse_args(argv)

    only = [x.strip() for x in args.repos.split(",") if x.strip()] if args.repos else None
    summary = run_rq4(
        manifest_path=args.manifest,
        out_db=args.out_db,
        rm_cp=args.rm_cp,
        detekt_jar=args.detekt_jar,
        drive_sync=args.drive_sync,
        workers=args.workers,
        rm_timeout=args.rm_timeout,
        repo_timeout=args.repo_timeout,
        sync_every=args.sync_every,
        limit=args.limit,
        only_repos=only,
        shard_index=args.shard_index,
        shard_count=args.shard_count,
        skip_rm=args.skip_rm,
        skip_detekt=args.skip_detekt,
    )
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
