"""Full-body Git commit streaming, cross-language file matching, and Strangler Fig detection.

Design highlights:
  - Streams full commit body (%b), parent hashes (%P), committer (%cn/%ce), and RFC822 trailers
    in a single git log pass (zero extra git commands, preserves Co-Authored-By trailers).
  - Records a compact commit_timeline in the same pass for baseline velocity and 30/60d
    post-migration stabilization tracking.
  - Pure CPU implementation with zero GPU or neural embedding dependencies.
"""
from __future__ import annotations

from datetime import datetime, timezone
import functools
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Any, Dict, List, Optional, Set, Tuple

from migtrace.attribution import classify_commit, parse_git_trailers
from migtrace.config import is_ignored_file, is_ignored_source_path, is_vendored_or_dependency_path
from migtrace.languages import detect_language, is_migration_eligible_language
from migtrace.matcher import (
    are_platform_dirs_compatible,
    are_roles_compatible,
    are_subtokens_domain_compatible,
    are_test_tiers_compatible,
    are_tiers_compatible,
    are_tokens_equivalent,
    calculate_subtoken_jaccard,
    calculate_subtoken_overlap,
    count_matching_tokens,
    extract_subtokens,
    get_architectural_role,
    is_header_impl_mismatch_1to1,
    is_test_file_path,
    normalize_stem,
    solve_n_to_one,
    solve_one_to_n,
)
from migtrace.models import (
    DecompositionBundle,
    FileReplacementPair,
    MigrationCandidate,
)
from migtrace.strangler import StranglerMigrationTracker

COMMIT_START_MARKER = "\x1eCOMMIT_START\x1f"
COMMIT_END_MARKER = "\x1eCOMMIT_END"
GIT_LOG_FORMAT = "%x1eCOMMIT_START%x1f%H%x1f%P%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%aI%x1f%s%x1f%b%x1eCOMMIT_END"

GENERIC_STEMS: Set[str] = {
    "__init__", "index", "mod", "lib", "main", "config", "types", "test",
    "setup", "utils", "common", "app", "package", "build", "api", "core",
    "server", "client", "constants", "helpers", "base", "spec", "tests",
    "controller", "controllers", "service", "services", "handler", "handlers",
    "router", "routes", "route", "model", "models", "schema", "schemas",
    "error", "errors", "logger", "log", "events", "event", "listener", "listeners",
    "middleware", "middlewares", "adapter", "adapters", "factory", "factories",
    "manager", "managers", "worker", "workers", "job", "jobs", "queue", "queues",
    "task", "tasks", "state", "store", "action", "actions", "reducer", "reducers",
    "context", "entity", "entities", "dto", "dtos", "view", "views",
    "bootstrap", "entry", "cli", "runner", "engine", "plugin", "plugins",
    "extension", "extensions", "options", "params", "interface", "interfaces",
}

LANGUAGE_DIR_NAMES: Set[str] = {
    "java", "kotlin", "kt", "js", "javascript", "ts", "typescript",
    "py", "python", "rb", "ruby", "cpp", "c", "cxx", "rust", "rs",
    "go", "golang", "cs", "csharp", "swift", "objc", "m", "scala",
    "dart", "php",
}

HEADER_EXTS: Set[str] = {".h", ".hpp", ".hxx", ".hh", ".h++", ".tpp", ".inl"}
IMPL_EXTS: Set[str] = {".c", ".m", ".mm", ".cpp", ".cc", ".cxx", ".c++"}
VENDORED_DIR_PATTERNS: Set[str] = {
    "package", "packages", "vendor", "third_party", "third-party", "thirdparty",
    "3rdparty", "3rd_party", "3rd-party", "submodules", "external", "deps", "modules",
}
GENERIC_ROOTS: Set[str] = {
    "src", "main", "app", "lib", "core", ".", "source", "pkg",
    "platform", "types", "util", "utils", "common", "components", "models",
    "services", "controllers", "handlers", "views", "internal", "helpers",
    "include", "inc", "headers",
}
SAMPLE_DIR_PATTERNS: Set[str] = {
    "example", "examples", "sample", "samples", "demo", "demos",
    "fixture", "fixtures", "doc", "docs", "guide", "guides",
    "snippet", "snippets", "tutorial", "tutorials", "showcase",
}
REVERT_SUBJECT_REGEX = re.compile(r'^revert\s+["\']|^revert\b.*\bcommit\s+[0-9a-f]{7}', re.IGNORECASE)
FRONTEND_TIERS: Set[str] = {"frontend", "client", "web", "ui", "mobile", "ios", "android", "browser"}
BACKEND_TIERS: Set[str] = {"backend", "server", "api", "daemon", "services", "cli", "cmd", "worker", "workers"}
INFRA_TIERS: Set[str] = {"devops", "infra", "deploy", "docker", "k8s", "terraform"}

MIGRATION_INTENT_REGEX = re.compile(
    r"(\bmigrat(e|ed|es|ing|ion)\b|\bport(ed|ing|s)?\b|\bconvert(ed|ing|s|ion)?\b"
    r"|\brewrit(e|ing|ten)\b|\breimplement(ed|ing|ation)?\b|\bj2k\b"
    r"|\bto\s+(kotlin|typescript|rust|go|swift|c\+\+)\b)",
    re.IGNORECASE,
)

NON_LANG_MIGRATION_TARGET_REGEX = re.compile(
    r"\b(migrat(e|ed|ing|ion)|convert(ed|ing)?|switch(ed|ing)?)\b.{0,40}"
    r"\b(pnpm|yarn|npm|bun|gradle|maven|cmake|ninja|bazel|jest|vitest|webpack|vite|eslint|prettier|submodule|github\s+actions|ci/cd|docker|kubernetes|k8s|postgres|mysql|sqlite|redis)\b",
    re.IGNORECASE,
)


def has_migration_intent(message: str) -> bool:
    if not message:
        return False
    if not MIGRATION_INTENT_REGEX.search(message):
        return False
    if NON_LANG_MIGRATION_TARGET_REGEX.search(message):
        return False
    return True


@functools.lru_cache(maxsize=16384)
def _get_lang_for_path(file_path: str) -> Optional[str]:
    if not file_path:
        return None
    clean_p = file_path
    if "=>" in clean_p:
        clean_p = clean_p.split("=>")[-1]
    clean_p = re.sub(r"[\{\}\s]", "", clean_p)
    p = Path(clean_p)
    if is_ignored_file(p):
        return None
    spec = detect_language(p.name, p.suffix)
    if spec and spec.category == "Programming":
        return spec.name
    return None


def _clean_test_stem(stem: str) -> str:
    s = re.sub(r"^\d+[_\.-]+", "", stem.lower())
    s = re.sub(r"[\._-]tests?$", "", s)
    s = re.sub(r"tests?$", "", s)
    return re.sub(r"[\W_]+", "", s)


def _match_commit_replacements(
    commit_hash: str,
    del_files: Dict[str, Tuple[str, int, str]],  # path -> (lang, loc, blob_sha)
    add_files: Dict[str, Tuple[str, int, str]],  # path -> (lang, loc, blob_sha)
) -> Tuple[List[FileReplacementPair], List[DecompositionBundle], Set[str], Set[str]]:
    """Run intra-commit non-AI matching passes (exact stem, normalized stem, subtoken, 1:N, N:1)."""
    pairs: List[FileReplacementPair] = []
    bundles: List[DecompositionBundle] = []
    used_del: Set[str] = set()
    used_add: Set[str] = set()

    if not del_files or not add_files:
        return pairs, bundles, used_del, used_add

    # 1. Prune intra-language moves/renames (same language deleted & added with matching stem or identical blob SHA)
    add_by_sha = {sha: (p, l) for p, (l, _, sha) in add_files.items() if sha and not sha.startswith("0000000")}
    for dp, (dl, _, dsha) in del_files.items():
        if dsha in add_by_sha:
            ap, al = add_by_sha[dsha]
            if dl == al:
                used_del.add(dp)
                used_add.add(ap)
                continue
            # Identical content rename across languages (e.g. untouched .js renamed to .ts) -> exclude false positive unless tiny
            # Actually for JS->TS valid valid renames can have identical content, for Java->Kotlin never identical.
            if not ((dl == "JavaScript" and al == "TypeScript") or (dl == "C" and al == "C++")):
                used_del.add(dp)
                used_add.add(ap)
                continue

    for dp, (dl, _, _) in del_files.items():
        if dp in used_del:
            continue
        dstem = _clean_test_stem(PurePosixPath(dp.replace("\\", "/")).stem)
        for ap, (al, _, _) in add_files.items():
            if ap in used_add or al != dl:
                continue
            astem = _clean_test_stem(PurePosixPath(ap.replace("\\", "/")).stem)
            if dstem and dstem == astem:
                used_del.add(dp)
                used_add.add(ap)
                break

    # Index remaining deleted files
    del_exact: Dict[str, List[Tuple[str, str, int, str, PurePosixPath, Set[str]]]] = {}
    del_norm: Dict[str, List[Tuple[str, str, int, str, PurePosixPath, Set[str]]]] = {}
    all_del: List[Tuple[str, str, int, str, PurePosixPath, Set[str]]] = []

    for dp, (dl, dloc, _) in del_files.items():
        if dp in used_del:
            continue
        dpos = PurePosixPath(dp.replace("\\", "/"))
        raw_stem = dpos.stem
        item = (dp, dl, dloc, str(dpos.parent).lower(), dpos, extract_subtokens(raw_stem))
        del_exact.setdefault(raw_stem.lower(), []).append(item)
        del_norm.setdefault(normalize_stem(raw_stem), []).append(item)
        all_del.append(item)

    if not all_del:
        return pairs, bundles, used_del, used_add

    # Pass 1 (Exact stem) + Pass 2 (Normalized stem) + Pass 3 (Subtoken similarity)
    for ap, (al, aloc, _) in add_files.items():
        if ap in used_add:
            continue
        apos = PurePosixPath(ap.replace("\\", "/"))
        a_stem_raw = apos.stem
        a_stem = a_stem_raw.lower()
        a_norm = normalize_stem(a_stem_raw)
        a_dir = str(apos.parent).lower()
        a_parts = [x.lower() for x in apos.parts]
        a_is_test = is_test_file_path(ap)
        a_subtokens = extract_subtokens(a_stem_raw)
        a_role = get_architectural_role(ap)

        candidates_for_add: List[Tuple[float, str, Tuple[str, str, int, str, PurePosixPath, Set[str]]]] = []
        if a_stem in del_exact:
            for item in del_exact[a_stem]:
                candidates_for_add.append((1.0, "same_basename", item))
        elif a_norm and a_norm in del_norm:
            for item in del_norm[a_norm]:
                candidates_for_add.append((0.92, "normalized_stem", item))
        elif len(all_del) <= 200 and len(add_files) <= 200:
            for item in all_del:
                dp, dl, dloc, ddir, dpos, dsub = item
                if dl == al or dp in used_del:
                    continue
                if not a_subtokens or not dsub:
                    continue
                jacc = calculate_subtoken_jaccard(dsub, a_subtokens)
                ovlp = calculate_subtoken_overlap(dsub, a_subtokens)
                sim = max(jacc, ovlp * 0.85)
                if sim >= 0.65 and are_subtokens_domain_compatible(dsub, a_subtokens):
                    candidates_for_add.append((round(sim, 2), "subtoken_similarity", item))

        valid_matches: List[Dict[str, Any]] = []
        for sim_score, mtype, item in candidates_for_add:
            dp, dl, dloc, ddir, dpos, dsub = item
            if dl == al or dp in used_del:
                continue
            d_is_test = is_test_file_path(dp)
            if d_is_test != a_is_test:
                continue
            if not are_test_tiers_compatible(dp, ap):
                continue
            if not are_platform_dirs_compatible(dp, ap):
                continue
            if not are_tiers_compatible(dp, ap):
                continue
            if is_header_impl_mismatch_1to1(dp, ap):
                continue
            d_role = get_architectural_role(dp)
            if mtype == "subtoken_similarity" and not are_roles_compatible(d_role, a_role):
                continue

            d_parts = [x.lower() for x in dpos.parts]
            if bool(VENDORED_DIR_PATTERNS.intersection(d_parts[:-1])) != bool(VENDORED_DIR_PATTERNS.intersection(a_parts[:-1])):
                continue
            if bool(SAMPLE_DIR_PATTERNS.intersection(d_parts)) != bool(SAMPLE_DIR_PATTERNS.intersection(a_parts)):
                continue

            # Directory ancestry compatibility (allows mirrored src/main/java <-> src/main/kotlin)
            if ddir != a_dir:
                d_dir_set = set(d_parts[:-1]) - LANGUAGE_DIR_NAMES - GENERIC_ROOTS
                a_dir_set = set(a_parts[:-1]) - LANGUAGE_DIR_NAMES - GENERIC_ROOTS
                if (a_stem in GENERIC_STEMS or dpos.stem.lower() in GENERIC_STEMS) and not (d_dir_set & a_dir_set):
                    if d_dir_set or a_dir_set:
                        continue
                if d_dir_set and a_dir_set and not (d_dir_set & a_dir_set):
                    # Allow renamed subsystem directories if subtokens overlap
                    d_toks = set().union(*(extract_subtokens(p) for p in d_dir_set))
                    a_toks = set().union(*(extract_subtokens(p) for p in a_dir_set))
                    if calculate_subtoken_overlap(d_toks, a_toks) < 0.5 and count_matching_tokens(d_toks, a_toks) < 2:
                        continue

            valid_matches.append({
                "dp": dp,
                "dl": dl,
                "dloc": dloc,
                "dpos": dpos,
                "ddir": ddir,
                "mtype": mtype,
                "sim": sim_score,
                "is_test": d_is_test and a_is_test,
                "is_sample": bool(SAMPLE_DIR_PATTERNS.intersection(d_parts)),
            })

        if not valid_matches:
            continue

        # Prefer exact directory match if multiple candidates exist
        exact_dir = [m for m in valid_matches if m["ddir"] == a_dir]
        if exact_dir:
            valid_matches = exact_dir

        has_hdr = any(m["dpos"].suffix.lower() in HEADER_EXTS for m in valid_matches)
        has_impl = any(m["dpos"].suffix.lower() in IMPL_EXTS for m in valid_matches)

        if len(valid_matches) == 1:
            m = valid_matches[0]
            pairs.append(FileReplacementPair(
                source_file=m["dp"],
                target_file=ap,
                source_language=m["dl"],
                target_language=al,
                source_loc=m["dloc"],
                target_loc=aloc,
                match_type=m["mtype"],
                similarity_score=m["sim"],
                is_test=m["is_test"],
                is_sample=m["is_sample"],
                commit_added=commit_hash,
                commit_deleted=commit_hash,
            ))
            used_del.add(m["dp"])
            used_add.add(ap)
        elif has_hdr and has_impl:
            # Header + Implementation N-to-1 consolidation (e.g., .h + .c -> .rs / .swift)
            src_files = [m["dp"] for m in valid_matches]
            bundles.append(DecompositionBundle(
                bundle_type="N_TO_1",
                source_files=src_files,
                target_files=[ap],
                source_language=valid_matches[0]["dl"],
                target_language=al,
                total_source_loc=sum(m["dloc"] for m in valid_matches),
                total_target_loc=aloc,
                similarity_score=0.95,
                match_type="header_impl_consolidation",
            ))
            for m in valid_matches:
                pairs.append(FileReplacementPair(
                    source_file=m["dp"],
                    target_file=ap,
                    source_language=m["dl"],
                    target_language=al,
                    source_loc=m["dloc"],
                    target_loc=aloc,
                    match_type="header_impl_consolidation",
                    similarity_score=0.95,
                    is_test=m["is_test"],
                    is_sample=m["is_sample"],
                    commit_added=commit_hash,
                    commit_deleted=commit_hash,
                ))
                used_del.add(m["dp"])
            used_add.add(ap)
        else:
            # Pick highest similarity candidate
            best = max(valid_matches, key=lambda m: m["sim"])
            pairs.append(FileReplacementPair(
                source_file=best["dp"],
                target_file=ap,
                source_language=best["dl"],
                target_language=al,
                source_loc=best["dloc"],
                target_loc=aloc,
                match_type=best["mtype"],
                similarity_score=best["sim"],
                is_test=best["is_test"],
                is_sample=best["is_sample"],
                commit_added=commit_hash,
                commit_deleted=commit_hash,
            ))
            used_del.add(best["dp"])
            used_add.add(ap)

    # Pass 3b: Intra-commit 1-to-N decomposition & N-to-1 consolidation on remaining files
    rem_del = {p: (l, loc) for p, (l, loc, _) in del_files.items() if p not in used_del}
    rem_add = {p: (l, loc) for p, (l, loc, _) in add_files.items() if p not in used_add}
    if rem_del and rem_add:
        try:
            one_to_n = solve_one_to_n(rem_del, rem_add)
            for b in one_to_n:
                bundles.append(b)
                for sf in b.source_files:
                    used_del.add(sf)
                    for tf in b.target_files:
                        used_add.add(tf)
                        pairs.append(FileReplacementPair(
                            source_file=sf,
                            target_file=tf,
                            source_language=b.source_language,
                            target_language=b.target_language,
                            source_loc=rem_del.get(sf, ("", 0))[1],
                            target_loc=rem_add.get(tf, ("", 0))[1],
                            match_type="1_to_n_decomposition",
                            similarity_score=round(b.similarity_score, 2),
                            is_test=is_test_file_path(sf) and is_test_file_path(tf),
                            commit_added=commit_hash,
                            commit_deleted=commit_hash,
                        ))
        except Exception:
            pass
        rem_del2 = {p: v for p, v in rem_del.items() if p not in used_del}
        rem_add2 = {p: v for p, v in rem_add.items() if p not in used_add}
        if rem_del2 and rem_add2:
            try:
                n_to_one = solve_n_to_one(rem_del2, rem_add2)
                for b in n_to_one:
                    bundles.append(b)
                    for tf in b.target_files:
                        used_add.add(tf)
                        for sf in b.source_files:
                            used_del.add(sf)
                            pairs.append(FileReplacementPair(
                                source_file=sf,
                                target_file=tf,
                                source_language=b.source_language,
                                target_language=b.target_language,
                                source_loc=rem_del2.get(sf, ("", 0))[1],
                                target_loc=rem_add2.get(tf, ("", 0))[1],
                                match_type="n_to_1_consolidation",
                                similarity_score=round(b.similarity_score, 2),
                                is_test=is_test_file_path(sf) and is_test_file_path(tf),
                                commit_added=commit_hash,
                                commit_deleted=commit_hash,
                            ))
            except Exception:
                pass

    return pairs, bundles, used_del, used_add


def stream_repository_commits(
    repo_dir: Path,
    max_commits: Optional[int] = None,
    use_numstat: bool = True,
    timeout: float = 240.0,
) -> Tuple[List[MigrationCandidate], List[Dict[str, Any]], float]:
    """Single-pass full-body git log streamer.

    Returns:
        (migration_candidates, commit_timeline, baseline_commits_per_30d)
    """
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = ""
    env["GIT_PAGER"] = "cat"

    cmd = [
        "git", "--no-pager", "-C", str(repo_dir), "log",
        "--reverse",
        "--no-renames",
        "--raw",
        "--abbrev=40",
    ]
    if use_numstat:
        cmd.append("--numstat")
    cmd.append(f"--pretty=format:{GIT_LOG_FORMAT}")
    if max_commits:
        cmd.extend(["-n", str(max_commits)])

    res = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )
    if res.returncode != 0 and not res.stdout:
        raise RuntimeError(f"git log failed in {repo_dir}: {res.stderr.strip()[:300]}")

    raw_output = res.stdout
    strangler_tracker = StranglerMigrationTracker(
        max_commit_lag=50,
        max_days_lag=90.0,
        use_gpu=False,
        repo_dir=repo_dir,
    )

    candidates: List[MigrationCandidate] = []
    commit_timeline: List[Dict[str, Any]] = []
    commit_dates_dt: List[datetime] = []

    chunks = raw_output.split(COMMIT_START_MARKER)
    commit_idx = 0

    for chunk in chunks:
        if not chunk or COMMIT_END_MARKER not in chunk:
            continue
        header_part, diff_part = chunk.split(COMMIT_END_MARKER, 1)
        fields = header_part.split("\x1f")
        if len(fields) < 9:
            continue

        chash = fields[0].strip()
        parents_raw = fields[1].strip()
        parents = parents_raw.split() if parents_raw else []
        author_name = fields[2].strip()
        author_email = fields[3].strip()
        committer_name = fields[4].strip()
        committer_email = fields[5].strip()
        commit_date = fields[6].strip()
        subject = fields[7].strip()
        body = "\x1f".join(fields[8:]).strip()

        try:
            dt = datetime.fromisoformat(commit_date.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            commit_dates_dt.append(dt.astimezone(timezone.utc))
        except Exception:
            pass

        # Parse --raw lines and --numstat lines
        raw_status: Dict[str, Tuple[str, str, str]] = {}  # path -> (status, old_sha, new_sha)
        numstat_map: Dict[str, Tuple[int, int]] = {}  # path -> (added, deleted)

        for line in diff_part.splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(":"):
                # :100644 000000 <old_sha> <new_sha> D\tpath
                tab_parts = line.split("\t", 1)
                if len(tab_parts) == 2:
                    meta = tab_parts[0].split()
                    fpath = tab_parts[1].strip()
                    if len(meta) >= 5:
                        raw_status[fpath] = (meta[4], meta[2], meta[3])
            else:
                parts = line.split("\t")
                if len(parts) >= 3:
                    a_str, d_str, fpath = parts[0], parts[1], parts[2].strip()
                    add_n = int(a_str) if a_str.isdigit() else 0
                    del_n = int(d_str) if d_str.isdigit() else 0
                    numstat_map[fpath] = (add_n, del_n)

        # Build compact timeline entry (for stabilization & velocity)
        touched_files: List[Tuple[str, str, int, int]] = []
        del_files: Dict[str, Tuple[str, int, str]] = {}
        add_files: Dict[str, Tuple[str, int, str]] = {}
        lang_del_loc: Dict[str, int] = {}
        lang_add_loc: Dict[str, int] = {}
        file_changes: List[Dict[str, Any]] = []

        all_paths = set(raw_status.keys()) | set(numstat_map.keys())
        for fpath in all_paths:
            st, old_sha, new_sha = raw_status.get(fpath, ("M", "", ""))
            add_n, del_n = numstat_map.get(fpath, (0, 0))
            touched_files.append((fpath, st, add_n, del_n))

            lang = _get_lang_for_path(fpath)
            if not lang or not is_migration_eligible_language(lang):
                continue
            if is_ignored_source_path(fpath) or is_vendored_or_dependency_path(fpath):
                continue

            if del_n > 0 or st.startswith("D"):
                lang_del_loc[lang] = lang_del_loc.get(lang, 0) + max(del_n, 1 if st.startswith("D") else 0)
            if add_n > 0 or st.startswith("A"):
                lang_add_loc[lang] = lang_add_loc.get(lang, 0) + max(add_n, 1 if st.startswith("A") else 0)

            file_changes.append({
                "path": fpath,
                "status": st,
                "language": lang,
                "added": add_n,
                "deleted": del_n,
            })
            if st.startswith("D"):
                del_files[fpath] = (lang, max(del_n, 1), old_sha)
            elif st.startswith("A"):
                add_files[fpath] = (lang, max(add_n, 1), new_sha)

        commit_timeline.append({
            "hash": chash,
            "date": commit_date,
            "author_name": author_name,
            "author_email": author_email,
            "committer_name": committer_name,
            "committer_email": committer_email,
            "subject": subject,
            "body": body,
            "touched_files": touched_files,
        })

        # Skip pure merge commits & git-revert commits for migration counting (still kept in timeline!)
        commit_idx += 1
        if len(parents) > 1 and not (del_files and add_files):
            continue
        if REVERT_SUBJECT_REGEX.search(subject):
            continue

        # Run intra-commit matching
        direct_pairs, direct_bundles, used_del, used_add = _match_commit_replacements(
            chash, del_files, add_files
        )

        # Feed unmatched added/deleted files to multi-commit Strangler Fig tracker
        unmatched_del = {
            p: (l, loc)
            for p, (l, loc, _) in del_files.items()
            if p not in used_del
        }
        unmatched_add = {
            p: (l, loc)
            for p, (l, loc, _) in add_files.items()
            if p not in used_add
        }
        unmatched_shas = {
            p: sha
            for p, (_, _, sha) in {**del_files, **add_files}.items()
            if (p in unmatched_del or p in unmatched_add) and sha
        }
        strangler_pairs: List[FileReplacementPair] = []
        if unmatched_del or unmatched_add:
            s_matches = strangler_tracker.process_commit(
                commit_hash=chash,
                commit_date=commit_date,
                added_files=unmatched_add,
                deleted_files=unmatched_del,
                file_shas=unmatched_shas,
            )
            for sm in s_matches:
                strangler_pairs.append(FileReplacementPair(
                    source_file=sm.source_file,
                    target_file=sm.target_file,
                    source_language=sm.source_language,
                    target_language=sm.target_language,
                    source_loc=sm.source_loc,
                    target_loc=sm.target_loc,
                    match_type=sm.match_type,
                    similarity_score=round(sm.similarity_score, 2),
                    is_test=sm.is_test,
                    is_sample=sm.is_sample,
                    commit_added=sm.commit_added,
                    commit_deleted=sm.commit_deleted,
                    strangler_commit_lag=sm.commit_distance,
                    strangler_days_lag=round(sm.duration_days, 2),
                ))

        all_pairs = direct_pairs + strangler_pairs
        if not all_pairs and not direct_bundles:
            continue

        # Determine dominant (source -> target) language pair in this commit
        pair_counts: Dict[Tuple[str, str], int] = {}
        for p in all_pairs:
            k = (p.source_language, p.target_language)
            pair_counts[k] = pair_counts.get(k, 0) + 1
        dom_src, dom_tgt = max(pair_counts.items(), key=lambda x: x[1])[0]

        trailers = parse_git_trailers(body)
        attr = classify_commit(
            author_name=author_name,
            author_email=author_email,
            committer_name=committer_name,
            committer_email=committer_email,
            subject=subject,
            body=body,
            trailers=trailers,
            commit_date=commit_date,
        )

        # Classification & confidence
        intent_flag = has_migration_intent(f"{subject}\n{body}")
        if strangler_pairs and not direct_pairs:
            cls_label = "Strangler Fig (Multi-Commit)"
            conf = 92.0
        elif direct_bundles:
            cls_label = "N-to-1 Consolidation" if any(b.bundle_type == "N_TO_1" for b in direct_bundles) else "1-to-N Decomposition"
            conf = 93.0
        else:
            cls_label = "Direct File Replacement"
            conf = 95.0 if intent_flag else 92.0

        includes_tests = any(p.is_test for p in all_pairs)

        candidates.append(MigrationCandidate(
            commit_hash=chash,
            short_hash=chash[:8],
            parent_hashes=parents,
            commit_date=commit_date,
            author_name=author_name,
            author_email=author_email,
            committer_name=committer_name,
            committer_email=committer_email,
            subject=subject,
            body=body,
            trailers=trailers,
            source_language=dom_src,
            target_language=dom_tgt,
            source_deleted_loc=lang_del_loc.get(dom_src, sum(p.source_loc for p in all_pairs if p.source_language == dom_src)),
            target_added_loc=lang_add_loc.get(dom_tgt, sum(p.target_loc for p in all_pairs if p.target_language == dom_tgt)),
            classification=cls_label,
            confidence=conf,
            replacement_pairs=all_pairs,
            decomposition_bundles=direct_bundles,
            file_changes=file_changes,
            includes_tests=includes_tests,
            is_merge_commit=len(parents) > 1,
            files_migrated=len(all_pairs),
            has_migration_intent=intent_flag,
            attribution=attr,
        ))

    # Compute baseline repo commit velocity (commits per 30 days)
    baseline_per_30d = 0.0
    if len(commit_dates_dt) >= 2:
        span_days = max(1.0, (commit_dates_dt[-1] - commit_dates_dt[0]).total_seconds() / 86400.0)
        baseline_per_30d = round((len(commit_dates_dt) / span_days) * 30.0, 2)

    return candidates, commit_timeline, baseline_per_30d
