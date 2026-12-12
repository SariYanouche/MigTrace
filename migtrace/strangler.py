"""Strangler Fig Pattern (Multi-Commit / Phased Migration) Engine.

Detects asynchronous, multi-commit software migrations across a temporal sliding
window. Pairs target files introduced in earlier commits with legacy source files
decommissioned in subsequent commits, resolving the 100% false-negative rate
of single-commit co-change miners on phased real-world refactorings.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from migtrace.config import is_ignored_source_path, is_vendored_or_dependency_path
from migtrace.languages import (
    detect_language,
    is_migration_eligible_language,
    is_programming_language,
)
from migtrace.matcher import (
    ContractInvariants,
    are_platform_dirs_compatible,
    are_roles_compatible,
    are_roles_compatible_consolidation,
    are_subtokens_domain_compatible,
    are_tiers_compatible,
    batch_get_blob_contents,
    calculate_subtoken_jaccard,
    calculate_subtoken_overlap,
    count_matching_tokens,
    extract_contract_invariants,
    extract_subtokens,
    get_architectural_role,
    is_header_impl_mismatch_1to1,
    is_test_file_path,
    normalize_stem,
)
from migtrace.models import DecompositionBundle, MigrationArchetype


# Generic stems that frequently collide across directories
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

# Recognized language root directory names to normalize mirrored architectures (e.g. src/java/... vs src/kotlin/...)
LANGUAGE_DIR_NAMES: Set[str] = {
    "java", "kotlin", "kt", "js", "javascript", "ts", "typescript",
    "py", "python", "rb", "ruby", "cpp", "c", "cxx", "rust", "rs",
    "go", "golang", "cs", "csharp", "swift", "objc", "m", "scala",
    "dart", "php",
}

# Tooling and configuration filenames that do not constitute code migrations
TOOLING_CONFIG_PATTERNS = (
    ".config.", ".eslintrc", "prettier.config", "babel.config", "postcss.config",
    "tailwind.config", "rollup.config", "jest.config", "vitest.config", "playwright.config"
)
TOOLING_MANIFESTS = {
    "build.gradle.kts", "settings.gradle.kts", "init.gradle.kts",
    "podfile", "fastfile", "gemfile", "rakefile", "capfile", "vagrantfile", "brewfile",
    "setup.py", "tasks.py", "noxfile.py"
}

HEADER_EXTS = {".h", ".hpp", ".hxx", ".hh", ".h++", ".tpp", ".inl"}
IMPL_EXTS = {".c", ".m", ".mm", ".cpp", ".cc", ".cxx", ".c++"}
PLATFORM_DIRS = {"ios", "android", "windows", "win32", "linux", "macos", "darwin", "posix", "unix", "web", "native"}
SAMPLE_DIR_PATTERNS = {
    "example", "examples", "sample", "samples", "demo", "demos",
    "fixture", "fixtures", "doc", "docs", "guide", "guides",
    "snippet", "snippets", "tutorial", "tutorials", "showcase",
}
VENDORED_DIR_PATTERNS = {
    "package", "packages", "vendor", "third_party", "third-party", "thirdparty",
    "3rdparty", "3rd_party", "3rd-party", "submodules", "external", "deps", "modules"
}
GENERIC_ROOTS = {
    "src", "main", "app", "lib", "core", ".", "source", "pkg",
    "platform", "types", "util", "utils", "common", "components", "models",
    "services", "controllers", "handlers", "views", "internal", "helpers",
    "include", "inc", "headers"
}


def get_effective_depth(parts: List[str]) -> int:
    """Calculate directory depth normalizing for packaging conventions (src, main, java, reverse domains)."""
    p = [x.lower() for x in parts]
    p = [x for x in p if x not in {"src", "main", "test", "java", "kotlin", "scala", "pkg", "lib", "source"}]
    if p and p[0] in {"com", "org", "net", "io", "dev", "me", "co", "de", "cn", "fr", "uk"}:
        p = p[1:]
        if p and len(p) > 2:
            p = p[1:]
    return len(p)


def parse_iso_timestamp(date_str: str) -> float:
    """Parse an ISO 8601 date string to UNIX timestamp, falling back to 0.0."""
    if not date_str:
        return 0.0
    try:
        dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        pass
    try:
        # Fallback for git format '%ai': YYYY-MM-DD HH:MM:SS +ZZZZ
        dt = datetime.strptime(date_str[:19], "%Y-%m-%d %H:%M:%S")
        return dt.replace(tzinfo=timezone.utc).timestamp()
    except Exception:
        return 0.0


@dataclass
class StranglerAnchor:
    """Represents a file addition or deletion observed at a point in commit history."""
    file_path: str
    language: str
    loc: int
    change_type: str  # "added" or "deleted"
    commit_hash: str
    short_hash: str
    commit_date: str
    commit_timestamp: float
    commit_index: int
    raw_stem: str
    stem_lower: str
    stem_norm: str
    subtokens: Set[str]
    architectural_role: str
    is_test: bool
    is_sample: bool
    dir_path: str
    parts: List[str]
    file_sha: Optional[str] = None
    contract_invariants: Optional[ContractInvariants] = None


@dataclass
class StranglerMatch:
    """A verified multi-commit Strangler Fig migration pair."""
    source_file: str
    source_language: str
    target_file: str
    target_language: str
    source_loc: int
    target_loc: int
    match_type: str  # "strangler_exact", "strangler_normalized", "strangler_subtoken", "strangler_contract"
    similarity_score: float
    commit_added: str
    commit_deleted: str
    commit_distance: int
    duration_days: float
    architectural_role: Optional[str] = None
    is_test: bool = False
    is_sample: bool = False
    matched_invariants: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "deleted_file": self.source_file,
            "added_file": self.target_file,
            "source_lang": self.source_language,
            "target_lang": self.target_language,
            "source_loc": self.source_loc,
            "target_loc": self.target_loc,
            "match_type": self.match_type,
            "similarity_score": round(self.similarity_score, 2),
            "commit_added": self.commit_added,
            "commit_deleted": self.commit_deleted,
            "commit_distance": self.commit_distance,
            "duration_days": round(self.duration_days, 1),
            "architectural_role": self.architectural_role,
            "is_test": self.is_test,
            "is_sample": self.is_sample,
            "matched_invariants": self.matched_invariants,
        }


def validate_strangler_ancestry(
    parts_a: List[str],
    parts_b: List[str],
    dir_a: str,
    dir_b: str,
    stem: str,
) -> bool:
    """Ensure two files in different directories share meaningful architectural ancestry."""
    if dir_a == dir_b:
        return True
    if stem in GENERIC_STEMS:
        del_parent = parts_a[-2].lower() if len(parts_a) >= 2 else ""
        add_parent = parts_b[-2].lower() if len(parts_b) >= 2 else ""
        immediate_match = (
            del_parent == add_parent
            and del_parent not in GENERIC_ROOTS
            and del_parent not in LANGUAGE_DIR_NAMES
        )
        if not immediate_match:
            return False

    # Depth check: replacement files should have comparable directory depth
    if abs(get_effective_depth(parts_a) - get_effective_depth(parts_b)) > 2:
        return False

    # Monorepo / Multi-project subsystem isolation:
    # Disallow pairing files between orthogonal architectural tiers (e.g. frontend UI vs backend service).
    # Allow pairing within same tier (e.g. backend-py vs backend-go, server vs api) or between generic roots and backend.
    if len(parts_a) >= 2 and len(parts_b) >= 2 and parts_a[0] != parts_b[0]:
        root_a = parts_a[0]
        root_b = parts_b[0]
        FRONTEND_TIERS = {"frontend", "client", "web", "ui", "mobile", "ios", "android", "browser"}
        BACKEND_TIERS = {"backend", "server", "api", "daemon", "services", "cli", "cmd", "worker", "workers"}
        INFRA_TIERS = {"devops", "infra", "deploy", "docker", "k8s", "terraform"}
        is_front_a = any(k in root_a for k in FRONTEND_TIERS)
        is_front_b = any(k in root_b for k in FRONTEND_TIERS)
        is_back_a = any(k in root_a for k in BACKEND_TIERS)
        is_back_b = any(k in root_b for k in BACKEND_TIERS)
        is_infra_a = any(k in root_a for k in INFRA_TIERS)
        is_infra_b = any(k in root_b for k in INFRA_TIERS)

        # Disallow pairing frontend with backend or infra
        if (is_front_a and (is_back_b or is_infra_b)) or (is_front_b and (is_back_a or is_infra_a)):
            return False
        # Disallow pairing infra with backend
        if (is_infra_a and is_back_b) or (is_infra_b and is_back_a):
            return False

    # Submodule / Vendored parity
    a_has_vendor = bool(VENDORED_DIR_PATTERNS.intersection(parts_a[:-1]))
    b_has_vendor = bool(VENDORED_DIR_PATTERNS.intersection(parts_b[:-1]))
    if a_has_vendor != b_has_vendor:
        return False

    # Ancestry intersection allowing mirrored language roots and generic roots
    non_roots_a = set(parts_a[:-1]) - LANGUAGE_DIR_NAMES - GENERIC_ROOTS
    non_roots_b = set(parts_b[:-1]) - LANGUAGE_DIR_NAMES - GENERIC_ROOTS
    dirs_a = set(parts_a[:-1]) - LANGUAGE_DIR_NAMES
    dirs_b = set(parts_b[:-1]) - LANGUAGE_DIR_NAMES
    if dirs_a and dirs_b and not (dirs_a & dirs_b):
        # Allow if both files are simply located in their respective top-level language or generic root directories
        if not (not non_roots_a and not non_roots_b):
            return False

    # If the only common ancestry is generic root names or architectural nouns, require specific match
    common_dirs = dirs_a & dirs_b
    if common_dirs.issubset(GENERIC_ROOTS) and len(parts_a) > 2 and len(parts_b) > 2:
        spec_a = dirs_a - GENERIC_ROOTS
        spec_b = dirs_b - GENERIC_ROOTS
        if spec_a and spec_b and not (spec_a & spec_b):
            return False

    return True


def are_strangler_eligible_pair(del_a: StranglerAnchor, add_a: StranglerAnchor) -> bool:
    """Evaluate whether an added anchor and deleted anchor satisfy all domain and structural guards."""
    # 1. Strict cross-language requirement
    if del_a.language == add_a.language:
        return False

    # 1b. Exclude vendored, dependency, build/dist, or third-party paths
    if is_ignored_source_path(del_a.file_path) or is_ignored_source_path(add_a.file_path):
        return False

    # 2. Both languages must be genuine migration-eligible programming languages
    if not is_migration_eligible_language(del_a.language) or not is_migration_eligible_language(add_a.language):
        return False

    # 3. Test boundary isolation (production file cannot pair with a test file)
    if del_a.is_test != add_a.is_test:
        return False

    # 4. Architectural role compatibility (e.g. Activity cannot pair with Matcher/Executor)
    if not are_roles_compatible_consolidation(del_a.architectural_role, add_a.architectural_role):
        return False

    # 5. Exclude pure file renames with zero content modification (identical blob SHA)
    if del_a.file_sha and add_a.file_sha and del_a.file_sha == add_a.file_sha:
        return False

    # 6. Header vs header or header vs implementation within C/C++/Objective-C family is NOT a migration
    del_ext = Path(del_a.file_path).suffix.lower()
    add_ext = Path(add_a.file_path).suffix.lower()
    if del_ext in HEADER_EXTS and add_ext in HEADER_EXTS:
        return False
    if (del_ext in HEADER_EXTS and add_ext in IMPL_EXTS) or (del_ext in IMPL_EXTS and add_ext in HEADER_EXTS):
        return False

    # JNI C/C++ header vs Java class is a native binding interface, NOT a migration
    if (del_ext in HEADER_EXTS and add_ext == ".java") or (del_ext == ".java" and add_ext in HEADER_EXTS):
        return False

    # Guard: Standalone C/C++ header vs non-C implementation 1-to-1 mismatch (e.g. .h -> .py or .js)
    if is_header_impl_mismatch_1to1(del_a.file_path, add_a.file_path):
        return False

    # Guard: Web client assets vs compiled native backend engines
    if not are_tiers_compatible(del_a.file_path, add_a.file_path):
        return False

    # Multi-language bindings, client SDKs, and dual-target playgrounds
    BINDINGS_DIR_PATTERNS = ("bindings", "binding", "clients", "client", "sdks", "sdk", "wrappers", "wrapper", "playgrounds", "playground")
    del_has_bind = any(any(b in p for b in BINDINGS_DIR_PATTERNS) for p in del_a.parts[:-1])
    add_has_bind = any(any(b in p for b in BINDINGS_DIR_PATTERNS) for p in add_a.parts[:-1])
    if del_has_bind or add_has_bind:
        if set(del_a.parts[:-1]) != set(add_a.parts[:-1]):
            return False

    # 7. Tooling, bundler, and linter configs, bridging headers
    del_name = Path(del_a.file_path).name.lower()
    add_name = Path(add_a.file_path).name.lower()
    if "bridging-header" in del_name or "bridging-header" in add_name:
        return False
    if any(p in del_name for p in TOOLING_CONFIG_PATTERNS) or any(p in add_name for p in TOOLING_CONFIG_PATTERNS):
        return False
    if del_name in TOOLING_MANIFESTS or add_name in TOOLING_MANIFESTS:
        return False

    # 8. TypeScript declaration (.d.ts) vs implementation (.js / .ts)
    if del_name.endswith(".d.ts") or add_name.endswith(".d.ts"):
        return False

    # 9. Cross-platform bridge & OS parity (e.g. ios/ vs android/, windows/ vs linux/)
    del_plats = PLATFORM_DIRS.intersection(del_a.parts)
    add_plats = PLATFORM_DIRS.intersection(add_a.parts)
    if del_plats and add_plats and del_plats != add_plats:
        return False
    if not are_platform_dirs_compatible(del_a.file_path, add_a.file_path, del_a.language, add_a.language):
        return False

    # 10. Sample app parity
    if del_a.is_sample != add_a.is_sample:
        return False

    # 11. Minimum stem length
    if len(del_a.stem_lower) <= 2 or len(add_a.stem_lower) <= 2:
        return False

    # 12. Directory tree & ancestry validation
    if not validate_strangler_ancestry(del_a.parts, add_a.parts, del_a.dir_path, add_a.dir_path, del_a.stem_lower):
        return False

    return True


class StranglerMigrationTracker:
    """Sliding temporal window tracker for multi-commit Strangler Fig migrations."""

    def __init__(
        self,
        max_commit_lag: int = 50,
        max_days_lag: float = 90.0,
        min_subtoken_score: float = 0.60,
        use_gpu: bool = False,
        repo_dir: Optional[Union[str, Path]] = None,
        embedding_model: Optional[str] = None,
    ):
        self.max_commit_lag = max_commit_lag
        self.max_days_lag = max_days_lag
        self.min_subtoken_score = min_subtoken_score
        self.use_gpu = use_gpu
        self.repo_dir = Path(repo_dir) if repo_dir else None
        self.embedding_model = embedding_model

        # Sliding window pools of active unpaired anchors
        self.active_added_anchors: List[StranglerAnchor] = []
        self.active_deleted_anchors: List[StranglerAnchor] = []
        self.add_matched_counts: Dict[str, int] = {}
        self.del_matched_counts: Dict[str, int] = {}
        self.all_matches: List[StranglerMatch] = []
        self.commit_counter: int = 0

    def create_anchor(
        self,
        file_path: str,
        language: str,
        loc: int,
        change_type: str,
        commit_hash: str,
        commit_date: str,
        file_sha: Optional[str] = None,
        contract_invariants: Optional[ContractInvariants] = None,
    ) -> StranglerAnchor:
        posix = PurePosixPath(file_path.replace("\\", "/"))
        raw_stem = posix.stem
        parts = [p.lower() for p in posix.parts]
        is_test = is_test_file_path(file_path, stem=raw_stem)
        role = get_architectural_role(raw_stem)
        is_sample = bool(SAMPLE_DIR_PATTERNS.intersection(parts))

        return StranglerAnchor(
            file_path=file_path,
            language=language,
            loc=loc,
            change_type=change_type,
            commit_hash=commit_hash,
            short_hash=commit_hash[:8] if commit_hash else "",
            commit_date=commit_date,
            commit_timestamp=parse_iso_timestamp(commit_date),
            commit_index=self.commit_counter,
            raw_stem=raw_stem,
            stem_lower=raw_stem.lower(),
            stem_norm=normalize_stem(raw_stem),
            subtokens=extract_subtokens(raw_stem),
            architectural_role=role,
            is_test=is_test,
            is_sample=is_sample,
            dir_path=str(posix.parent).lower(),
            parts=parts,
            file_sha=file_sha,
            contract_invariants=contract_invariants,
        )

    def evict_expired(self, current_timestamp: float) -> None:
        """Evict anchors exceeding commit lag or calendar days thresholds."""
        cutoff_idx = self.commit_counter - self.max_commit_lag

        def is_active(anchor: StranglerAnchor) -> bool:
            if anchor.commit_index < cutoff_idx:
                return False
            if current_timestamp > 0.0 and anchor.commit_timestamp > 0.0:
                elapsed_days = abs(current_timestamp - anchor.commit_timestamp) / 86400.0
                if elapsed_days > self.max_days_lag:
                    return False
            return True

        self.active_added_anchors = [a for a in self.active_added_anchors if is_active(a)]
        self.active_deleted_anchors = [a for a in self.active_deleted_anchors if is_active(a)]

    def _match_pair_score(self, del_a: StranglerAnchor, add_a: StranglerAnchor) -> Optional[Tuple[int, float, str]]:
        """Compute match tier, score, and match type between a deleted and added anchor."""
        if not are_strangler_eligible_pair(del_a, add_a):
            return None

        # Tier 1: Exact stem match
        if add_a.stem_lower == del_a.stem_lower:
            return (1, 1.0, "strangler_exact")

        # Tier 2: Normalized stem match (e.g. ClientFetcher.js -> client_fetcher.go)
        if add_a.stem_norm == del_a.stem_norm:
            return (2, 0.95, "strangler_normalized")

        # Tier 3: Subtoken morphological overlap (e.g. UserAuthManager -> auth_manager)
        del_ext = Path(del_a.file_path).suffix.lower()
        add_ext = Path(add_a.file_path).suffix.lower()
        is_header_swift = (del_ext in HEADER_EXTS and add_ext == ".swift") or (del_ext == ".swift" and add_ext in HEADER_EXTS)

        if not is_header_swift and del_a.subtokens and add_a.subtokens:
            if are_subtokens_domain_compatible(del_a.subtokens, add_a.subtokens, del_a.raw_stem, add_a.raw_stem):
                jaccard = calculate_subtoken_jaccard(del_a.subtokens, add_a.subtokens)
                overlap = calculate_subtoken_overlap(del_a.subtokens, add_a.subtokens)
                matches_cnt = count_matching_tokens(del_a.subtokens, add_a.subtokens)
                if matches_cnt >= 2 and (
                    jaccard >= self.min_subtoken_score
                    or (overlap >= 0.75 and jaccard >= 0.50 and add_a.dir_path == del_a.dir_path and abs(len(del_a.subtokens) - len(add_a.subtokens)) <= 1)
                ):
                    score = max(jaccard, overlap * 0.9)
                    return (3, score, "strangler_subtoken")

        # Tier 4: Contract Invariant Match (API routes, database tables, env vars, gRPC)
        if del_a.contract_invariants and add_a.contract_invariants:
            routes = del_a.contract_invariants.routes & add_a.contract_invariants.routes
            tables = del_a.contract_invariants.db_tables & add_a.contract_invariants.db_tables
            env_vars = del_a.contract_invariants.env_vars & add_a.contract_invariants.env_vars
            grpc = del_a.contract_invariants.grpc_services & add_a.contract_invariants.grpc_services

            is_valid = (
                len(routes) >= 2
                or (len(routes) >= 1 and (len(tables) >= 1 or len(env_vars) >= 1))
                or len(tables) >= 2
                or (len(grpc) >= 1 and (len(routes) >= 1 or len(tables) >= 1))
            )
            if is_valid:
                base_conf = 85.0
                route_bonus = min(8.0, max(0, len(routes) - 1) * 3.0)
                table_bonus = min(6.0, len(tables) * 2.0)
                env_bonus = min(4.0, len(env_vars) * 1.5)
                grpc_bonus = min(4.0, len(grpc) * 2.0)
                conf = min(98.0, base_conf + route_bonus + table_bonus + env_bonus + grpc_bonus)
                return (4, conf / 100.0, "strangler_contract")

        return None

    def process_commit(
        self,
        commit_hash: str,
        commit_date: str,
        added_files: Dict[str, Tuple[str, int]],
        deleted_files: Dict[str, Tuple[str, int]],
        file_shas: Optional[Dict[str, str]] = None,
        blob_contents: Optional[Dict[str, str]] = None,
    ) -> List[StranglerMatch]:
        """Process a commit against the active sliding window and return newly paired Strangler Fig migrations."""
        self.commit_counter += 1
        shas = file_shas or {}
        curr_ts = parse_iso_timestamp(commit_date)
        matches: List[StranglerMatch] = []

        # Create anchors for eligible programming files in this commit
        new_added_anchors: List[StranglerAnchor] = []
        for path, (lang, loc) in added_files.items():
            if is_programming_language(lang) and is_migration_eligible_language(lang):
                if is_ignored_source_path(path) or "bridging-header" in Path(path).name.lower():
                    continue
                sha = shas.get(path)
                inv = extract_contract_invariants(blob_contents.get(sha, "")) if blob_contents and sha and sha in blob_contents else None
                anchor = self.create_anchor(
                    file_path=path,
                    language=lang,
                    loc=loc,
                    change_type="added",
                    commit_hash=commit_hash,
                    commit_date=commit_date,
                    file_sha=sha,
                    contract_invariants=inv,
                )
                new_added_anchors.append(anchor)

        new_deleted_anchors: List[StranglerAnchor] = []
        for path, (lang, loc) in deleted_files.items():
            if is_programming_language(lang) and is_migration_eligible_language(lang):
                if is_ignored_source_path(path) or "bridging-header" in Path(path).name.lower():
                    continue
                sha = shas.get(path)
                inv = extract_contract_invariants(blob_contents.get(sha, "")) if blob_contents and sha and sha in blob_contents else None
                anchor = self.create_anchor(
                    file_path=path,
                    language=lang,
                    loc=loc,
                    change_type="deleted",
                    commit_hash=commit_hash,
                    commit_date=commit_date,
                    file_sha=sha,
                    contract_invariants=inv,
                )
                new_deleted_anchors.append(anchor)

        # 1. Match current deletions against previously seen additions (Chronological mode)
        for del_a in new_deleted_anchors:
            candidates: List[Tuple[int, int, float, StranglerAnchor, str]] = []
            for add_a in self.active_added_anchors:
                if add_a.commit_hash == del_a.commit_hash:
                    continue
                if curr_ts > 0.0 and add_a.commit_timestamp > 0.0 and curr_ts < add_a.commit_timestamp:
                    if (add_a.commit_timestamp - curr_ts) / 86400.0 > 7.0:
                        continue
                res = self._match_pair_score(del_a, add_a)
                if res:
                    tier, score, mtype = res
                    dir_penalty = 0 if add_a.dir_path == del_a.dir_path else 1
                    candidates.append((tier, dir_penalty, score, add_a, mtype))

            if candidates:
                # Prioritize: Tier (exact > norm > subtoken > contract), Dir match, highest score, lowest commit lag
                candidates.sort(key=lambda c: (c[0], c[1], -c[2], self.commit_counter - c[3].commit_index))
                _, _, score, best_add, mtype = candidates[0]

                commit_dist = abs(self.commit_counter - best_add.commit_index)
                elapsed_days = (
                    abs(curr_ts - best_add.commit_timestamp) / 86400.0
                    if curr_ts > 0.0 and best_add.commit_timestamp > 0.0
                    else 0.0
                )

                matched_invs = []
                if mtype == "strangler_contract" and del_a.contract_invariants and best_add.contract_invariants:
                    routes = del_a.contract_invariants.routes & best_add.contract_invariants.routes
                    tables = del_a.contract_invariants.db_tables & best_add.contract_invariants.db_tables
                    env_vars = del_a.contract_invariants.env_vars & best_add.contract_invariants.env_vars
                    grpc = del_a.contract_invariants.grpc_services & best_add.contract_invariants.grpc_services
                    matched_invs = (
                        [f"Route: {r}" for r in sorted(routes)]
                        + [f"Table: {t}" for t in sorted(tables)]
                        + [f"Env: {e}" for e in sorted(env_vars)]
                        + [f"gRPC: {g}" for g in sorted(grpc)]
                    )

                match = StranglerMatch(
                    source_file=del_a.file_path,
                    source_language=del_a.language,
                    target_file=best_add.file_path,
                    target_language=best_add.language,
                    source_loc=del_a.loc,
                    target_loc=best_add.loc,
                    match_type=mtype,
                    similarity_score=score,
                    commit_added=best_add.commit_hash,
                    commit_deleted=del_a.commit_hash,
                    commit_distance=commit_dist,
                    duration_days=elapsed_days,
                    architectural_role=del_a.architectural_role if del_a.architectural_role != "OTHER" else best_add.architectural_role,
                    is_test=del_a.is_test,
                    is_sample=del_a.is_sample,
                    matched_invariants=matched_invs,
                )
                self.add_matched_counts[best_add.file_path] = self.add_matched_counts.get(best_add.file_path, 0) + 1
                if self.add_matched_counts[best_add.file_path] > 1:
                    match.match_type = "strangler_consolidation"
                    for prev_m in matches + self.all_matches:
                        if prev_m.target_file == best_add.file_path and prev_m.match_type.startswith("strangler_"):
                            prev_m.match_type = "strangler_consolidation"

                matches.append(match)
                self.all_matches.append(match)
                is_header_del = Path(del_a.file_path).suffix.lower() in HEADER_EXTS
                is_exact = mtype in ("strangler_exact", "strangler_normalized")
                if (is_header_del or not is_exact) and self.add_matched_counts[best_add.file_path] < 8:
                    pass
                else:
                    if best_add in self.active_added_anchors:
                        self.active_added_anchors.remove(best_add)
            else:
                # Not matched with active additions, buffer for future additions if running reverse-chronological
                self.active_deleted_anchors.append(del_a)

        # 2. Match current additions against previously seen deletions (Reverse-chronological mode)
        for add_a in new_added_anchors:
            candidates = []
            for del_a in self.active_deleted_anchors:
                if del_a.commit_hash == add_a.commit_hash:
                    continue
                if curr_ts > 0.0 and del_a.commit_timestamp > 0.0 and del_a.commit_timestamp < curr_ts:
                    if (curr_ts - del_a.commit_timestamp) / 86400.0 > 7.0:
                        continue
                res = self._match_pair_score(del_a, add_a)
                if res:
                    tier, score, mtype = res
                    dir_penalty = 0 if add_a.dir_path == del_a.dir_path else 1
                    candidates.append((tier, dir_penalty, score, del_a, mtype))

            if candidates:
                candidates.sort(key=lambda c: (c[0], c[1], -c[2], self.commit_counter - c[3].commit_index))
                matched_dels = [candidates[0]]
                if len(candidates) > 1:
                    c0_ext = Path(candidates[0][3].file_path).suffix.lower()
                    c1_ext = Path(candidates[1][3].file_path).suffix.lower()
                    is_header_impl = (c0_ext in HEADER_EXTS and c1_ext in IMPL_EXTS) or (c0_ext in IMPL_EXTS and c1_ext in HEADER_EXTS)
                    if is_header_impl and candidates[0][3].stem_norm == candidates[1][3].stem_norm:
                        matched_dels.append(candidates[1])

                is_multi = len(matched_dels) > 1
                for tier, dir_pen, score, best_del, mtype in matched_dels:
                    self.del_matched_counts[best_del.file_path] = self.del_matched_counts.get(best_del.file_path, 0) + 1
                    if self.del_matched_counts[best_del.file_path] > 1:
                        final_mtype = "strangler_decomposition"
                        for prev_m in matches + self.all_matches:
                            if prev_m.source_file == best_del.file_path and prev_m.match_type.startswith("strangler_"):
                                prev_m.match_type = "strangler_decomposition"
                    elif is_multi:
                        final_mtype = "strangler_consolidation"
                    else:
                        final_mtype = mtype
                    commit_dist = abs(self.commit_counter - best_del.commit_index)
                    elapsed_days = (
                        abs(curr_ts - best_del.commit_timestamp) / 86400.0
                        if curr_ts > 0.0 and best_del.commit_timestamp > 0.0
                        else 0.0
                    )

                    matched_invs = []
                    if mtype == "strangler_contract" and best_del.contract_invariants and add_a.contract_invariants:
                        routes = best_del.contract_invariants.routes & add_a.contract_invariants.routes
                        tables = best_del.contract_invariants.db_tables & add_a.contract_invariants.db_tables
                        env_vars = best_del.contract_invariants.env_vars & add_a.contract_invariants.env_vars
                        grpc = best_del.contract_invariants.grpc_services & add_a.contract_invariants.grpc_services
                        matched_invs = (
                            [f"Route: {r}" for r in sorted(routes)]
                            + [f"Table: {t}" for t in sorted(tables)]
                            + [f"Env: {e}" for e in sorted(env_vars)]
                            + [f"gRPC: {g}" for g in sorted(grpc)]
                        )

                    match = StranglerMatch(
                        source_file=best_del.file_path,
                        source_language=best_del.language,
                        target_file=add_a.file_path,
                        target_language=add_a.language,
                        source_loc=best_del.loc,
                        target_loc=add_a.loc,
                        match_type=final_mtype,
                        similarity_score=score,
                        commit_added=add_a.commit_hash,
                        commit_deleted=best_del.commit_hash,
                        commit_distance=commit_dist,
                        duration_days=elapsed_days,
                        architectural_role=best_del.architectural_role if best_del.architectural_role != "OTHER" else add_a.architectural_role,
                        is_test=add_a.is_test,
                        is_sample=add_a.is_sample,
                        matched_invariants=matched_invs,
                    )
                    matches.append(match)
                    is_exact = mtype in ("strangler_exact", "strangler_normalized")
                    if not is_exact and self.del_matched_counts[best_del.file_path] < 8:
                        pass
                    else:
                        if best_del in self.active_deleted_anchors:
                            self.active_deleted_anchors.remove(best_del)
            else:
                self.active_added_anchors.append(add_a)

        # 3. Optional Pass 5: GPU/Neural Code Embeddings across remaining cross-commit anchors
        if self.use_gpu and self.repo_dir and (added_files or deleted_files) and self.active_deleted_anchors and self.active_added_anchors:
            del_pool = self.active_deleted_anchors[-20:]
            add_pool = self.active_added_anchors[-20:]
            neural_matches = self._match_neural_anchors(del_pool, add_pool, curr_ts)
            for nm in neural_matches:
                matches.append(nm)
                self.all_matches.append(nm)
                self.active_deleted_anchors = [a for a in self.active_deleted_anchors if a.file_path != nm.source_file]
                self.active_added_anchors = [a for a in self.active_added_anchors if a.file_path != nm.target_file]

        # Evict expired anchors
        self.evict_expired(curr_ts)

        return matches

    def _match_neural_anchors(self, del_anchors, add_anchors, curr_ts):
        """Neural embedding pass intentionally disabled in MigTrace (zero-GPU high-throughput mode)."""
        return []

    def flush_remaining(self, curr_ts: float = 0.0) -> List[StranglerMatch]:
        """Flush and evaluate any remaining buffered anchors at the end of history streaming."""
        if not self.use_gpu or not self.repo_dir or not self.active_deleted_anchors or not self.active_added_anchors:
            return []
        neural_matches = self._match_neural_anchors(self.active_deleted_anchors, self.active_added_anchors, curr_ts)
        for nm in neural_matches:
            self.active_deleted_anchors = [a for a in self.active_deleted_anchors if a.file_path != nm.source_file]
        return neural_matches

    def get_decomposition_bundles(self) -> List[DecompositionBundle]:
        """Aggregate multi-matched strangler migrations into DecompositionBundle objects."""
        bundles: List[DecompositionBundle] = []
        by_target: Dict[str, List[StranglerMatch]] = {}
        by_source: Dict[str, List[StranglerMatch]] = {}
        for m in self.all_matches:
            by_target.setdefault(m.target_file, []).append(m)
            by_source.setdefault(m.source_file, []).append(m)

        for tgt, m_list in by_target.items():
            if len(m_list) >= 2:
                bundles.append(
                    DecompositionBundle(
                        bundle_type="N_TO_1",
                        source_files=[m.source_file for m in m_list],
                        target_files=[tgt],
                        source_language=m_list[0].source_language,
                        target_language=m_list[0].target_language,
                        source_loc=sum(m.source_loc for m in m_list),
                        target_loc=m_list[0].target_loc,
                        confidence_score=round(sum(m.similarity_score for m in m_list) / len(m_list) * 100.0, 1),
                    )
                )

        for src, m_list in by_source.items():
            if len(m_list) >= 2:
                bundles.append(
                    DecompositionBundle(
                        bundle_type="1_TO_N",
                        source_files=[src],
                        target_files=[m.target_file for m in m_list],
                        source_language=m_list[0].source_language,
                        target_language=m_list[0].target_language,
                        source_loc=m_list[0].source_loc,
                        target_loc=sum(m.target_loc for m in m_list),
                        confidence_score=round(sum(m.similarity_score for m in m_list) / len(m_list) * 100.0, 1),
                    )
                )

        return bundles
