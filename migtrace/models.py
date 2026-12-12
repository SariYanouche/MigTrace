"""Data models for MigTrace migration detection, 3-level attribution, and stabilization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


class MigrationArchetype:
    """Canonical constants for empirical software migration archetypes."""
    DIRECT_REPLACEMENT = "Direct File Replacement"
    STRANGLER_FIG = "Strangler Fig (Multi-Commit)"
    ONE_TO_N_DECOMPOSITION = "1-to-N Decomposition"
    N_TO_ONE_CONSOLIDATION = "N-to-1 Consolidation"
    INCREMENTAL_MIGRATION = "Incremental Migration"
    INVERSE_CHURN = "Inverse Churn Refactoring"
    COMPLETED_MIGRATION = "Completed Migration"
    ADDITIVE_ADOPTION = "Additive Adoption"
    HETEROGENEOUS_INTEROP = "Heterogeneous Interop"
    POLYGLOT_COEXISTENCE = "Polyglot Co-existence"
    AWAITING_ANALYSIS = "Awaiting Analysis"


@dataclass
class LanguageStat:
    name: str
    category: str
    color: str
    file_count: int = 0
    total_lines: int = 0
    code_lines: int = 0
    comment_lines: int = 0
    blank_lines: int = 0
    file_percentage: float = 0.0
    code_percentage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CommitPoint:
    """Repository language state at an equidistant historical checkpoint."""
    commit_hash: str
    short_hash: str
    commit_date: str
    author_name: str
    author_email: str
    message: str
    percentile: float
    step_index: int
    total_files: int = 0
    total_lines: int = 0
    total_code_lines: int = 0
    total_comment_lines: int = 0
    total_blank_lines: int = 0
    language_loc: Dict[str, int] = field(default_factory=dict)
    language_files: Dict[str, int] = field(default_factory=dict)
    language_share: Dict[str, float] = field(default_factory=dict)
    languages: Dict[str, LanguageStat] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["languages"] = {k: v.to_dict() for k, v in self.languages.items()}
        return d


@dataclass
class FileReplacementPair:
    """Verified source -> target file replacement pair (direct or Strangler Fig)."""
    source_file: str
    target_file: str
    source_language: str
    target_language: str
    source_loc: int = 0
    target_loc: int = 0
    match_type: str = "same_basename"
    similarity_score: float = 1.0
    is_test: bool = False
    is_sample: bool = False
    commit_added: str = ""
    commit_deleted: str = ""
    strangler_commit_lag: int = 0
    strangler_days_lag: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DecompositionBundle:
    """1-to-N decomposition or N-to-1 consolidation bundle across languages."""
    bundle_type: str  # "1_TO_N" or "N_TO_1"
    source_files: List[str]
    target_files: List[str]
    source_language: str
    target_language: str
    total_source_loc: int = 0
    total_target_loc: int = 0
    similarity_score: float = 0.0
    match_type: str = "bundle"
    commit_span: int = 0
    days_span: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CommitAttribution:
    """Level-1 per-commit attribution evidence."""
    commit_actor_label: str = "human_unattributed"  # explicit_agent_author | explicit_agent_trailer | explicit_j2k_tool | human_unattributed
    detected_agents: List[str] = field(default_factory=list)
    detected_tools: List[str] = field(default_factory=list)
    evidence_sources: List[str] = field(default_factory=list)  # author | committer | trailer | body | subject
    has_agent_config_at_sha: bool = False
    agent_config_files: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MigrationCandidate:
    """A single commit exhibiting cross-language migration evidence (full metadata + attribution)."""
    commit_hash: str
    short_hash: str
    parent_hashes: List[str]
    commit_date: str
    author_name: str
    author_email: str
    committer_name: str
    committer_email: str
    subject: str
    body: str
    trailers: Dict[str, List[str]] = field(default_factory=dict)
    source_language: str = ""
    target_language: str = ""
    source_deleted_loc: int = 0
    target_added_loc: int = 0
    classification: str = "Co-Change"
    confidence: float = 50.0
    replacement_pairs: List[FileReplacementPair] = field(default_factory=list)
    decomposition_bundles: List[DecompositionBundle] = field(default_factory=list)
    file_changes: List[Dict[str, Any]] = field(default_factory=list)
    includes_tests: bool = False
    is_merge_commit: bool = False
    files_migrated: int = 0
    has_migration_intent: bool = False
    attribution: CommitAttribution = field(default_factory=CommitAttribution)

    # Compatibility alias for evolution.py macro trajectory checks
    @property
    def message(self) -> str:
        return f"{self.subject}\n{self.body}".strip() if self.body else self.subject

    def to_dict(self) -> Dict[str, Any]:
        return {
            "commit_hash": self.commit_hash,
            "short_hash": self.short_hash,
            "parent_hashes": self.parent_hashes,
            "commit_date": self.commit_date,
            "author_name": self.author_name,
            "author_email": self.author_email,
            "committer_name": self.committer_name,
            "committer_email": self.committer_email,
            "subject": self.subject,
            "body": self.body,
            "trailers": self.trailers,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "source_deleted_loc": self.source_deleted_loc,
            "target_added_loc": self.target_added_loc,
            "classification": self.classification,
            "confidence": self.confidence,
            "replacement_pairs": [p.to_dict() for p in self.replacement_pairs],
            "decomposition_bundles": [b.to_dict() for b in self.decomposition_bundles],
            "file_changes": self.file_changes,
            "includes_tests": self.includes_tests,
            "is_merge_commit": self.is_merge_commit,
            "files_migrated": self.files_migrated or len(self.replacement_pairs),
            "has_migration_intent": self.has_migration_intent,
            "attribution": self.attribution.to_dict(),
        }


@dataclass
class StabilizationCommit:
    """Post-migration follow-up commit touching a migrated target file (+30d / +60d)."""
    repo_name: str
    target_file: str
    migrated_at_commit: str
    migrated_at_date: str
    commit_hash: str
    commit_date: str
    days_after_migration: float
    author_name: str
    author_email: str
    subject: str
    body: str
    lines_added: int = 0
    lines_deleted: int = 0
    is_revert: bool = False
    reintroduces_source_lang: bool = False
    actor_label: str = "human_unattributed"
    detected_agents: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EvolutionReport:
    """Full analyzed migration report for one repository."""
    repo_name: str
    repo_url: str
    timestamp: str
    start_ref: str
    end_ref: str
    repo_head_date: str
    total_commits_in_range: int
    baseline_commits_per_30d: float
    checkpoints: List[CommitPoint] = field(default_factory=list)
    all_languages: List[str] = field(default_factory=list)
    primary_migration_pair: Optional[Dict[str, Any]] = None
    migration_candidates: List[MigrationCandidate] = field(default_factory=list)
    stabilization_commits: List[StabilizationCommit] = field(default_factory=list)
    episode_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "repo_name": self.repo_name,
            "repo_url": self.repo_url,
            "timestamp": self.timestamp,
            "start_ref": self.start_ref,
            "end_ref": self.end_ref,
            "repo_head_date": self.repo_head_date,
            "total_commits_in_range": self.total_commits_in_range,
            "baseline_commits_per_30d": self.baseline_commits_per_30d,
            "checkpoints": [cp.to_dict() for cp in self.checkpoints],
            "all_languages": self.all_languages,
            "primary_migration_pair": self.primary_migration_pair,
            "migration_candidates": [c.to_dict() for c in self.migration_candidates],
            "stabilization_commits": [s.to_dict() for s in self.stabilization_commits],
            "episode_summary": self.episode_summary,
        }
