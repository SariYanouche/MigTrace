"""3-Level Attribution Engine: Commit -> Pull Request -> Migration Episode.

Combines:
  - Robbes et al. (ACM TOSEM, Nov 2026) 63-coding-agent catalog (authors, trailers,
    bodies, branches, PR labels, and point-in-time repo config files).
  - Deterministic migration tool detectors (JetBrains J2K, ts-migrate, C2Rust, Swiftify).
  - Multi-commit PR collaboration pattern classifier (handling mixed agent + human commits).
  - Episode-level 5-bucket cohort assignment with Pre-LLM human baseline control.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from migtrace.models import CommitAttribution, MigrationCandidate

# Canonical cutoff dates & cohort floors for quasi-experimental cohort separation
PRE_LLM_CUTOFF = "2022-10-31"
AGENT_MIN_DATE = "2023-01-01"
AGENTIC_ERA_START = "2025-01-01"
AGENT_DOMINANT_SHARE = 0.80
AGENT_COLLAB_MIN_SHARE = 0.20
J2K_MIN_SHARE = 0.20

# GitHub Copilot Code Review bot (175728472) leaves PR review suggestions that humans apply via
# "Apply suggestion from @Copilot" — distinct from Copilot Coding/SWE Agent (198982749) and
# Copilot CLI/App (223556219). Exclude review-bot co-author lines from coding-agent attribution.
COPILOT_REVIEW_BOT_REGEX = re.compile(
    r"175728472\+copilot@users\.noreply\.github\.com",
    re.IGNORECASE,
)
COPILOT_REVIEW_SUGGESTION_REGEX = re.compile(
    r"apply\s+suggestion\s+from\s+@?copilot\b",
    re.IGNORECASE,
)
COPILOT_CODING_ID_REGEX = re.compile(
    r"(198982749\+copilot|223556219\+copilot|copilot[-_ ]?swe[-_ ]?agent|copilot\s+app)",
    re.IGNORECASE,
)

# --- Level 1A: Coding Agent Catalog (derived from Robbes et al., TOSEM 2026 Table A1) ---

AGENT_AUTHOR_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Claude Code", re.compile(r"anthropic\.com|\bclaude[-_ ]code\b|\bclaude\[bot\]|^claude\s*<", re.IGNORECASE)),
    ("Copilot SWE", re.compile(r"copilot[-_ ]?swe[-_ ]?agent|github[-_ ]?copilot|\bcopilot\[bot\]|\bcopilot@", re.IGNORECASE)),
    ("Codex", re.compile(r"\bcodex\b|openai[-_ ]?codex|codex@openai\.com", re.IGNORECASE)),
    ("Cursor", re.compile(r"\bcursor(agent)?\b|cursor\.sh|cursor\.com", re.IGNORECASE)),
    ("Devin", re.compile(r"\bdevin([-_ ]ai)?\b|cognition\.ai", re.IGNORECASE)),
    ("JetBrains Junie", re.compile(r"\bjunie\b|jetbrains[-_ ]?junie", re.IGNORECASE)),
    ("Aider", re.compile(r"\baider\b|aider\.chat", re.IGNORECASE)),
    ("Cline", re.compile(r"\bcline\b|cline\.bot", re.IGNORECASE)),
    ("OpenCode", re.compile(r"\bopencode\b|opencode\.ai|opencode\.site", re.IGNORECASE)),
    ("OpenHands", re.compile(r"\bopenhands\b|all-hands\.dev", re.IGNORECASE)),
    ("Gemini CLI", re.compile(r"\bgemini[-_ ]?(cli|code[-_ ]?assist)\b", re.IGNORECASE)),
    ("Jules", re.compile(r"\bgoogle[-_ ]?labs[-_ ]?jules\b|\bjules\[bot\]", re.IGNORECASE)),
    ("Windsurf", re.compile(r"\bwindsurf\b|codeium", re.IGNORECASE)),
    ("Roo Code", re.compile(r"\broo[-_ ]?code\b", re.IGNORECASE)),
    ("Kilo Code", re.compile(r"\bkilo[-_ ]?code\b", re.IGNORECASE)),
    ("Kiro", re.compile(r"\bkiro\[bot\]|\bkiro\.dev", re.IGNORECASE)),
    ("Amazon Q", re.compile(r"\bamazon[-_ ]?q\b", re.IGNORECASE)),
    ("CodeRabbit", re.compile(r"\bcoderabbit\b", re.IGNORECASE)),
    ("Qodo", re.compile(r"\bqodo\b|codiumai", re.IGNORECASE)),
    ("Sweep", re.compile(r"\bsweep\[bot\]|sweep[-_ ]ai", re.IGNORECASE)),
    ("Factory Droid", re.compile(r"\bfactory[-_ ]?droid\b|droid@factory\.ai", re.IGNORECASE)),
    ("Amp", re.compile(r"\bampcode\b|amp@sourcegraph\.com", re.IGNORECASE)),
    ("Augment Code", re.compile(r"\baugment[-_ ]?code\b|augmentcode\.com", re.IGNORECASE)),
    ("Goose", re.compile(r"\bblock[-_ ]?goose\b|goose@block\.xyz", re.IGNORECASE)),
    ("Gru", re.compile(r"\bgru[-_ ]?agent\b|gru\.ai", re.IGNORECASE)),
    ("Atlassian Rovodev", re.compile(r"\brovo[-_ ]?dev\b", re.IGNORECASE)),
    ("Sentry Seer", re.compile(r"\bsentry[-_ ]?seer\b", re.IGNORECASE)),
    ("Sourcery", re.compile(r"\bsourcery[-_ ]?ai\b|sourcery\[bot\]", re.IGNORECASE)),
    ("Mistral Vibe", re.compile(r"\bmistral[-_ ]?vibe\b", re.IGNORECASE)),
    ("Qwen Coder", re.compile(r"\bqwen[-_ ]?coder?\b", re.IGNORECASE)),
    ("Trae", re.compile(r"\btrae\.ai\b", re.IGNORECASE)),
    ("Plandex", re.compile(r"\bplandex\b", re.IGNORECASE)),
    ("Continue", re.compile(r"\bcontinue\.dev\b", re.IGNORECASE)),
]

# Explicit body / footer disclosure patterns (avoids false positives on casual mentions)
AGENT_BODY_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Claude Code", re.compile(
        r"(generated\s+(with|by)\s+\[?claude(\s+code)?\]?|claude\.com/claude-code|claude\.ai/code"
        r"|co-authored-by:[^\n]*(claude|anthropic\.com))",
        re.IGNORECASE,
    )),
    ("Copilot SWE", re.compile(
        r"(co-authored-by:[^\n]*copilot|generated\s+(with|by)\s+(github\s+)?copilot"
        r"|copilot[-_ ]swe[-_ ]agent)",
        re.IGNORECASE,
    )),
    ("Codex", re.compile(
        r"(co-authored-by:[^\n]*codex|generated\s+(with|by)\s+(openai\s+)?codex\b"
        r"|migrated\s+(with|using|by)\s+(openai\s+)?codex\b)",
        re.IGNORECASE,
    )),
    ("Cursor", re.compile(
        r"(co-authored-by:[^\n]*cursor|generated\s+(with|by)\s+cursor(\s+agent)?\b"
        r"|migrated\s+(with|using|by)\s+cursor\b)",
        re.IGNORECASE,
    )),
    ("JetBrains Junie", re.compile(
        r"(co-authored-by:[^\n]*junie|generated\s+(with|by)\s+(jetbrains\s+)?junie\b"
        r"|migrated\s+(with|using|by)\s+(jetbrains\s+)?junie\b)",
        re.IGNORECASE,
    )),
    ("Devin", re.compile(
        r"(co-authored-by:[^\n]*devin|generated\s+(with|by)\s+devin\b|devin\.ai/sessions)",
        re.IGNORECASE,
    )),
    ("Aider", re.compile(
        r"(co-authored-by:[^\n]*aider|generated\s+(with|by)\s+aider\b)",
        re.IGNORECASE,
    )),
    ("Cline", re.compile(
        r"(co-authored-by:[^\n]*cline|generated\s+(with|by)\s+cline\b)",
        re.IGNORECASE,
    )),
    ("OpenCode", re.compile(
        r"(co-authored-by:[^\n]*opencode|generated\s+(with|by)\s+opencode\b)",
        re.IGNORECASE,
    )),
    ("OpenHands", re.compile(
        r"(co-authored-by:[^\n]*openhands|generated\s+(with|by)\s+openhands\b)",
        re.IGNORECASE,
    )),
    ("Gemini CLI", re.compile(
        r"(co-authored-by:[^\n]*gemini|generated\s+(with|by)\s+gemini(\s+cli|\s+code)?\b)",
        re.IGNORECASE,
    )),
    ("Jules", re.compile(
        r"(co-authored-by:[^\n]*jules|generated\s+(with|by)\s+jules\b)",
        re.IGNORECASE,
    )),
    ("Windsurf", re.compile(
        r"(co-authored-by:[^\n]*windsurf|generated\s+(with|by)\s+windsurf\b)",
        re.IGNORECASE,
    )),
    ("Roo Code", re.compile(
        r"(co-authored-by:[^\n]*roo[-_ ]?code|generated\s+(with|by)\s+roo[-_ ]?code\b)",
        re.IGNORECASE,
    )),
    ("Generic Coding Agent", re.compile(
        r"(co-authored-by:[^\n]*(ai[-_ ]?agent|coding[-_ ]?agent)|generated\s+with\s+\[?ai\s+agent\]?)",
        re.IGNORECASE,
    )),
]

# Branch prefixes & PR labels for Level 2 PR enrichment
AGENT_BRANCH_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Copilot SWE", re.compile(r"^copilot/", re.IGNORECASE)),
    ("Claude Code", re.compile(r"^claude/", re.IGNORECASE)),
    ("Codex", re.compile(r"^codex/", re.IGNORECASE)),
    ("Devin", re.compile(r"^devin/", re.IGNORECASE)),
    ("Cursor", re.compile(r"^cursor/", re.IGNORECASE)),
    ("Jules", re.compile(r"^jules/", re.IGNORECASE)),
    ("JetBrains Junie", re.compile(r"^junie/", re.IGNORECASE)),
    ("Aider", re.compile(r"^aider/", re.IGNORECASE)),
    ("OpenHands", re.compile(r"^openhands/", re.IGNORECASE)),
    ("Cline", re.compile(r"^cline/", re.IGNORECASE)),
    ("Sweep", re.compile(r"^sweep/", re.IGNORECASE)),
]

AGENT_LABEL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("Claude Code", re.compile(r"^(claude|claude-code)$", re.IGNORECASE)),
    ("Copilot SWE", re.compile(r"^(copilot|copilot-swe-agent)$", re.IGNORECASE)),
    ("Codex", re.compile(r"^codex$", re.IGNORECASE)),
    ("Devin", re.compile(r"^devin$", re.IGNORECASE)),
    ("Cursor", re.compile(r"^cursor$", re.IGNORECASE)),
    ("JetBrains Junie", re.compile(r"^junie$", re.IGNORECASE)),
    ("Jules", re.compile(r"^jules$", re.IGNORECASE)),
    ("Generic Coding Agent", re.compile(r"^(ai-generated|agentic|coding-agent)$", re.IGNORECASE)),
]

# Point-in-time repo config files (Tier-2 context ONLY, checked via git ls-tree at commit SHA)
AGENT_CONFIG_EXACT: Set[str] = {
    "claude.md",
    "agents.md",
    "gemini.md",
    ".cursorrules",
    ".clinerules",
    ".windsurfrules",
    ".roorules",
    ".kilorules",
    ".aider.conf.yml",
    ".aiderignore",
    ".github/copilot-instructions.md",
    ".junie/guidelines.md",
    "codex.md",
    "opencode.json",
}

AGENT_CONFIG_PREFIXES: Tuple[str, ...] = (
    ".claude/",
    ".cursor/rules/",
    ".junie/",
    ".clinerules/",
    ".windsurf/rules/",
    ".github/instructions/",
    ".kiro/",
    ".trae/",
    ".augment/",
    ".codex/",
    ".goose/",
    ".roo/",
)

# --- Level 1B: Deterministic Migration Tool Catalog ---

DETERMINISTIC_TOOL_PATTERNS: List[Tuple[str, re.Pattern[str]]] = [
    ("JetBrains_J2K", re.compile(
        r"(\bj2k\b"
        r"|convert\s+java\s+file\s+to\s+kotlin\s+file"
        r"|java[- ]to[- ]kotlin\s+(converter|tool|plugin|extension)"
        r"|(intellij|android\s+studio|ide)\s+kotlin\s+converter"
        r"|\bkotlin\s+converter\b"
        r"|auto[- ]?convert(?:ed|ing|s)?\s+(?:[\w.`'/-]+\s+){0,4}(?:from\s+java|java\s+to\s+kotlin|to\s+kotlin|by\s+(?:intellij|android\s+studio|ide|j2k))"
        r"|automatica?l?ly?\s+conver(?:t|ted|ting|sion)\s+(?:[\w.`'/-]+\s+){0,4}(?:from\s+java|java\s+to\s+kotlin|to\s+kotlin)"
        r"|automatic(?:ally)?\s+java\s*(?:to|->|→)\s*kotlin"
        r"|ctrl[\s+\-]*alt[\s+\-]*shift[\s+\-]*k\b"
        r"|(?:cmd|command)[\s+\-]*(?:opt|option|alt)[\s+\-]*shift[\s+\-]*k\b"
        r"|ide\s+(?:auto[- ]?)?conver(?:t|ted|sion|ter)"
        r"|intellij(?:\s+idea)?\s+(?:auto[- ]?)?convert(?:ed|er|ing)?"
        r"|android\s+studio\s+(?:auto[- ]?)?convert(?:ed|er|ing)?"
        r"|converted\s+(?:[\w.`'/-]+\s+){0,4}(?:automatically\s+)?(?:(?:from\s+java\s+)?to\s+kotlin\s+)?(?:using|via|with|by)\s+(?:the\s+)?(?:intellij(?:\s+idea)?|android\s+studio|ide|j2k))",
        re.IGNORECASE,
    )),
    ("TS_Migrate", re.compile(
        r"(\bts-migrate\b|\bflow-to-ts\b|\bjscodeshift\b|\btsfixme\b)",
        re.IGNORECASE,
    )),
    ("C2Rust", re.compile(
        r"(\bc2rust\b|\bcorrode\b|\blaertes\b)",
        re.IGNORECASE,
    )),
    ("Swiftify", re.compile(
        r"\bswiftify\b",
        re.IGNORECASE,
    )),
]

_TOOL_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:not|no|never|without|instead\s+of|rather\s+than|avoid(?:ing)?|don't\s+use|did\s+not\s+use|didn't\s+use)"
    r"(?:\s+(?:using|via|with|by|the))?\s*$",
    re.IGNORECASE,
)
_J2K_AI_SKILL_CONTEXT_RE = re.compile(
    r"\b(?:java\s+to\s+kotlin\s+migration\s+skill|j2k\s+(?:migration\s+)?skill|claude\s+skill|agent\s+skill)\b",
    re.IGNORECASE,
)


def _match_deterministic_tool(text: str, rx: re.Pattern[str], tool_name: str) -> Optional[re.Match[str]]:
    """Match a deterministic tool pattern while rejecting explicit negations and AI-skill false positives."""
    if not text:
        return None
    if tool_name == "JetBrains_J2K" and _J2K_AI_SKILL_CONTEXT_RE.search(text):
        return None
    for m in rx.finditer(text):
        pre = text[max(0, m.start() - 40) : m.start()]
        if _TOOL_NEGATION_PREFIX_RE.search(pre):
            continue
        return m
    return None

# Exclude non-coding infrastructure bots so Dependabot/Renovate never masquerade as coding agents
INFRA_BOT_REGEX = re.compile(
    r"(dependabot|renovate|github-actions|mergify|pre-commit-ci|greenkeeper|snyk-bot|codecov|release-please|semantic-release)",
    re.IGNORECASE,
)


def parse_git_trailers(body: str) -> Dict[str, List[str]]:
    """Extract RFC822-style Git trailers (e.g., Co-Authored-By, Signed-off-by) from commit body."""
    trailers: Dict[str, List[str]] = {}
    if not body:
        return trailers
    for raw_line in body.splitlines():
        line = raw_line.strip()
        m = re.match(r"^([A-Za-z][A-Za-z0-9-]{2,40}):\s+(.+)$", line)
        if m:
            key = m.group(1).strip()
            val = m.group(2).strip()
            if key.lower() in {
                "co-authored-by",
                "signed-off-by",
                "generated-by",
                "assisted-by",
                "reviewed-by",
                "acked-by",
                "tested-by",
                "change-id",
            }:
                trailers.setdefault(key, []).append(val)
    return trailers


def classify_commit(
    author_name: str,
    author_email: str,
    committer_name: str = "",
    committer_email: str = "",
    subject: str = "",
    body: str = "",
    trailers: Optional[Dict[str, List[str]]] = None,
    commit_date: str = "",
) -> CommitAttribution:
    """Level-1 attribution for a single commit using full metadata, trailers, and body."""
    detected_agents: List[str] = []
    detected_tools: List[str] = []
    evidence_sources: List[str] = []

    author_str = f"{author_name} <{author_email}>"
    committer_str = f"{committer_name} <{committer_email}>"
    full_text = f"{subject}\n{body}".strip()
    dt10 = (commit_date or "")[:10]
    allow_ai_agent = not (len(dt10) == 10 and dt10 < AGENT_MIN_DATE)

    if trailers is None:
        trailers = parse_git_trailers(body)

    if allow_ai_agent:
        # 1. Check author & committer identity (skip infra bots & Copilot Code Review bot 175728472)
        if not INFRA_BOT_REGEX.search(author_str) and not COPILOT_REVIEW_BOT_REGEX.search(author_str):
            for agent_name, rx in AGENT_AUTHOR_PATTERNS:
                if rx.search(author_str):
                    if agent_name not in detected_agents:
                        detected_agents.append(agent_name)
                    if "author" not in evidence_sources:
                        evidence_sources.append("author")

        if committer_str.strip() and not INFRA_BOT_REGEX.search(committer_str) and not COPILOT_REVIEW_BOT_REGEX.search(committer_str):
            # Ignore GitHub's standard web-flow committer for merge commits
            if "noreply@github.com" not in committer_email.lower() or "copilot" in committer_str.lower():
                for agent_name, rx in AGENT_AUTHOR_PATTERNS:
                    if rx.search(committer_str):
                        if agent_name not in detected_agents:
                            detected_agents.append(agent_name)
                        if "committer" not in evidence_sources:
                            evidence_sources.append("committer")

        # 2. Check Git trailers (Co-Authored-By, Assisted-by, Generated-by), excluding Copilot Review bot
        trailer_values = []
        for k, vals in trailers.items():
            if k.lower() in {"co-authored-by", "assisted-by", "generated-by"}:
                for v in vals:
                    if not COPILOT_REVIEW_BOT_REGEX.search(v):
                        trailer_values.append(v)
        trailer_blob = "\n".join(trailer_values)
        if trailer_blob:
            for agent_name, rx in AGENT_AUTHOR_PATTERNS:
                if rx.search(trailer_blob):
                    if agent_name not in detected_agents:
                        detected_agents.append(agent_name)
                    if "trailer" not in evidence_sources:
                        evidence_sources.append("trailer")

        # 3. Check explicit disclosure phrases in subject + body (strip Copilot review-bot lines first)
        filtered_body_lines = [
            ln for ln in full_text.splitlines()
            if not COPILOT_REVIEW_BOT_REGEX.search(ln)
        ]
        filtered_text = "\n".join(filtered_body_lines)
        is_only_copilot_review_suggestion = (
            bool(COPILOT_REVIEW_SUGGESTION_REGEX.search(full_text))
            and not bool(COPILOT_CODING_ID_REGEX.search(f"{author_str}\n{committer_str}\n{full_text}"))
        )
        for agent_name, rx in AGENT_BODY_PATTERNS:
            if agent_name == "Copilot SWE" and is_only_copilot_review_suggestion:
                continue
            if rx.search(filtered_text):
                if agent_name not in detected_agents:
                    detected_agents.append(agent_name)
                src = "trailer" if "co-authored-by:" in filtered_text.lower() and "trailer" not in evidence_sources else "body"
                if src not in evidence_sources:
                    evidence_sources.append(src)

    # 4. Check deterministic migration tools (e.g., JetBrains J2K) with negation & AI-skill guards
    for tool_name, rx in DETERMINISTIC_TOOL_PATTERNS:
        if _match_deterministic_tool(full_text, rx, tool_name):
            if tool_name not in detected_tools:
                detected_tools.append(tool_name)
            if "tool_message" not in evidence_sources:
                evidence_sources.append("tool_message")

    # Determine primary Level-1 commit actor label
    if "author" in evidence_sources or "committer" in evidence_sources:
        actor_label = "explicit_agent_author"
    elif detected_agents:
        actor_label = "explicit_agent_trailer"
    elif detected_tools:
        actor_label = "explicit_j2k_tool" if "JetBrains_J2K" in detected_tools else "explicit_det_tool"
    else:
        actor_label = "human_unattributed"

    return CommitAttribution(
        commit_actor_label=actor_label,
        detected_agents=detected_agents,
        detected_tools=detected_tools,
        evidence_sources=evidence_sources,
    )


def check_agent_config_at_commit(repo_dir: Path, commit_sha: str) -> Tuple[bool, List[str]]:
    """Point-in-time check: did coding-agent config files exist in the Git tree AT commit_sha?"""
    if not commit_sha:
        return False, []
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        res = subprocess.run(
            ["git", "--no-pager", "-C", str(repo_dir), "ls-tree", "-r", "--name-only", commit_sha],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            env=env,
        )
        if res.returncode != 0:
            return False, []
        found: List[str] = []
        for raw in res.stdout.splitlines():
            rel = raw.strip().replace("\\", "/")
            low = rel.lower()
            if low in AGENT_CONFIG_EXACT or low.startswith(AGENT_CONFIG_PREFIXES):
                found.append(rel)
                if len(found) >= 20:
                    break
        return bool(found), found
    except Exception:
        return False, []


def classify_pr_collaboration(
    head_ref: str,
    labels: List[str],
    pr_title: str,
    pr_body: str,
    pr_commits: List[Dict[str, Any]],
    pr_author: str = "",
) -> Dict[str, Any]:
    """Level-2 PR attribution: combines branch, labels, PR text, and ordered intra-PR commits."""
    pr_agents: List[str] = []
    pr_evidence: List[str] = []
    evidence_snippets: List[str] = []

    if pr_author and not INFRA_BOT_REGEX.search(pr_author) and not COPILOT_REVIEW_BOT_REGEX.search(pr_author):
        for agent_name, rx in AGENT_AUTHOR_PATTERNS:
            if rx.search(pr_author):
                if agent_name not in pr_agents:
                    pr_agents.append(agent_name)
                if "pr_author" not in pr_evidence:
                    pr_evidence.append("pr_author")
                evidence_snippets.append(f"pr_author:{pr_author}")

    for agent_name, rx in AGENT_BRANCH_PATTERNS:
        if head_ref and rx.search(head_ref):
            if agent_name not in pr_agents:
                pr_agents.append(agent_name)
            if "branch" not in pr_evidence:
                pr_evidence.append("branch")
            evidence_snippets.append(f"branch:{head_ref}")

    for lbl in labels or []:
        for agent_name, rx in AGENT_LABEL_PATTERNS:
            if rx.search(lbl.strip()):
                if agent_name not in pr_agents:
                    pr_agents.append(agent_name)
                if "label" not in pr_evidence:
                    pr_evidence.append("label")
                evidence_snippets.append(f"label:{lbl.strip()}")

    pr_text = f"{pr_title or ''}\n{pr_body or ''}"
    filtered_pr_text = "\n".join(
        ln for ln in pr_text.splitlines() if not COPILOT_REVIEW_BOT_REGEX.search(ln)
    )
    for agent_name, rx in AGENT_BODY_PATTERNS:
        m = rx.search(filtered_pr_text)
        if m:
            if agent_name not in pr_agents:
                pr_agents.append(agent_name)
            if "pr_body" not in pr_evidence:
                pr_evidence.append("pr_body")
            s_i = max(0, m.start() - 30)
            e_i = min(len(filtered_pr_text), m.end() + 50)
            evidence_snippets.append("pr_text:" + " ".join(filtered_pr_text[s_i:e_i].split()))

    pr_tools: List[str] = []
    for tool_name, rx in DETERMINISTIC_TOOL_PATTERNS:
        m = _match_deterministic_tool(pr_text, rx, tool_name)
        if m:
            if tool_name not in pr_tools:
                pr_tools.append(tool_name)
            s_i = max(0, m.start() - 25)
            e_i = min(len(pr_text), m.end() + 45)
            evidence_snippets.append("pr_tool:" + " ".join(pr_text[s_i:e_i].split()))

    # Analyze ordered intra-PR commit sequence
    seq: List[str] = []
    agent_commits = 0
    j2k_commits = 0
    human_commits = 0
    for c in pr_commits:
        attr = classify_commit(
            author_name=c.get("author_name", ""),
            author_email=c.get("author_email", ""),
            committer_name=c.get("committer_name", ""),
            committer_email=c.get("committer_email", ""),
            subject=c.get("subject", ""),
            body=c.get("body", ""),
            commit_date=c.get("commit_date", ""),
        )
        for a in attr.detected_agents:
            if a not in pr_agents:
                pr_agents.append(a)
        for t in attr.detected_tools:
            if t not in pr_tools:
                pr_tools.append(t)

        if attr.commit_actor_label in ("explicit_agent_author", "explicit_agent_trailer"):
            seq.append("agent")
            agent_commits += 1
            if len(evidence_snippets) < 6:
                evidence_snippets.append(f"pr_commit({','.join(attr.detected_agents)}):{(c.get('subject') or '')[:80]}")
        elif attr.commit_actor_label in ("explicit_j2k_tool", "explicit_det_tool"):
            seq.append("tool")
            j2k_commits += 1
            if len(evidence_snippets) < 6:
                evidence_snippets.append(f"pr_j2k:{(c.get('subject') or '')[:80]}")
        else:
            seq.append("human")
            human_commits += 1

    # Determine PR collaboration pattern
    has_pr_level_agent = bool(pr_evidence)
    if agent_commits > 0 and human_commits == 0:
        pattern = "agent_only"
    elif agent_commits > 0 and human_commits > 0:
        # Check if all agent commits precede trailing human fix commits
        last_agent = max(i for i, s in enumerate(seq) if s == "agent")
        first_human = min(i for i, s in enumerate(seq) if s == "human")
        if first_human > last_agent:
            pattern = "agent_then_human"
        else:
            pattern = "human_agent_interleaved"
    elif has_pr_level_agent:
        # PR branch/label/body explicitly credits an agent even if individual commit trailers were stripped
        pattern = "agent_only" if len(seq) <= 1 else "agent_pr_unattributed_commits"
    elif j2k_commits > 0 or pr_tools:
        pattern = "j2k_only" if human_commits == 0 else "j2k_then_human"
    else:
        pattern = "human_only"

    return {
        "pr_actor_pattern": pattern,
        "pr_detected_agents": pr_agents,
        "pr_detected_tools": pr_tools,
        "pr_evidence_sources": pr_evidence,
        "pr_evidence_snippet": " | ".join(evidence_snippets[:6])[:500],
        "commit_sequence": seq,
        "agent_commits": agent_commits,
        "j2k_commits": j2k_commits,
        "human_commits": human_commits,
        "total_commits": len(seq),
    }


def assign_episode_cohort(
    candidates: List[MigrationCandidate],
    pr_records: Optional[List[Dict[str, Any]]] = None,
    commit_to_pr: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Level-3 episode aggregation: compute agent/tool shares and assign hardened cohort label.

    Cohorts:
      - agent_dominant        : >=80% agent share (commits, pairs, or LOC)
      - human_agent_collab    : 20%-79% agent share (commits or pairs)
      - deterministic_j2k     : >=20% J2K share (commits or pairs; never hidden by <20% late agent!)
      - deterministic_tool    : >=20% non-J2K deterministic tool share
      - legacy_with_late_agent: 0 < agent share < 20% (e.g., 1 late agent commit in a legacy migration)
      - legacy_with_partial_j2k: 0 < J2K share < 20%
      - pre_llm_human         : no agent/tool signal & last_migration_date <= 2022-10-31
      - recent_unattributed   : no agent/tool signal & last_migration_date >= 2025-01-01
      - transition_2022_2024  : no agent/tool signal & 2022-11-01..2024-12-31
    """
    if not candidates:
        return {
            "cohort_label": "unknown",
            "cohort_sublabel": "",
            "agent_commit_share": 0.0,
            "agent_loc_share": 0.0,
            "j2k_commit_share": 0.0,
            "primary_agent": "",
            "primary_tool": "",
            "has_agent_config_during_migration": False,
            "first_migration_date": "",
            "last_migration_date": "",
        }

    dates = sorted(c.commit_date[:10] for c in candidates if c.commit_date and len(c.commit_date) >= 10)
    first_date = dates[0] if dates else ""
    last_date = dates[-1] if dates else ""

    pr_by_num = {int(p["pr_number"]): p for p in (pr_records or []) if p.get("pr_number") is not None}

    # Filter PRs by temporal plausibility when linked migration commits exist
    pr_linked_dates: Dict[int, List[str]] = {}
    if commit_to_pr:
        for c in candidates:
            pnum = commit_to_pr.get(c.commit_hash)
            if pnum is not None and c.commit_date and len(c.commit_date) >= 10:
                pr_linked_dates.setdefault(int(pnum), []).append(c.commit_date[:10])

    valid_pr_agent_nums: Set[int] = set()
    valid_pr_tool_nums: Set[int] = set()
    pr_has_agent = False
    pr_has_mixed = False
    pr_has_tool = False
    for pnum, p in pr_by_num.items():
        pat = p.get("pr_actor_pattern", "")
        linked_dts = pr_linked_dates.get(pnum, [])
        pr_plausible_agent = (not linked_dts) or any(d >= AGENT_MIN_DATE for d in linked_dts)
        if pat in ("agent_only", "agent_pr_unattributed_commits") and pr_plausible_agent:
            pr_has_agent = True
            valid_pr_agent_nums.add(pnum)
        elif pat in ("agent_then_human", "human_agent_interleaved") and pr_plausible_agent:
            pr_has_agent = True
            pr_has_mixed = True
            valid_pr_agent_nums.add(pnum)
        elif pat in ("j2k_only", "j2k_then_human"):
            pr_has_tool = True
            valid_pr_tool_nums.add(pnum)

    total_commits = len(candidates)
    total_loc = sum(max(1, c.source_deleted_loc + c.target_added_loc) for c in candidates)
    total_pairs = sum(max(len(c.replacement_pairs), getattr(c, "files_migrated", 0), 1) for c in candidates)

    agent_commits = 0
    agent_loc = 0
    agent_pairs = 0
    effective_agent_commits = 0
    effective_agent_pairs = 0
    j2k_commits = 0
    j2k_pairs = 0
    effective_j2k_commits = 0
    effective_j2k_pairs = 0

    # Pair-weighted counters so a 59-file Codex PR beats a 1-file Cursor trailer!
    agent_weight: Dict[str, int] = {}
    tool_weight: Dict[str, int] = {}
    has_config_during = any(c.attribution.has_agent_config_at_sha for c in candidates)

    for c in candidates:
        dt10 = (c.commit_date or "")[:10]
        c_loc = max(1, c.source_deleted_loc + c.target_added_loc)
        c_pairs = max(len(c.replacement_pairs), getattr(c, "files_migrated", 0), 1)

        is_agent = (
            c.attribution.commit_actor_label in ("explicit_agent_author", "explicit_agent_trailer")
            and not (len(dt10) == 10 and dt10 < AGENT_MIN_DATE)
        )
        is_tool = c.attribution.commit_actor_label in ("explicit_j2k_tool", "explicit_det_tool")

        linked_pnum = int(commit_to_pr[c.commit_hash]) if (commit_to_pr and c.commit_hash in commit_to_pr) else None
        is_pr_agent = (
            linked_pnum is not None
            and linked_pnum in valid_pr_agent_nums
            and not (len(dt10) == 10 and dt10 < AGENT_MIN_DATE)
        )
        is_pr_tool = linked_pnum is not None and linked_pnum in valid_pr_tool_nums

        if is_agent:
            agent_commits += 1
            agent_loc += c_loc
            agent_pairs += c_pairs
            for a in c.attribution.detected_agents:
                agent_weight[a] = agent_weight.get(a, 0) + c_pairs
        elif is_pr_agent:
            for a in (pr_by_num[linked_pnum].get("pr_detected_agents") or []):
                agent_weight[a] = agent_weight.get(a, 0) + c_pairs

        if is_agent or is_pr_agent:
            effective_agent_commits += 1
            effective_agent_pairs += c_pairs

        if is_tool:
            j2k_commits += 1
            j2k_pairs += c_pairs
            for t in c.attribution.detected_tools:
                tool_weight[t] = tool_weight.get(t, 0) + c_pairs
        elif is_pr_tool:
            for t in (pr_by_num[linked_pnum].get("pr_detected_tools") or []):
                tool_weight[t] = tool_weight.get(t, 0) + c_pairs

        if is_tool or is_pr_tool:
            effective_j2k_commits += 1
            effective_j2k_pairs += c_pairs

    # Fallback weights from unlinked PRs if commit_to_pr wasn't provided
    if not agent_weight and pr_has_agent:
        for pnum in valid_pr_agent_nums:
            for a in (pr_by_num[pnum].get("pr_detected_agents") or []):
                agent_weight[a] = agent_weight.get(a, 0) + 1
    if not tool_weight and pr_has_tool:
        for pnum in valid_pr_tool_nums:
            for t in (pr_by_num[pnum].get("pr_detected_tools") or []):
                tool_weight[t] = tool_weight.get(t, 0) + 1

    agent_commit_share = round(agent_commits / max(1, total_commits), 4)
    agent_loc_share = round(agent_loc / max(1, total_loc), 4)
    effective_agent_share = round(effective_agent_commits / max(1, total_commits), 4) if commit_to_pr else agent_commit_share
    effective_agent_pair_share = round(effective_agent_pairs / max(1, total_pairs), 4) if commit_to_pr else round(agent_pairs / max(1, total_pairs), 4)

    j2k_commit_share = round(j2k_commits / max(1, total_commits), 4)
    effective_j2k_share = round(effective_j2k_commits / max(1, total_commits), 4) if commit_to_pr else j2k_commit_share
    effective_j2k_pair_share = round(effective_j2k_pairs / max(1, total_pairs), 4) if commit_to_pr else round(j2k_pairs / max(1, total_pairs), 4)

    primary_agent = max(agent_weight.items(), key=lambda x: x[1])[0] if agent_weight else ""
    primary_tool = max(tool_weight.items(), key=lambda x: x[1])[0] if tool_weight else ""

    has_any_agent = (effective_agent_commits > 0) or (pr_has_agent and not commit_to_pr)
    has_any_tool = (effective_j2k_commits > 0) or (pr_has_tool and not commit_to_pr)

    is_dominant_agent = has_any_agent and (
        (agent_loc_share >= AGENT_DOMINANT_SHARE and total_loc > total_commits)
        or effective_agent_share >= AGENT_DOMINANT_SHARE
        or effective_agent_pair_share >= AGENT_DOMINANT_SHARE
        or (pr_has_agent and not pr_has_mixed and agent_commits == 0 and not commit_to_pr)
    )
    is_collab_agent = has_any_agent and not is_dominant_agent and (
        effective_agent_share >= AGENT_COLLAB_MIN_SHARE
        or effective_agent_pair_share >= AGENT_COLLAB_MIN_SHARE
        or (pr_has_agent and pr_has_mixed and agent_commits == 0 and not commit_to_pr)
    )
    is_substantial_tool = has_any_tool and (
        effective_j2k_share >= J2K_MIN_SHARE
        or effective_j2k_pair_share >= J2K_MIN_SHARE
        or (pr_has_tool and j2k_commits == 0 and not commit_to_pr)
    )

    if is_dominant_agent:
        cohort_label = "agent_dominant"
        cohort_sublabel = (
            "pure_agent"
            if (effective_agent_share == 1.0 and not pr_has_mixed)
            or (pr_has_agent and not pr_has_mixed and not commit_to_pr)
            else "dominant_agent"
        )
    elif is_collab_agent:
        cohort_label = "human_agent_collab"
        cohort_sublabel = "mixed_pr" if pr_has_mixed else "mixed_episode"
    elif is_substantial_tool:
        cohort_label = "deterministic_j2k" if (primary_tool == "JetBrains_J2K" or not primary_tool) else "deterministic_tool"
        cohort_sublabel = "pure_tool" if max(effective_j2k_share, effective_j2k_pair_share) >= 0.80 else "tool_plus_human_polish"
    elif has_any_agent:
        # <20% agent share (e.g. 1 late 2026 agent commit in a 2019 human migration) — keep cleanly separated!
        cohort_label = "legacy_with_late_agent"
        cohort_sublabel = "pre_llm_origin" if (first_date and first_date <= PRE_LLM_CUTOFF) else "incidental_agent"
    elif has_any_tool:
        cohort_label = "legacy_with_partial_j2k" if (primary_tool == "JetBrains_J2K" or not primary_tool) else "legacy_with_partial_tool"
        cohort_sublabel = "low_share_tool"
    elif last_date and last_date <= PRE_LLM_CUTOFF:
        cohort_label = "pre_llm_human"
        cohort_sublabel = "pre_chatgpt_control"
    elif last_date and last_date >= AGENTIC_ERA_START:
        cohort_label = "recent_unattributed"
        cohort_sublabel = "with_agent_config" if has_config_during else "no_traces"
    else:
        cohort_label = "transition_2022_2024"
        cohort_sublabel = "llm_gray_zone"

    return {
        "cohort_label": cohort_label,
        "cohort_sublabel": cohort_sublabel,
        "agent_commit_share": agent_commit_share,
        "agent_loc_share": agent_loc_share,
        "j2k_commit_share": j2k_commit_share,
        "primary_agent": primary_agent,
        "primary_tool": primary_tool,
        "has_agent_config_during_migration": has_config_during,
        "first_migration_date": first_date,
        "last_migration_date": last_date,
    }
