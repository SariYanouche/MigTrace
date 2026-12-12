"""GitHub auth token manager (with multi-token rotation & Colab Secrets) and Git helpers."""
from __future__ import annotations

import base64
import itertools
import os
import re
import threading
from pathlib import Path
from typing import List, Optional

_TOKEN_LOCK = threading.Lock()
_TOKENS_CACHE: Optional[List[str]] = None
_TOKEN_CYCLE = None
_INVALIDATED_TOKENS: set[str] = set()


def _load_tokens() -> List[str]:
    """Load GitHub token(s) from GITHUB_TOKENS (comma-separated), GITHUB_TOKEN, GH_TOKEN, or Colab Secrets."""
    tokens: List[str] = []

    raw_multi = os.environ.get("GITHUB_TOKENS", "").strip()
    if raw_multi:
        for t in raw_multi.split(","):
            t = t.strip()
            if t and t not in tokens:
                tokens.append(t)

    for env_var in ("GITHUB_TOKEN", "GH_TOKEN"):
        val = os.environ.get(env_var, "").strip()
        if val and val not in tokens:
            tokens.append(val)

    if not tokens:
        try:
            from google.colab import userdata  # type: ignore
            for secret_name in ("GITHUB_TOKENS", "GITHUB_TOKEN", "GH_TOKEN"):
                val = (userdata.get(secret_name) or "").strip()
                if val:
                    for t in val.split(","):
                        t = t.strip()
                        if t and t not in tokens:
                            tokens.append(t)
                    if tokens:
                        break
        except Exception:
            pass

    return tokens


def reset_github_token_state() -> None:
    global _TOKENS_CACHE, _TOKEN_CYCLE, _INVALIDATED_TOKENS
    with _TOKEN_LOCK:
        _TOKENS_CACHE = None
        _TOKEN_CYCLE = None
        _INVALIDATED_TOKENS = set()


def get_github_auth_token() -> Optional[str]:
    """Return the next valid GitHub token (round-robin if multiple tokens are configured)."""
    global _TOKENS_CACHE, _TOKEN_CYCLE
    with _TOKEN_LOCK:
        if _TOKENS_CACHE is None:
            _TOKENS_CACHE = _load_tokens()
            _TOKEN_CYCLE = itertools.cycle(_TOKENS_CACHE) if _TOKENS_CACHE else None
        if not _TOKENS_CACHE or _TOKEN_CYCLE is None:
            return None
        for _ in range(len(_TOKENS_CACHE)):
            tok = next(_TOKEN_CYCLE)
            if tok not in _INVALIDATED_TOKENS:
                return tok
        return None


def invalidate_github_token(token: Optional[str] = None) -> None:
    with _TOKEN_LOCK:
        if token:
            _INVALIDATED_TOKENS.add(token)
        elif _TOKENS_CACHE:
            _INVALIDATED_TOKENS.update(_TOKENS_CACHE)


def is_auth_failure_error(stderr_text: str) -> bool:
    low = (stderr_text or "").lower()
    return any(
        sig in low
        for sig in (
            "authentication failed",
            "could not read username",
            "bad credentials",
            "invalid username or password",
            "401",
            "terminal prompts disabled",
        )
    )


def format_git_auth_header(token: str) -> str:
    b64 = base64.b64encode(f"x-access-token:{token}".encode("utf-8")).decode("ascii")
    return f"http.https://github.com/.extraHeader=Authorization: Basic {b64}"


def is_remote_target(target: str) -> bool:
    t = str(target).strip()
    if t.startswith(("http://", "https://", "git@", "ssh://")):
        return True
    # owner/repo shorthand (avoid Windows drive paths like C:\...)
    if re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", t) and not Path(t).exists():
        return True
    return False


def resolve_remote_url(target: str) -> str:
    t = str(target).strip()
    if t.startswith(("http://", "https://", "git@", "ssh://")):
        return t
    return f"https://github.com/{t}.git"


def sanitize_repo_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", name.strip()).strip("_") or "repo"
