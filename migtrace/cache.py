"""Fast local-NVMe blobless Git clone cache for high-concurrency worker pools."""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from migtrace.scanner import (
    format_git_auth_header,
    get_github_auth_token,
    invalidate_github_token,
    is_auth_failure_error,
    resolve_remote_url,
    sanitize_repo_slug,
)


def _on_rm_error(func, path, exc_info):
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def force_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, onerror=_on_rm_error)


def get_clone_root(base_dir: Optional[Path] = None) -> Path:
    """Always prefer local fast NVMe (/tmp on Colab/Linux) so workers never hit Drive FUSE."""
    if base_dir is not None:
        root = Path(base_dir)
    else:
        env_dir = os.environ.get("MIGTRACE_CLONE_DIR")
        root = Path(env_dir) if env_dir else Path(tempfile.gettempdir()) / "migtrace_clones"
    root.mkdir(parents=True, exist_ok=True)
    return root


def clone_repository(
    target: str,
    blobless: bool = True,
    timeout: float = 180.0,
    clone_root: Optional[Path] = None,
) -> Path:
    """Clone a remote GitHub repository into local NVMe temp storage."""
    url = resolve_remote_url(target)
    slug = sanitize_repo_slug(target)
    # Include PID so 44 parallel workers never collide even on retries
    dest = get_clone_root(clone_root) / f"{slug}_{os.getpid()}"
    force_rmtree(dest)

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = ""

    def _run_clone(use_auth: bool) -> subprocess.CompletedProcess:
        cmd = ["git", "-c", "core.longpaths=true"]
        token = get_github_auth_token() if use_auth else None
        if token:
            cmd.extend(["-c", format_git_auth_header(token)])
        cmd.extend(["clone", "--quiet", "--no-checkout"])
        if blobless:
            cmd.append("--filter=blob:none")
        cmd.extend([url, str(dest)])
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )

    res = _run_clone(use_auth=True)
    if res.returncode != 0 and is_auth_failure_error(res.stderr):
        invalidate_github_token()
        force_rmtree(dest)
        res = _run_clone(use_auth=False)

    if res.returncode != 0:
        force_rmtree(dest)
        raise RuntimeError(f"git clone failed for {target}: {res.stderr.strip()[:300]}")

    return dest
