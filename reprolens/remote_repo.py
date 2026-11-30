"""Analyse a public GitHub repository by URL.

``https://github.com/OWNER/REPO`` (or ``github.com/OWNER/REPO``) is cloned
shallowly into a local cache and analysed like any local folder. Only
github.com HTTPS URLs with plain owner and repository names are accepted; the
clone never prompts for credentials, so private repositories fail cleanly.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import threading
from pathlib import Path

_GITHUB_URL = re.compile(
    r"^(?:https?://)?(?:www\.)?github\.com/"
    r"(?P<owner>[A-Za-z0-9](?:[A-Za-z0-9-]{0,38}))/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100}?)(?:\.git)?/?$"
)
_LOCK = threading.Lock()
CLONE_TIMEOUT_SECONDS = 180


class RepositoryCloneError(ValueError):
    """The GitHub repository could not be cloned."""


def parse_github_url(spec: str) -> tuple[str, str] | None:
    """(owner, repo) for a github.com repository URL, otherwise None."""
    match = _GITHUB_URL.match(str(spec).strip())
    if not match:
        return None
    owner, repo = match.group("owner"), match.group("repo")
    if set(repo) <= {"."}:
        return None
    return owner, repo


def cache_root() -> Path:
    configured = os.environ.get("REPROLENS_REPO_CACHE")
    return Path(configured) if configured else Path(tempfile.gettempdir()) / "reprolens-repos"


def _git(args: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=CLONE_TIMEOUT_SECONDS,
        check=False,
    )


def clone_github_repository(owner: str, repo: str) -> Path:
    """Shallow clone (or refresh) github.com/owner/repo and return its folder."""
    url = f"https://github.com/{owner}/{repo}.git"
    destination = cache_root() / f"{owner}__{repo}"
    with _LOCK:
        try:
            if (destination / ".git").is_dir():
                fetched = _git(["fetch", "--depth", "1", "origin", "HEAD"], cwd=destination)
                if fetched.returncode == 0:
                    _git(["reset", "--hard", "FETCH_HEAD"], cwd=destination)
                return destination
            destination.parent.mkdir(parents=True, exist_ok=True)
            cloned = _git([
                "clone", "--depth", "1", "--single-branch", "--no-tags",
                url, str(destination),
            ])
        except FileNotFoundError:
            raise RepositoryCloneError(
                "git is not installed, so GitHub URLs cannot be analysed."
            ) from None
        except subprocess.TimeoutExpired:
            raise RepositoryCloneError(
                f"Cloning github.com/{owner}/{repo} took longer than "
                f"{CLONE_TIMEOUT_SECONDS} seconds."
            ) from None
    if cloned.returncode != 0:
        raise RepositoryCloneError(
            f"Could not clone github.com/{owner}/{repo}. Check that the "
            "repository exists and is public."
        )
    return destination


def github_web_url(path: Path) -> str | None:
    """https://github.com/OWNER/REPO for a local clone of a GitHub repository."""
    try:
        result = _git(["config", "--get", "remote.origin.url"], cwd=path)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    remote = result.stdout.strip() if result.returncode == 0 else ""
    remote = re.sub(r"^git@github\.com:", "https://github.com/", remote)
    remote = re.sub(r"^https://[^@/]+@github\.com/", "https://github.com/", remote)
    parsed = parse_github_url(remote)
    return f"https://github.com/{parsed[0]}/{parsed[1]}" if parsed else None
