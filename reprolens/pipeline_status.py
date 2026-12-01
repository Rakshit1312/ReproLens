"""Live status of ReproLens's own CI/CD pipeline, from GitHub's public API.

For the dashboard's Pipeline page: the latest run of each workflow with its
jobs and steps, the active GitHub Pages deployment and the GHCR image.
Responses are cached for CACHE_SECONDS because anonymous GitHub API use is
limited to 60 requests an hour.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from .remote_repo import parse_github_url

CACHE_SECONDS = 120
_API = "https://api.github.com"
_HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": "reprolens-dashboard"}
# The workflows that make up the pipeline, in the order they run.
WORKFLOWS = (
    (".github/workflows/reprolens.yml", "ReproLens Pre-CI Analysis",
     "Every push and pull request: tests, this analysis of ReproLens itself with an AI explanation and Sourcegraph evidence, a pull-request comment, the gate and a Docker build."),
    (".github/workflows/docker-publish.yml", "Publish Docker image to GHCR",
     "After a merge to main: builds the API image and pushes it to the GitHub Container Registry."),
    (".github/workflows/pages.yml", "Deploy dashboard to GitHub Pages",
     "After a merge to main: exports this commit's analysis with a validated AI explanation and deploys the dashboard."),
)

_cache: dict[str, Any] = {}
_lock = threading.Lock()


def _get(path: str) -> Any:
    request = urllib.request.Request(_API + path, headers=_HEADERS)
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _run_summary(run: dict[str, Any], with_jobs: bool) -> dict[str, Any]:
    summary = {
        "id": run.get("id"),
        "url": run.get("html_url"),
        "branch": run.get("head_branch"),
        "sha": (run.get("head_sha") or "")[:7],
        "message": ((run.get("head_commit") or {}).get("message") or "").split("\n")[0][:120],
        # Who made the change and where to see the code that changed.
        "author": ((run.get("head_commit") or {}).get("author") or {}).get("name"),
        "actor": (run.get("actor") or {}).get("login"),
        "commit_url": (
            f"{(run.get('repository') or {}).get('html_url')}/commit/{run.get('head_sha')}"
            if (run.get("repository") or {}).get("html_url") and run.get("head_sha") else None
        ),
        "event": run.get("event"),
        "status": run.get("status"),
        "conclusion": run.get("conclusion"),
        "created_at": run.get("created_at"),
        "updated_at": run.get("updated_at"),
        "jobs": [],
    }
    if with_jobs and run.get("id"):
        jobs = _get(f"{run['url'].split('api.github.com', 1)[1]}/jobs").get("jobs", [])
        summary["jobs"] = [
            {
                "name": job.get("name"),
                "status": job.get("status"),
                "conclusion": job.get("conclusion"),
                "url": job.get("html_url"),
                "steps": [
                    {"name": step.get("name"), "status": step.get("status"), "conclusion": step.get("conclusion")}
                    for step in job.get("steps") or []
                ],
            }
            for job in jobs
        ]
    return summary


def _fetch(owner: str, repo: str) -> dict[str, Any]:
    base = f"/repos/{owner}/{repo}"
    workflows = []
    for path, name, description in WORKFLOWS:
        # The latest run of each workflow (small responses: one run each).
        file_name = path.rsplit("/", 1)[-1]
        runs = _get(f"{base}/actions/workflows/{file_name}/runs?per_page=1").get("workflow_runs", [])
        latest = runs[0] if runs else None
        # The deployment workflows only run on main.
        latest_main = latest if latest and latest.get("head_branch") == "main" else None
        workflows.append({
            "file": path,
            "name": name,
            "description": description,
            "latest": _run_summary(latest, with_jobs=True) if latest else None,
            "latest_main": _run_summary(latest_main, with_jobs=False) if latest_main else None,
        })

    pages = None
    deployments = _get(f"{base}/deployments?environment=github-pages&per_page=1")
    if deployments:
        deployment = deployments[0]
        statuses = _get(f"{base}/deployments/{deployment['id']}/statuses?per_page=1")
        state = statuses[0] if statuses else {}
        pages = {
            "url": state.get("environment_url") or f"https://{owner.lower()}.github.io/{repo}/",
            "state": state.get("state"),
            "sha": (deployment.get("sha") or "")[:7],
            "created_at": deployment.get("created_at"),
        }
    publish = next((w for w in workflows if w["file"].endswith("docker-publish.yml")), None)
    image = f"ghcr.io/{owner.lower()}/{repo.lower()}"
    return {
        "repository": f"{owner}/{repo}",
        "actions_url": f"https://github.com/{owner}/{repo}/actions",
        "workflows": workflows,
        "deployments": {
            "pages": pages,
            "ghcr": {
                "image": image,
                "pull": f"docker pull {image}:latest",
                "url": f"https://github.com/{owner}/{repo}/pkgs/container/{repo.lower()}",
                "last_publish": (publish or {}).get("latest_main"),
            },
        },
    }


def pipeline_status(repository_url: str | None) -> dict[str, Any]:
    """The pipeline status for a github.com repository URL (cached)."""
    parsed = parse_github_url(repository_url or "")
    if not parsed:
        return {"error": "The ReproLens repository has no GitHub remote, so there is no pipeline to show."}
    key = "/".join(parsed)
    with _lock:
        cached = _cache.get(key)
        if cached and time.time() - cached["at"] < CACHE_SECONDS:
            return {**cached["data"], "fetched_at": cached["fetched_at"], "cached": True}
    try:
        data = _fetch(*parsed)
    except Exception as error:  # any network or response problem: report, never crash
        reason = "GitHub's API limit for anonymous requests was reached; try again in a few minutes." if (
            isinstance(error, urllib.error.HTTPError) and error.code in (403, 429)
        ) else "GitHub could not be reached."
        if cached:
            return {**cached["data"], "fetched_at": cached["fetched_at"], "cached": True, "warning": reason}
        return {"error": reason}
    fetched_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with _lock:
        _cache[key] = {"at": time.time(), "data": data, "fetched_at": fetched_at}
    return {**data, "fetched_at": fetched_at, "cached": False}
