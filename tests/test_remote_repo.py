"""GitHub URL analysis, the deterministic gate in reports, and /status."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import orchestrator, remote_repo  # noqa: E402


@pytest.mark.parametrize("spec, expected", [
    ("https://github.com/pallets/flask", ("pallets", "flask")),
    ("github.com/psf/requests.git", ("psf", "requests")),
    ("https://www.github.com/a-b/c.d_e/", ("a-b", "c.d_e")),
])
def test_github_urls_are_recognised(spec, expected):
    assert remote_repo.parse_github_url(spec) == expected


@pytest.mark.parametrize("spec", [
    ".", "E:/Projects/x", "https://gitlab.com/a/b", "https://github.com/a",
    "https://github.com/a/b/tree/main", "https://github.com/a/..",
    "https://github.com/-a/b", "https://evil.example/github.com/a/b",
    "https://github.com/a/b?x=1", "https://user:pw@github.com/a/b",
])
def test_other_inputs_are_not_github_urls(spec):
    assert remote_repo.parse_github_url(spec) is None


def test_github_url_is_cloned_shallowly_without_prompts(tmp_path, monkeypatch):
    monkeypatch.setenv("REPROLENS_REPO_CACHE", str(tmp_path))
    calls = []

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        (tmp_path / "pallets__flask" / ".git").mkdir(parents=True)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(remote_repo.subprocess, "run", fake_run)
    path = orchestrator.resolve_repository("https://github.com/pallets/flask")
    assert path == (tmp_path / "pallets__flask").resolve()
    args, kwargs = calls[0]
    assert args[:2] == ["git", "clone"] and "--depth" in args
    assert "https://github.com/pallets/flask.git" in args
    assert kwargs["env"]["GIT_TERMINAL_PROMPT"] == "0"


def test_clone_failure_is_reported_without_git_output(tmp_path, monkeypatch):
    monkeypatch.setenv("REPROLENS_REPO_CACHE", str(tmp_path))
    monkeypatch.setattr(
        remote_repo.subprocess, "run",
        lambda args, **kw: subprocess.CompletedProcess(args, 128, "", "fatal: secret-ish"),
    )
    with pytest.raises(orchestrator.RepositoryCloneFailed) as error:
        orchestrator.resolve_repository("https://github.com/no/such-repo")
    assert "exists and is public" in str(error.value)
    assert "secret-ish" not in str(error.value)
    # Still a RepositoryNotFoundError, so the CLI exits 2 as for a bad path.
    assert isinstance(error.value, orchestrator.RepositoryNotFoundError)


def _repo(tmp_path, ci_python):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nrequires-python = ">=3.11"\n', encoding="utf-8")
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text(
        "on: push\njobs:\n  t:\n    runs-on: ubuntu-22.04\n    steps:\n"
        "      - uses: actions/setup-python@v5\n"
        f"        with:\n          python-version: '{ci_python}'\n",
        encoding="utf-8",
    )
    return tmp_path


def test_report_carries_a_failing_gate_for_a_requirement_violation(tmp_path):
    report = orchestrator.analyze_repository(_repo(tmp_path, "3.9"), use_sourcegraph=False)
    assert report["gate"]["passed"] is False
    violation = report["gate"]["violations"][0]
    assert violation["runtime"] == "python" and violation["requirement"] == ">=3.11"
    assert any(v.startswith("3.9") for v in violation["violating"])


def test_report_gate_passes_when_ci_satisfies_the_requirement(tmp_path):
    report = orchestrator.analyze_repository(_repo(tmp_path, "3.11"), use_sourcegraph=False)
    assert report["gate"] == {**report["gate"], "passed": True, "violations": []}
    assert report["sourcegraph_query"] is None
    assert report["retrieval_query"]


def test_status_reports_configuration_without_secrets(monkeypatch):
    pytest.importorskip("fastapi")
    from api import app as api

    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "super-secret-key")
    body = api.status()
    assert body["llm"]["configured"] is True
    assert body["llm"]["model"] == "gemini-3.5-flash-lite"
    assert "super-secret-key" not in str(body)
    assert body["sourcegraph"]["anonymous_public_search"] is True


def test_api_reports_clone_failure_as_422(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from api import app as api

    def fail(*args, **kwargs):
        raise orchestrator.RepositoryCloneFailed("Could not clone github.com/a/b.")

    monkeypatch.setattr(api, "analyze_repository", fail)
    with pytest.raises(HTTPException) as error:
        api.analyze(api.AnalyzeRequest(repository="https://github.com/a/b"))
    assert error.value.status_code == 422


def test_api_shows_the_safe_provider_reason(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from api import app as api
    from reprolens.services.llm_service import LLMProviderError

    def fail(*args, **kwargs):
        error = LLMProviderError("raw body with secret-token")
        error.safe_detail = "HTTP 503 (503: This model is currently experiencing high demand.)"
        raise error

    monkeypatch.setattr(api, "analyze_repository", fail)
    with pytest.raises(HTTPException) as error:
        api.analyze(api.AnalyzeRequest(repository=".", llm=True))
    assert error.value.status_code == 503
    assert "high demand" in error.value.detail
    assert "secret-token" not in error.value.detail
