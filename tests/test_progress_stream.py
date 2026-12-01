"""Pipeline steps, the streaming analysis endpoint and the CI/CD status page."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import orchestrator, pipeline_status  # noqa: E402
from reprolens.services.llm_service import LLMProviderError  # noqa: E402


def test_steps_are_reported_in_order_with_findings():
    events = []
    report = orchestrator.analyze_repository(
        "demo:python-version-mismatch", use_sourcegraph=False, on_step=events.append
    )
    ids = [s["id"] for s in report["steps"]]
    assert ids == ["resolve", "dev_fingerprint", "ci_fingerprint", "compare", "predict",
                   "retrieve", "llm", "sourcegraph", "gate"]
    by_id = {s["id"]: s for s in report["steps"]}
    assert "requires Python >=3.11" in by_id["dev_fingerprint"]["detail"]
    assert "Python 3.9" in by_id["ci_fingerprint"]["detail"]
    assert by_id["llm"]["status"] == "skipped"
    assert by_id["gate"]["detail"].startswith("FAIL: Python >=3.11")
    # Every step is announced as running before it is done.
    running = [e["id"] for e in events if e["status"] == "running"]
    assert running == [i for i in ids if by_id[i]["status"] != "skipped"]


def test_llm_failure_is_captured_without_losing_the_analysis(monkeypatch):
    def fail(*args, **kwargs):
        error = LLMProviderError("raw body with secret")
        error.safe_detail = "HTTP 503 (busy)"
        raise error

    monkeypatch.setattr(orchestrator, "_explain", fail)
    report = orchestrator.analyze_repository(
        "demo:healthy-python", use_sourcegraph=False, use_llm=True, capture_llm_errors=True
    )
    assert report["llm_status"] == "failed"
    assert "HTTP 503 (busy)" in report["llm_error"] and "secret" not in report["llm_error"]
    assert report["gate"]["passed"] is True
    assert {s["id"]: s["status"] for s in report["steps"]}["llm"] == "failed"
    with pytest.raises(LLMProviderError):
        orchestrator.analyze_repository("demo:healthy-python", use_sourcegraph=False, use_llm=True)


def _stream(body):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from api.app import app

    with TestClient(app) as client:
        response = client.post("/analyze/stream", json=body)
        return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_stream_sends_steps_then_the_report():
    lines = _stream({"repository": "demo:node-engine-mismatch", "sourcegraph": False})
    assert lines[0] == {"type": "step", "id": "resolve", "title": "Resolve repository", "status": "running"}
    assert lines[-1]["type"] == "result"
    assert lines[-1]["report"]["gate"]["passed"] is False
    assert sum(1 for line in lines if line["type"] == "step" and line["status"] == "done") >= 7


def test_stream_reports_a_missing_repository_as_an_error_line():
    lines = _stream({"repository": "Z:/no/such/folder", "sourcegraph": False})
    assert lines[-1]["type"] == "error" and lines[-1]["status"] == 404
    assert any(line.get("id") == "resolve" and line.get("status") == "failed" for line in lines)


def test_pipeline_status_shapes_runs_and_deployments(monkeypatch):
    run = {"id": 7, "url": "https://api.github.com/repos/o/r/actions/runs/7",
           "html_url": "https://github.com/o/r/actions/runs/7", "path": ".github/workflows/reprolens.yml",
           "head_branch": "main", "head_sha": "abcdef1234", "status": "completed", "conclusion": "success",
           "event": "push", "head_commit": {"message": "Fix\n\nbody"}}
    answers = {
        "/repos/o/r/actions/workflows/reprolens.yml/runs?per_page=1": {"workflow_runs": [run]},
        "/repos/o/r/actions/workflows/docker-publish.yml/runs?per_page=1": {"workflow_runs": []},
        "/repos/o/r/actions/workflows/pages.yml/runs?per_page=1": {"workflow_runs": []},
        "/repos/o/r/actions/runs/7/jobs": {"jobs": [{"name": "test", "conclusion": "success",
                                                      "steps": [{"name": "Checkout", "conclusion": "success"}]}]},
        "/repos/o/r/deployments?environment=github-pages&per_page=1": [{"id": 9, "sha": "abcdef1234"}],
        "/repos/o/r/deployments/9/statuses?per_page=1": [{"state": "success", "environment_url": "https://o.github.io/r/"}],
    }
    monkeypatch.setattr(pipeline_status, "_get", lambda path: answers[path])
    pipeline_status._cache.clear()
    data = pipeline_status.pipeline_status("https://github.com/o/r")
    reprolens = data["workflows"][0]
    assert reprolens["latest"]["sha"] == "abcdef1" and reprolens["latest"]["message"] == "Fix"
    assert reprolens["latest"]["jobs"][0]["steps"][0]["name"] == "Checkout"
    assert data["workflows"][1]["latest"] is None
    assert data["deployments"]["pages"]["url"] == "https://o.github.io/r/"
    assert data["deployments"]["ghcr"]["image"] == "ghcr.io/o/r"
    # Cached: a second call does not reach GitHub.
    monkeypatch.setattr(pipeline_status, "_get", lambda path: pytest.fail("not cached"))
    assert pipeline_status.pipeline_status("https://github.com/o/r")["cached"] is True


def test_pipeline_status_without_github_remote():
    assert "error" in pipeline_status.pipeline_status(None)


def test_pipeline_status_reports_a_broken_response(monkeypatch):
    import http.client

    def broken(path):
        raise http.client.IncompleteRead(b"partial")

    monkeypatch.setattr(pipeline_status, "_get", broken)
    pipeline_status._cache.clear()
    assert pipeline_status.pipeline_status("https://github.com/o/r") == {"error": "GitHub could not be reached."}
