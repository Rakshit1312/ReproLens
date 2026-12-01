"""The built-in demo repositories give the outcome each one is meant to show."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import demo_scenarios, orchestrator  # noqa: E402


def test_demo_spec_resolves_to_the_fixture_folder():
    path = orchestrator.resolve_repository("demo:healthy-python")
    assert path == (demo_scenarios.FIXTURES / "healthy-python").resolve()
    assert (path / "pyproject.toml").is_file()


@pytest.mark.parametrize("spec", ["demo:nope", "demo:", "demo:../tests", "DEMO:x/../y"])
def test_unknown_demo_scenarios_are_rejected(spec):
    with pytest.raises(orchestrator.RepositoryNotFoundError) as error:
        orchestrator.resolve_repository(spec)
    assert "healthy-python" in str(error.value)


def test_each_scenario_shows_its_intended_outcome():
    rows = {row["id"]: row for row in demo_scenarios.scenario_summaries()}
    assert set(rows) == {s["id"] for s in demo_scenarios.SCENARIOS}

    py = rows["python-version-mismatch"]
    assert py["gate_passed"] is False
    assert "Python requirement >=3.11" in py["finding"] and "3.9" in py["finding"]

    node = rows["node-engine-mismatch"]
    assert node["gate_passed"] is False
    assert "Node requirement >=20" in node["finding"] and "16" in node["finding"]

    drift = rows["python-declaration-drift"]
    assert drift["gate_passed"] is True and drift["runtime_status"] == "mismatch"
    assert "differ" in drift["finding"]

    healthy = rows["healthy-python"]
    assert healthy["gate_passed"] is True and healthy["runtime_status"] == "compatible"
    assert healthy["violations"] == []

    for row in rows.values():
        expected = {"fail": False, "warn": True, "pass": True}[row["expected"]]
        assert row["gate_passed"] is expected


def test_fixtures_stay_out_of_this_projects_own_retrieval():
    report = orchestrator.analyze_repository(".", use_sourcegraph=False, top_k=20)
    paths = [str(c.get("path") or c.get("source") or "") for c in report["retrieved_context"]]
    assert not any("demo/fixtures" in p.replace("\\", "/") for p in paths)


def test_scenarios_endpoint():
    pytest.importorskip("fastapi")
    from api import app as api

    body = api.scenarios()
    assert len(body["scenarios"]) == len(demo_scenarios.SCENARIOS)
    assert all(row["repository"].startswith("demo:") for row in body["scenarios"])


def test_demo_report_links_to_its_folder_not_the_whole_project(monkeypatch):
    from reprolens import remote_repo

    monkeypatch.setattr(remote_repo, "github_web_url", lambda path: "https://github.com/o/r")
    report = orchestrator.analyze_repository("demo:node-engine-mismatch", use_sourcegraph=False)
    assert report["demo_scenario"] == "node-engine-mismatch"
    assert report["repository_url"] == (
        "https://github.com/o/r/tree/main/demo/fixtures/node-engine-mismatch"
    )


def test_status_names_the_project_repository():
    pytest.importorskip("fastapi")
    from api import app as api

    assert "project_repository_url" in api.status()


def test_repository_without_ci_says_so_and_counts_requirements(tmp_path):
    (tmp_path / "requirements.txt").write_text(
        "# models\ntorch>=2.0\n\ntransformers>=4.36\n-r extra.txt\nstreamlit\n", encoding="utf-8")
    (tmp_path / "Dockerfile").write_text("FROM python:3.10-slim\n", encoding="utf-8")
    report = orchestrator.analyze_repository(tmp_path, use_sourcegraph=False)
    assert report["ci_workflow_files"] == []
    deps = report["development_fingerprint"]["dependencies"]["dependency_count"]
    assert deps["value"] == 3
    assert deps["evidence"][0]["source"] == "requirements.txt"


def test_demo_lists_its_workflow_files():
    report = orchestrator.analyze_repository("demo:healthy-python", use_sourcegraph=False)
    assert report["ci_workflow_files"] == [".github/workflows/ci.yml"]
