"""A missing or non-directory repository path is an error, never a LOW RISK result."""
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens.orchestrator import (  # noqa: E402
    RepositoryNotFoundError,
    analyze_repository,
    resolve_repository,
)

ROOT = Path(__file__).resolve().parents[1]


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "reprolens.cli", *args],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )


def test_missing_path_raises(tmp_path):
    with pytest.raises(RepositoryNotFoundError):
        analyze_repository(tmp_path / "does-not-exist", use_sourcegraph=False)


def test_file_path_raises(tmp_path):
    file_path = tmp_path / "pyproject.toml"
    file_path.write_text("[project]\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(RepositoryNotFoundError):
        resolve_repository(file_path)


def test_real_repository_still_analyses():
    result = analyze_repository(ROOT, use_sourcegraph=False)
    assert result["development_fingerprint"]["requirements"]


@pytest.mark.parametrize("command", [
    ["analyze", "{missing}", "--no-sourcegraph"],
    ["fingerprint", "{missing}"],
    ["fingerprint", "{missing}", "--ci"],
])
def test_cli_reports_missing_path(tmp_path, command):
    missing = str(tmp_path / "no-such-repo")
    result = _cli(*[part.replace("{missing}", missing) for part in command])
    assert result.returncode == 2
    assert "Repository path not found" in result.stderr
    assert "LOW RISK" not in result.stdout


def test_api_endpoint_raises_404_for_missing_path(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException

    from api.app import AnalyzeRequest, analyze

    with pytest.raises(HTTPException) as error:
        analyze(AnalyzeRequest(repository=str(tmp_path / "missing"), sourcegraph=False))
    assert error.value.status_code == 404
    assert "Repository path not found" in error.value.detail


def test_api_returns_404_for_missing_path(tmp_path):
    pytest.importorskip("fastapi")
    try:
        from fastapi.testclient import TestClient

        from api.app import app

        client = TestClient(app)
    except RuntimeError as error:  # the test client's HTTP package is optional
        pytest.skip(f"FastAPI test client unavailable: {error}")
    response = client.post(
        "/analyze", json={"repository": str(tmp_path / "missing"), "sourcegraph": False}
    )
    assert response.status_code == 404
    assert "Repository path not found" in response.json()["detail"]
