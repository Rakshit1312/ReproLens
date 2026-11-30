"""CI summary, PR comment and deterministic gate (reprolens.ci_summary)."""
import json
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import ci_summary  # noqa: E402
from reprolens.orchestrator import analyze_repository  # noqa: E402

PYPROJECT = '[project]\nname = "demo"\nrequires-python = ">=3.11"\n'


def _workflow(python):
    return textwrap.dedent(f"""\
        jobs:
          test:
            runs-on: ubuntu-22.04
            steps:
              - uses: actions/checkout@v4
              - uses: actions/setup-python@v5
                with:
                  python-version: '{python}'
        """)


def _report(tmp_path, python):
    (tmp_path / "pyproject.toml").write_text(PYPROJECT, encoding="utf-8")
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text(_workflow(python), encoding="utf-8")
    report = analyze_repository(tmp_path, use_sourcegraph=False)
    path = tmp_path / "report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return path


def test_gate_fails_on_requirement_violation(tmp_path, capsys):
    report = _report(tmp_path, "3.9")
    out = tmp_path / "summary.md"
    code = ci_summary.main([str(report), "--markdown", str(out), "--gate"])
    assert code == 1
    text = out.read_text(encoding="utf-8")
    assert ci_summary.MARKER in text
    assert "Deterministic gate: requirement violation" in text
    assert "3.9" in text and ">=3.11" in text
    assert "::error" in capsys.readouterr().out


def test_gate_passes_when_requirement_satisfied(tmp_path):
    report = _report(tmp_path, "3.11")
    out = tmp_path / "summary.md"
    assert ci_summary.main([str(report), "--markdown", str(out), "--gate"]) == 0
    assert "no requirement violations" in out.read_text(encoding="utf-8")


def test_violation_without_gate_flag_does_not_fail(tmp_path):
    report = _report(tmp_path, "3.9")
    assert ci_summary.main([str(report), "--markdown", str(tmp_path / "s.md")]) == 0


def test_risk_score_alone_never_blocks(tmp_path):
    report = json.loads(_report(tmp_path, "3.11").read_text(encoding="utf-8"))
    report["prediction"] = {"prediction": 1, "risk_score": 0.99, "threshold": 0.5}
    path = tmp_path / "high.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert ci_summary.main([str(path), "--markdown", str(tmp_path / "s.md"), "--gate"]) == 0
    assert "HIGHER RISK" in (tmp_path / "s.md").read_text(encoding="utf-8")


def test_llm_and_sourcegraph_sections(tmp_path):
    report = _report(tmp_path, "3.11")
    llm = tmp_path / "llm.json"
    llm.write_text(json.dumps({
        "explanation": "Answer: Yes. CI Python value 3.11 satisfies the requirement.",
        "llm_validation": {"valid": True, "violations": []},
        "llm_metadata": {"provider": "openai-compatible", "model": "openai/gpt-4.1-mini"},
    }), encoding="utf-8")
    sg = tmp_path / "sg.json"
    sg.write_text(json.dumps({
        "endpoint": "https://sourcegraph.com", "query": "requires-python", "status": "success",
        "result_count": 1, "results": [{"repository": "github.com/a/b", "path": "pyproject.toml",
                                        "url": "https://sourcegraph.com/github.com/a/b/-/blob/x"}],
    }), encoding="utf-8")
    out = tmp_path / "s.md"
    ci_summary.main([str(report), "--llm-report", str(llm), "--sourcegraph", str(sg),
                     "--markdown", str(out)])
    text = out.read_text(encoding="utf-8")
    assert "accepted by the claims validator" in text and "openai/gpt-4.1-mini" in text
    assert "[github.com/a/b/pyproject.toml](https://sourcegraph.com/github.com/a/b/-/blob/x)" in text


def test_llm_failure_reason_is_shown(tmp_path):
    report = _report(tmp_path, "3.11")
    error = tmp_path / "llm-error.txt"
    error.write_text("reprolens: LLM provider failed. Reason: LLM provider returned HTTP 403 "
                     "(no_access: models permission required).\n", encoding="utf-8")
    out = tmp_path / "s.md"
    ci_summary.main([str(report), "--llm-error", str(error), "--markdown", str(out)])
    assert "HTTP 403 (no_access: models permission required)" in out.read_text(encoding="utf-8")


def test_provider_error_detail_is_extracted_without_secrets(monkeypatch):
    import io
    import urllib.error

    from reprolens.services import llm_service

    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", "openai-compatible")
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "m")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "secret-token-value")
    body = b'{"error": {"code": "unauthorized", "message": "Bad credentials"}}'

    def fail(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, io.BytesIO(body))

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", fail)
    service = llm_service.LLMService()
    try:
        service.generate("p")
    except llm_service.LLMProviderError as error:
        text = str(error)
    assert "HTTP 401 (unauthorized: Bad credentials)" in text
    assert "secret-token-value" not in text and "http" not in text.lower().replace("http 401", "")


def test_missing_report_is_an_error(tmp_path):
    assert ci_summary.main([str(tmp_path / "none.json")]) == 2
