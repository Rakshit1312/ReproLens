"""Phase 3.1 regression tests for the validator corrections (review H1-M6).

Every negative case reproduces an example from the independent Phase 3
review; positive cases pin accurate paraphrases and legitimate verification
instructions that must keep passing. All deterministic; no live services.
"""
import sys
import textwrap
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import orchestrator
from reprolens.diff import analyze_compatibility
from reprolens.extractor import fingerprint_ci, fingerprint_repository
from reprolens.services.evidence_bundle import build_evidence_bundle, relevant_checks
from reprolens.services.evidence_validator import _safe_fallback, validate_explanation
from reprolens.services.llm_service import grounded_prompt

QUESTION = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions?"
)


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def _workflow(python: str | None = None, node: str | None = None) -> str:
    steps = ""
    if python:
        steps += (f"      - uses: actions/setup-python@v5\n"
                  f"        with:\n          python-version: '{python}'\n")
    if node:
        steps += (f"      - uses: actions/setup-node@v4\n"
                  f"        with:\n          node-version: '{node}'\n")
    return f"jobs:\n  test:\n    runs-on: ubuntu-22.04\n    steps:\n{steps}"


class Repo:
    def __init__(self, root: Path):
        self.root = root
        self.dev = fingerprint_repository(root).to_dict()
        self.ci = fingerprint_ci(root).to_dict()
        self.compat = analyze_compatibility(self.dev, self.ci)
        self.bundle = build_evidence_bundle(self.compat, [], self.dev, self.ci)

    def fact(self, field: str, section: str | None = None) -> str:
        return next(
            f["id"] for f in self.bundle["facts"]
            if f["field"] == field and (section is None or f["section"] == section)
        )

    def validate(self, text: str, question: str | None = QUESTION, contexts=()):
        return validate_explanation(
            text, self.dev, self.ci, self.compat, list(contexts), self.root,
            question=question,
        )


@pytest.fixture
def mirror(tmp_path):
    """pyproject >=3.11, Dockerfile python:3.11-slim, one workflow with 3.11."""
    _write(tmp_path, "pyproject.toml", '[project]\nname = "x"\nrequires-python = ">=3.11"\n')
    _write(tmp_path, "Dockerfile", "FROM python:3.11-slim\n")
    _write(tmp_path, ".github/workflows/reprolens.yml", _workflow(python="3.11"))
    return Repo(tmp_path)


@pytest.fixture
def conflict(tmp_path):
    """Two workflows, 3.12 (satisfies) and 3.9 (violates), against >=3.11."""
    _write(tmp_path, "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path, ".github/workflows/a.yml", _workflow(python="3.12"))
    _write(tmp_path, ".github/workflows/b.yml", _workflow(python="3.9"))
    return Repo(tmp_path)


def _good(repo: Repo) -> str:
    req, decl = repo.fact("python", "requirements"), repo.fact("python", "runtime_declarations")
    return (
        f"Answer: Yes. The Python requirement >=3.11 [{req}] is satisfied by the CI "
        f"declaration 3.11 [{decl}]; python_requirement_violation = 0."
    )


def _invalid(result) -> str:
    assert not result.valid
    return " | ".join(result.violations)


# ── H1: numeric/null claims behind markdown and filler words ────────────────


@pytest.mark.parametrize(
    "claim",
    ["`os_match` = 0", "**os_match**: 0", "os_match was found to be 0",
     "__os_match__ is 1", "os_match (0)", "os_match -> 1",
     "the os_match value is reported as 0"],
)
def test_h1_null_feature_given_value_through_formatting(mirror, claim):
    assert "os_match" in _invalid(mirror.validate(_good(mirror) + "\n" + claim))


@pytest.mark.parametrize(
    "claim",
    ["The operating systems are identical.",
     "Development and CI use the same platform.",
     "The OS matches between environments.",
     "The architectures differ."],
)
def test_h1_null_platform_check_given_outcome_through_wording(mirror, claim):
    assert "unknown in structured data" in _invalid(mirror.validate(_good(mirror) + "\n" + claim))


@pytest.mark.parametrize(
    "claim",
    ["`os_match` is unknown.", "**os_match**: null",
     "The OS comparison is unknown because no OS was recorded."],
)
def test_h1_null_feature_reported_as_unknown_passes(mirror, claim):
    result = mirror.validate(_good(mirror) + "\n" + claim)
    assert result.valid, result.violations


def test_h1_known_value_misreported_through_formatting(mirror):
    text = _good(mirror).replace("python_requirement_violation = 0", "`python_requirement_violation` = 1")
    assert "claims value 1" in _invalid(mirror.validate(text))


def test_h1_version_numbers_are_not_feature_values(mirror):
    text = _good(mirror) + "\npython_requirement_violation was evaluated against 3.11."
    assert mirror.validate(text).valid


# ── H2 / M4: fact-value binding and known role confusions ───────────────────


def test_h2_invented_value_cited_to_right_fact(mirror):
    req = mirror.fact("python", "requirements")
    text = f"Answer: No. pyproject.toml [{req}] requires Python `>=3.12`."
    assert "'>=3.12'" in _invalid(mirror.validate(text))


def test_h2_invented_unquoted_constraint_cited_to_requirement(mirror):
    req = mirror.fact("python", "requirements")
    text = _good(mirror) + f"\n- [{req}] The project requires >=3.9."
    assert "'>=3.9'" in _invalid(mirror.validate(text))


def test_h2_invented_ci_version_cited_to_declaration(mirror):
    decl = mirror.fact("python", "runtime_declarations")
    text = _good(mirror) + f"\n- [{decl}] The workflow sets Python 3.10."
    assert "3.10" in _invalid(mirror.validate(text))


def test_h2_value_of_another_fact_still_reported_with_owner(mirror):
    runner, image = mirror.fact("ci_runner"), mirror.fact("docker_base_image")
    text = _good(mirror) + f"\n- [{runner}] The workflow uses `python:3.11-slim` as the base image."
    violations = _invalid(mirror.validate(text))
    assert f"'python:3.11-slim' to [{runner}]" in violations and f"[{image}]" in violations


@pytest.mark.parametrize(
    "template",
    [
        "Answer: Yes. [{req}] pyproject.toml requires Python `3.11` or newer, matching CI 3.11.",
        "Answer: Yes. [{req}] requires at least Python `3.11`, and CI declares 3.11 [{decl}].",
        "Answer: Yes. [{req}] declares `requires-python = \">=3.11\"`; CI [{decl}] uses `3.11`.",
        "Answer: Yes. [{decl}] python-version: '3.11' satisfies [{req}] `>=3.11`.",
    ],
)
def test_m4_accurate_paraphrases_pass(mirror, template):
    text = template.format(
        req=mirror.fact("python", "requirements"),
        decl=mirror.fact("python", "runtime_declarations"),
    )
    result = mirror.validate(text)
    assert result.valid, result.violations


def test_h2_docker_image_presented_as_ci_runtime(mirror):
    image = mirror.fact("docker_base_image")
    text = _good(mirror) + f"\n- [{image}] GitHub Actions runs `python:3.11-slim` in CI."
    assert "Dockerfile base image as CI configuration" in _invalid(mirror.validate(text))


def test_h2_docker_image_called_the_ci_version_without_id(mirror):
    text = _good(mirror) + "\n- Compare the local version with the CI version (`python:3.11-slim`)."
    assert "Dockerfile base image as CI configuration" in _invalid(mirror.validate(text))


def test_h2_requirement_presented_as_ci_pin(mirror):
    req = mirror.fact("python", "requirements")
    text = _good(mirror) + f"\n- [{req}] The project is pinned to Python `>=3.11` in CI."
    assert "project requirement (a constraint)" in _invalid(mirror.validate(text))


def test_h2_runner_presented_as_language_runtime(mirror):
    runner = mirror.fact("ci_runner")
    text = _good(mirror) + f"\n- [{runner}] The `ubuntu-22.04` runner provides the Python runtime."
    assert "runner label" in _invalid(mirror.validate(text))


def test_h2_correct_role_descriptions_pass(mirror):
    image, runner = mirror.fact("docker_base_image"), mirror.fact("ci_runner")
    text = (
        _good(mirror)
        + f"\n- [{image}] The Dockerfile base image is `python:3.11-slim`; it describes container builds, not CI."
        + f"\n- [{runner}] CI jobs run on the `ubuntu-22.04` runner, which is an OS image, not the Python runtime."
    )
    result = mirror.validate(text)
    assert result.valid, result.violations


def test_h2_facts_carry_explicit_roles_in_prompt(mirror):
    roles = {f["field"]: f["role"] for f in mirror.bundle["facts"]}
    assert "Dockerfile base image" in roles["docker_base_image"]
    assert "not a language runtime" in roles["ci_runner"]
    prompt = grounded_prompt(QUESTION, mirror.compat, {"prediction": 0}, [], mirror.dev, mirror.ci)
    assert "Evidence roles: describe every fact by its \"role\" field" in prompt
    assert "docker_base_image is the FROM image of the repository's Dockerfile" in prompt


# ── H3: the direct answer must answer, and agree with the relevant check ────


def test_h3_vacuous_answer_mentioning_python_fails(mirror):
    text = "Answer: Python is a widely used programming language."
    assert "does not engage with the evidence" in _invalid(mirror.validate(text))


def test_h3_uncited_no_answer_contradicting_check_fails(mirror):
    text = "Answer: No. GitHub Actions uses Python 3.9, which differs from pyproject.toml."
    violations = _invalid(mirror.validate(text))
    assert "Answer begins with 'No'" in violations
    assert "recorded CI declaration is 3.11" in violations


@pytest.mark.parametrize("lead", ["No.", "Unknown."])
def test_h3_lead_contradicting_passed_check_fails(mirror, lead):
    text = _good(mirror).replace("Yes.", lead)
    assert "contradicts the structured evidence" in _invalid(mirror.validate(text))


def test_h3_negatively_phrased_question_inverts_expected_lead(mirror):
    question = "Does the CI Python version violate the requirement in pyproject.toml?"
    good = _good(mirror).replace("Yes.", "No.")
    assert mirror.validate(good, question=question).valid
    assert not mirror.validate(_good(mirror), question=question).valid


def test_h3_unknown_relevant_check_rejects_definite_lead(tmp_path):
    _write(tmp_path, "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path, ".github/workflows/ci.yml", _workflow(python="${{ matrix.python }}"))
    repo = Repo(tmp_path)
    assert repo.compat["features"]["python_requirement_violation"] is None
    req = repo.fact("python", "requirements")
    assert "contradicts" in _invalid(repo.validate(f"Answer: Yes. The requirement [{req}] is met."))
    good = (f"Answer: Unknown. The CI Python version is a matrix expression, so the "
            f"requirement >=3.11 [{req}] cannot be evaluated.")
    result = repo.validate(good)
    assert result.valid, result.violations


def test_h3_unrelated_os_question_not_forced_into_python(mirror):
    question = "Which CI runner operating system does the workflow use?"
    runner = mirror.fact("ci_runner")
    result = mirror.validate(f"Answer: The workflow runs on `ubuntu-22.04` [{runner}].", question=question)
    assert result.valid, result.violations
    assert {c["feature"] for c in relevant_checks(question, mirror.bundle)} == {"os_match"}


def test_h3_prompt_requests_yes_no_lead(mirror):
    prompt = grounded_prompt(QUESTION, mirror.compat, {"prediction": 0}, [], mirror.dev, mirror.ci)
    assert 'start with "Yes", "No" or "Unknown"' in prompt


# ── M1: observed-runtime claims ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "claim",
    ["CI runs Python 3.11.",
     "The project runs on Python 3.11.",
     "Python 3.11 is used to execute the tests in CI.",
     "The observed runtime is 3.11, not 3.9.",
     "Use the installed Python 3.11 for local development.",
     "Ensure the installed Python 3.11 is on PATH."],
)
def test_m1_declarations_presented_as_observed(mirror, claim):
    assert "described as observed" in _invalid(mirror.validate(_good(mirror) + "\n" + claim)) or \
        "describes a runtime version as observed" in _invalid(mirror.validate(_good(mirror) + "\n" + claim))


@pytest.mark.parametrize(
    "sentence",
    ["The actual Python runtime was not observed.",
     "This does not prove that the runtime that executes in CI is 3.11.",
     "CI is configured to run Python 3.11, but the executed version was not recorded.",
     "- Record the local Python version 3.11 by running `python --version`.",
     "- Compare the recorded local version with Python 3.11 from CI.",
     "1. Install Python 3.11 locally and rerun the tests."],
)
def test_m1_disclaimers_and_verification_steps_pass(mirror, sentence):
    result = mirror.validate(_good(mirror) + "\n" + sentence)
    assert result.valid, result.violations


@pytest.fixture
def observed(tmp_path):
    """A local fingerprint with an observed Python runtime."""
    _write(tmp_path, ".github/workflows/ci.yml", _workflow(python="3.12"))
    repo = Repo(tmp_path)
    repo.dev = {
        "schema_version": "1.1", "source": {"type": "local"},
        "runtimes": {"python": {"value": "3.12.1",
                                "evidence": [{"source": "local:python --version"}]}},
    }
    repo.compat = analyze_compatibility(repo.dev, repo.ci)
    repo.bundle = build_evidence_bundle(repo.compat, [], repo.dev, repo.ci)
    return repo


def test_m1_real_runtime_fact_is_not_contradicted(observed):
    assert observed.bundle["observed_runtimes_recorded"] is True
    result = observed.validate("The observed Python runtime is 3.12.1.", question=None)
    assert result.valid, result.violations
    fallback = _safe_fallback(observed.compat, observed.bundle)
    assert "Observed runtimes:" in fallback and "3.12.1" in fallback
    assert "No runtime was observed" not in fallback


def test_m1_legacy_repository_runtimes_are_declarations(tmp_path):
    legacy = {
        "schema_version": "1.0", "source": {"type": "repository"},
        "runtimes": {"python": {"value": "3.11", "evidence": [{"source": ".python-version"}]}},
    }
    bundle = build_evidence_bundle({"features": {}}, [], legacy, {})
    assert bundle["observed_runtimes_recorded"] is False
    assert [f["section"] for f in bundle["facts"]] == ["runtime_declarations"]
    result = validate_explanation(
        "The observed Python runtime is 3.11.", legacy, {}, {"features": {}}, [], tmp_path
    )
    assert any("observed" in v for v in result.violations)
    assert "No runtime was observed" in _safe_fallback({"features": {}}, bundle)


def test_m1_non_local_v1_1_runtimes_are_not_presented(tmp_path):
    ci = {"schema_version": "1.1", "source": {"type": "ci"},
          "runtimes": {"python": {"value": "3.11", "evidence": [{"source": "x"}]}}}
    assert build_evidence_bundle({"features": {}}, [], {}, ci)["facts"] == []


# ── M2 / M3: conflict and outcome wording ────────────────────────────────────


@pytest.mark.parametrize(
    "text",
    ["The CI workflows violate the Python requirement.",
     "No workflow satisfies the Python requirement.",
     "All CI workflows declare a Python version that violates the requirement.",
     "Every workflow satisfies the Python requirement.",
     "No workflow violates the Python requirement."],
)
def test_m2_unsupported_universal_and_none_claims(conflict, text):
    assert not conflict.validate(text, question=None).valid


@pytest.mark.parametrize(
    "text",
    ["Each recorded CI workflow was checked, and at least one violates the Python requirement.",
     "At least one recorded CI workflow declares a Python version that violates the requirement.",
     "1 of 2 recorded CI Python declarations violates the requirement."],
)
def test_m2_accurate_existential_wording_passes(conflict, text):
    result = conflict.validate(text, question=None)
    assert result.valid, result.violations


def test_m2_existential_claim_must_be_supported(mirror, tmp_path):
    _write(tmp_path / "good", "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path / "good", ".github/workflows/a.yml", _workflow(python="3.11"))
    _write(tmp_path / "good", ".github/workflows/b.yml", _workflow(python="3.12"))
    repo = Repo(tmp_path / "good")
    assert not repo.validate("At least one workflow violates the Python requirement.", question=None).valid
    assert repo.validate("No workflow violates the Python requirement.", question=None).valid


def test_m2_conflict_answer_with_lead_and_evidence(conflict):
    text = ("Answer: No. At least one recorded CI workflow declares Python 3.9 "
            "(.github/workflows/b.yml), which violates the requirement >=3.11.")
    result = conflict.validate(text)
    assert result.valid, result.violations
    assert not conflict.validate(text.replace("Answer: No.", "Answer: Yes.")).valid


@pytest.mark.parametrize(
    "text",
    ["The Python requirement is violated if you inspect the workflow.",
     "The Python requirement may be violated.",
     "the requirement holds. also, os_match is unknown. the python requirement is violated."],
)
def test_m3_if_may_and_lowercase_do_not_hide_contradictions(mirror, text):
    assert not mirror.validate(_good(mirror) + "\n" + text).valid


@pytest.mark.parametrize(
    "text",
    ["The Python requirement >=3.11 means Python 3.10 would fail.",
     "If CI declared Python 3.10, it would violate the Python requirement.",
     "It is not yet known whether a future CI change could violate the Python requirement.",
     "Tools such as setup-python, e.g. actions/setup-python, satisfy the Python requirement here."],
)
def test_m3_ordinary_hypotheticals_and_abbreviations_pass(mirror, text):
    result = mirror.validate(_good(mirror) + "\n" + text)
    assert result.valid, result.violations


# ── M5: deterministic fallback ───────────────────────────────────────────────


def test_m5_fallback_includes_conflict_sources_and_violating_values(conflict):
    fallback = _safe_fallback(conflict.compat, conflict.bundle)
    assert ".github/workflows/a.yml" in fallback and ".github/workflows/b.yml" in fallback
    assert "CI value 3.9 violates the requirement (.github/workflows/b.yml:setup-python)" in fallback
    assert "CI value 3.12 satisfies the requirement" in fallback


def test_m5_fallback_lists_unknown_checks(mirror):
    fallback = _safe_fallback(mirror.compat, mirror.bundle)
    assert "Checks that could not be established:" in fallback
    assert "python_declaration_version_match = unknown" in fallback
    assert "No evidence was recorded for:" in fallback and "os_match" in fallback


def test_m5_node_only_fallback_has_no_python_line(tmp_path):
    _write(tmp_path, "package.json", '{"engines": {"node": ">=18"}}')
    _write(tmp_path, ".github/workflows/ci.yml", _workflow(node="20"))
    repo = Repo(tmp_path)
    fallback = _safe_fallback(repo.compat, repo.bundle)
    assert "python" not in fallback.lower()
    assert "node_requirement_violation = 0 (passed)" in fallback
    assert "package.json" in fallback


def test_m5_fallback_without_fingerprints_is_coherent():
    compat = {"features": {"python_requirement_violation": 0}, "statuses": {"runtime": "unknown"}}
    fallback = _safe_fallback(compat)
    assert "python_requirement_violation = 0 (passed)" in fallback
    assert "(0)" not in fallback
    assert "No runtime was observed" in fallback
    assert "could not produce a grounded explanation" in _safe_fallback(None)


def test_m5_fallback_content_is_derived_from_bundle(mirror):
    fallback = _safe_fallback(mirror.compat, mirror.bundle)
    for check in mirror.bundle["checks"]:
        assert check["feature"] in fallback
    for status, value in mirror.bundle["statuses"].items():
        assert f"{status} compatibility status : {value}" in fallback


# ── M6: path validation ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "claim",
    ["The Makefile pins Python 3.9.", "Jenkinsfile sets Python 3.9.",
     "See .github/workflows/ci for the job.", "The Procfile runs the app."],
)
def test_m6_fabricated_extensionless_paths(mirror, claim):
    assert "cites path" in _invalid(mirror.validate(_good(mirror) + "\n" + claim))


@pytest.mark.parametrize(
    "claim",
    ["Workflows live under .github/workflows/ in this repository.",
     "The workflow uses actions/setup-python@v5.",
     "Node.js is not used by this check.",
     "The Dockerfile base image is python:3.11-slim.",
     "See reprolens.yml for the setup-python step."],
)
def test_m6_legitimate_paths_and_terms_pass(mirror, claim):
    result = mirror.validate(_good(mirror) + "\n" + claim)
    assert result.valid, result.violations


def test_m6_contexts_beyond_prompt_window_are_not_citable(mirror):
    contexts = [{"source": f"src/file_{i}.py", "text": "python"} for i in range(6)]
    assert mirror.validate(_good(mirror) + "\nSee src/file_4.py.", contexts=contexts).valid
    assert "src/file_5.py" in _invalid(
        mirror.validate(_good(mirror) + "\nSee src/file_5.py.", contexts=contexts)
    )


# ── Integration: disabled LLM, lexical fallback, orchestrator wiring ────────


class _GoodLLM:
    provider, model = "mock", "deterministic"

    def generate(self, prompt):
        import json
        header = "A. AUTHORITATIVE STRUCTURED EVIDENCE (JSON):\n"
        start = prompt.index(header) + len(header)
        evidence = json.loads(prompt[start:prompt.index("\n\nB. RETRIEVED REPOSITORY CONTEXT")])
        ids = {(f["section"], f["field"]): f["id"] for f in evidence["citable_fingerprint_evidence"]}
        return (
            f"Answer: Yes. The Python requirement >=3.11 [{ids[('requirements', 'python')]}] "
            f"is satisfied by the CI declaration 3.11 [{ids[('runtime_declarations', 'python')]}].\n"
            "Unknowns and limitations: the executed Python runtime was not observed."
        )


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)


def test_orchestrator_validates_with_question(mirror, monkeypatch):
    monkeypatch.setattr(orchestrator, "LLMService", _GoodLLM)
    result = orchestrator.analyze_repository(
        mirror.root, question=QUESTION, use_sourcegraph=False, use_llm=True
    )
    assert result["llm_validation"] == {"valid": True, "violations": []}
    assert set(result) >= {"explanation", "llm_validation", "llm_metadata", "retrieved_context"}


def test_llm_disabled_path(mirror):
    result = orchestrator.analyze_repository(mirror.root, question=QUESTION,
                                             use_sourcegraph=False, use_llm=False)
    assert result["explanation"] is None and result["llm_validation"] is None


def test_lexical_fallback_path(mirror, monkeypatch):
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "mock-embed")
    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen",
        lambda request, timeout: (_ for _ in ()).throw(urllib.error.URLError("offline")),
    )
    monkeypatch.setattr(orchestrator, "LLMService", _GoodLLM)
    result = orchestrator.analyze_repository(mirror.root, question=QUESTION,
                                             use_sourcegraph=False, use_llm=True)
    assert result["retrieval_status"] == "lexical_fallback"
    assert result["llm_validation"]["valid"] is True
