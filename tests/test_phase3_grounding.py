"""Phase 3 regression tests: evidence hierarchy, validation, question-awareness.

All model output is mocked deterministically; no live LLM or embedding
service is required.
"""
import json
import sys
import textwrap
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import orchestrator
from reprolens.diff import analyze_compatibility
from reprolens.extractor import fingerprint_ci, fingerprint_repository
from reprolens.services.evidence_bundle import build_evidence_bundle, check_outcome
from reprolens.services.evidence_validator import validate_explanation
from reprolens.services.llm_service import grounded_prompt, question_concerns_prediction

REFERENCE_QUESTION = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions? Identify the supporting evidence and "
    "explain any remaining uncertainty."
)
PREDICTION = {"prediction": 0, "risk_score": 0.346, "threshold": 0.5}


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")


def _workflow(version: str) -> str:
    return f"""\
    jobs:
      test:
        runs-on: ubuntu-22.04
        steps:
          - uses: actions/setup-python@v5
            with:
              python-version: '{version}'
    """


def _reference_repo(root: Path) -> None:
    """Mirror of the ReproLens layout, including the known contamination."""
    _write(root, "pyproject.toml", '[project]\nname = "demo"\nrequires-python = ">=3.11"\n')
    _write(root, ".github/workflows/reprolens.yml", _workflow("3.11"))
    _write(root, "tests/fixtures/.github/workflows/ci.yml", _workflow("3.9"))
    _write(
        root,
        "tests/test_grounding.py",
        "# os_match: 0 python requirement pyproject.toml GitHub Actions ci.yml\n" * 20,
    )


def _analysis(root: Path) -> dict:
    dev = fingerprint_repository(root).to_dict()
    ci = fingerprint_ci(root).to_dict()
    return {"dev": dev, "ci": ci, "compatibility": analyze_compatibility(dev, ci)}


def _authoritative(prompt: str) -> dict:
    header = "A. AUTHORITATIVE STRUCTURED EVIDENCE (JSON):\n"
    start = prompt.index(header) + len(header)
    return json.loads(prompt[start:prompt.index("\n\nB. RETRIEVED REPOSITORY CONTEXT")])


def _ids(evidence: dict) -> dict:
    facts = {
        (f["fingerprint"], f["section"], f["field"]): f["id"]
        for f in evidence["citable_fingerprint_evidence"]
    }
    checks = {c["feature"]: c["id"] for c in evidence["compatibility_checks"]}
    return {"facts": facts, "checks": checks}


def _reference_answer(evidence: dict, workflow=".github/workflows/reprolens.yml") -> str:
    ids = _ids(evidence)
    req = ids["facts"][("repository", "requirements", "python")]
    decl = ids["facts"][("ci", "runtime_declarations", "python")]
    check = ids["checks"]["python_requirement_violation"]
    return (
        f"Answer: Yes. The Python requirement >=3.11 declared in pyproject.toml [{req}] "
        f"is satisfied by the Python version 3.11 configured in GitHub Actions [{decl}]; "
        f"python_requirement_violation = 0 [{check}].\n"
        "Evidence:\n"
        f"- [{req}] requires-python = \">=3.11\" from `pyproject.toml:project.requires-python`.\n"
        f"- [{decl}] python-version 3.11 from `{workflow}:setup-python`.\n"
        f"- [{check}] python_requirement_violation = 0.\n"
        "How it was determined: ReproLens compared the declared CI version with the "
        "constraint using PEP 440 rules; 3.11 stands for its newest patch release.\n"
        "Unknowns and limitations: No runtime was observed, so this does not prove "
        "that the Python runtime that actually executes locally or in CI is 3.11. "
        "This is an interpretation of declared configuration only.\n"
        "Verification steps: run `python --version` locally and inspect the "
        "setup-python step log in CI."
    )


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)


# ── Evidence hierarchy and prompt structure ──────────────────────────────────


def test_reference_prompt_separates_evidence_tiers(tmp_path):
    _reference_repo(tmp_path)
    a = _analysis(tmp_path)
    prompt = grounded_prompt(
        REFERENCE_QUESTION, a["compatibility"], PREDICTION, [], a["dev"], a["ci"]
    )
    order = [
        prompt.index(marker)
        for marker in (
            "EVIDENCE HIERARCHY", "\nQUESTION:\n",
            "\nA. AUTHORITATIVE STRUCTURED EVIDENCE (JSON):\n",
            "\nB. RETRIEVED REPOSITORY CONTEXT (JSON",
            "\nPROTOTYPE PREDICTION (", "\nRESPONSE FORMAT",
        )
    ]
    assert order == sorted(order)
    evidence = _authoritative(prompt)
    facts = evidence["citable_fingerprint_evidence"]
    requirement = next(f for f in facts if f["section"] == "requirements")
    declaration = next(f for f in facts if f["section"] == "runtime_declarations")
    assert requirement["value"] == ">=3.11"
    assert requirement["sources"] == ["pyproject.toml:project.requires-python"]
    assert declaration["value"] == "3.11"
    assert declaration["sources"] == [".github/workflows/reprolens.yml:setup-python"]
    check = next(
        c for c in evidence["compatibility_checks"]
        if c["feature"] == "python_requirement_violation"
    )
    assert check["value"] == 0 and check["outcome"] == "passed"
    assert check["inputs"] == [requirement["id"], declaration["id"]]
    assert evidence["observed_runtimes_recorded"] is False
    # Fixture workflows never become authoritative evidence.
    assert "tests/fixtures" not in json.dumps(evidence)
    # The question is not about the prediction: it must not be forced in.
    assert "Do not mention the prediction class or risk score" in prompt


def test_prompt_ends_with_question_and_relevant_checks(tmp_path):
    _reference_repo(tmp_path)
    a = _analysis(tmp_path)
    prompt = grounded_prompt(
        REFERENCE_QUESTION, a["compatibility"], PREDICTION, [], a["dev"], a["ci"]
    )
    tail = prompt[prompt.index("CHECKS MOST RELEVANT TO THE QUESTION:"):]
    assert "python_requirement_violation = 0 (outcome: passed)" in tail
    assert "os_match" not in tail  # the question names no platform term
    assert prompt.rstrip().endswith(REFERENCE_QUESTION)
    # Instructions about the prediction live in RULES, not at the end.
    assert prompt.index("Do not mention the prediction") < prompt.index("RESPONSE FORMAT")


def test_focus_block_omitted_when_question_names_no_runtime():
    prompt = grounded_prompt(
        "Summarise the analysis.",
        {"features": {"python_requirement_violation": 0}, "statuses": {}},
        PREDICTION,
        [],
    )
    assert "CHECKS MOST RELEVANT TO THE QUESTION" not in prompt


def test_prediction_section_requested_only_for_risk_questions():
    compat = {"features": {}, "statuses": {}}
    risk = grounded_prompt("What is the failure risk?", compat, PREDICTION, [])
    factual = grounded_prompt(REFERENCE_QUESTION, compat, PREDICTION, [])
    assert "add a 'Prediction:' section" in risk
    assert "add a 'Prediction:' section" not in factual
    assert question_concerns_prediction(None) is True


@pytest.mark.parametrize(
    "feature, value, expected",
    [
        ("python_requirement_violation", 0, "passed"),
        ("python_requirement_violation", 1, "failed"),
        ("python_requirement_violation", None, "unknown"),
        ("os_match", 1, "passed"),
        ("os_match", 0, "failed"),
        ("os_match", None, "unknown"),
        ("required_env_missing", 0, "passed"),
        ("node_declaration_major_difference", 0, "passed"),
        ("node_declaration_major_difference", 2, "failed"),
        ("python_requirement_violation", True, "unknown"),
    ],
)
def test_check_outcome_polarity(feature, value, expected):
    assert check_outcome(feature, value) == expected


def test_retrieved_test_context_is_labelled_supplementary():
    prompt = grounded_prompt(
        REFERENCE_QUESTION,
        {"features": {}, "statuses": {}},
        PREDICTION,
        [{"source": "tests/fixtures/ci.yml", "text": "python-version: '3.9'",
          "score": 1.0, "retrieval_method": "lexical"}],
    )
    assert '"source_type": "test"' in prompt
    assert "values do not establish active configuration" in prompt
    assert '"retrieval_method": "lexical"' in prompt
    assert "Retrieved context never overrides category A" in prompt


# ── Validation of generated text ─────────────────────────────────────────────


@pytest.fixture
def reference(tmp_path):
    _reference_repo(tmp_path)
    a = _analysis(tmp_path)
    prompt = grounded_prompt(
        REFERENCE_QUESTION, a["compatibility"], PREDICTION, [], a["dev"], a["ci"]
    )
    a["evidence"] = _authoritative(prompt)
    a["root"] = tmp_path
    return a


def _validate(a, text, contexts=(), question=REFERENCE_QUESTION):
    return validate_explanation(
        text, a["dev"], a["ci"], a["compatibility"], list(contexts),
        repo_root=a["root"], question=question,
    )


def test_reference_answer_is_accepted(reference):
    result = _validate(reference, _reference_answer(reference["evidence"]))
    assert result.valid, result.violations


def test_nonexistent_workflow_path_is_rejected(reference):
    text = _reference_answer(reference["evidence"], workflow=".github/workflows/ci.yml")
    result = _validate(reference, text)
    assert not result.valid
    assert any(".github/workflows/ci.yml" in v for v in result.violations)


def test_unknown_evidence_id_is_rejected(reference):
    text = _reference_answer(reference["evidence"]) + " See also [F99]."
    result = _validate(reference, text)
    assert any("[F99]" in v for v in result.violations)


def test_test_context_cannot_be_presented_as_configuration(reference):
    contexts = [{"source": "tests/fixtures/.github/workflows/ci.yml",
                 "text": "python-version: '3.9'"}]
    bad = (
        _reference_answer(reference["evidence"])
        + "\nThe workflow tests/fixtures/.github/workflows/ci.yml [R1] configures Python 3.9."
    )
    result = _validate(reference, bad, contexts)
    assert any("test or fixture context" in v for v in result.violations)

    disclaimed = (
        _reference_answer(reference["evidence"])
        + "\nA test fixture [R1] uses Python 3.9 but does not establish the active configuration."
    )
    assert _validate(reference, disclaimed, contexts).valid


@pytest.mark.parametrize(
    "claim",
    ["os_match = 0", "os_match is 1", "os_match: 0", "The OS environments differ (os_match)."],
)
def test_null_os_match_cannot_become_definite(reference, claim):
    result = _validate(reference, _reference_answer(reference["evidence"]) + "\n" + claim)
    assert not result.valid
    assert any("os_match" in v for v in result.violations)


def test_null_os_match_may_be_reported_as_unknown(reference):
    text = _reference_answer(reference["evidence"]) + "\nos_match is unknown."
    assert _validate(reference, text).valid


@pytest.mark.parametrize(
    "replacement",
    [
        "is violated by",
        "is not satisfied by",
        "is incompatible with",
    ],
)
def test_passed_check_cannot_be_described_as_mismatch(reference, replacement):
    text = _reference_answer(reference["evidence"]).replace("is satisfied by", replacement)
    result = _validate(reference, text)
    assert any("python_requirement_violation passed" in v for v in result.violations)


def test_passed_check_numeric_contradiction_is_rejected(reference):
    text = _reference_answer(reference["evidence"]).replace(
        "python_requirement_violation = 0 [", "python_requirement_violation = 1 ["
    )
    result = _validate(reference, text)
    assert any("claims value 1" in v for v in result.violations)


def test_failed_check_cannot_be_described_as_success(tmp_path):
    _write(tmp_path, "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path, ".github/workflows/ci.yml", _workflow("3.9"))
    a = _analysis(tmp_path)
    assert a["compatibility"]["features"]["python_requirement_violation"] == 1
    for text in (
        "Answer: The Python requirement >=3.11 is satisfied by the CI declaration.",
        "Answer: The Python requirement is met; python_requirement_violation = 0.",
    ):
        result = validate_explanation(
            text, a["dev"], a["ci"], a["compatibility"], [], tmp_path,
            question=REFERENCE_QUESTION,
        )
        assert not result.valid, text
    good = (
        "Answer: No. The CI declaration 3.9 violates the Python requirement >=3.11; "
        "python_requirement_violation = 1.\n"
        "Unknowns and limitations: no runtime was observed, so the executing version is unknown."
    )
    assert validate_explanation(
        good, a["dev"], a["ci"], a["compatibility"], [], tmp_path,
        question=REFERENCE_QUESTION,
    ).valid


@pytest.mark.parametrize(
    "claim",
    [
        "The observed Python runtime is 3.11.",
        "Python 3.11 is installed locally.",
        "The local runtime is 3.11.",
    ],
)
def test_declarations_cannot_be_described_as_observed_runtimes(reference, claim):
    result = _validate(reference, _reference_answer(reference["evidence"]) + "\n" + claim)
    assert any("observed" in v for v in result.violations)


def test_runtime_disclaimer_is_accepted(reference):
    text = (
        _reference_answer(reference["evidence"])
        + "\nThe actual local Python runtime was not observed."
    )
    assert _validate(reference, text).valid


# Verbatim output of the second live qwen2.5-coder:7b run on this repository.
LIVE_OUTPUT_RUN_2 = """**Answer:** The Python requirement declared in `pyproject.toml` matches the Python version configured in GitHub Actions. The evidence for this is that the `requires-python` field in `pyproject.toml` specifies `">=3.11"`, which aligns with the Python version used in the GitHub Actions workflow.

**Evidence:**
- [F1] `pyproject.toml` specifies `requires-python = ">=3.11"`.
- [F5] The GitHub Actions workflow uses `python:3.11-slim` as the base image.

**How it was determined:**
- The check `python_declaration_version_match` compares the repository and CI Python declarations as written. Since both specify Python 3.11 or higher, the outcome is unknown due to missing inputs.
- The check `python_requirement_violation` verifies that every recorded CI Python declaration satisfies the project requirement. Since there are no violations, the outcome is passed.

**Unknowns and limitations:**
- The outcome of `python_declaration_version_match` is unknown because the local runtime version is not observed. This requires recording an unknown local runtime and comparing it with CI to determine if it matches the required version.

**Verification steps:**
- Record the local Python version by running `python --version` in your local environment.
- Compare the recorded local version with the CI version (`python:3.11-slim`) to ensure they match.
"""


@pytest.fixture
def mirrored(tmp_path):
    """Fixture whose fact IDs mirror the ReproLens repository's."""
    _write(tmp_path, "pyproject.toml", '[project]\nname = "demo"\nrequires-python = ">=3.11"\n')
    _write(tmp_path, "Dockerfile", "FROM python:3.11-slim\n")
    _write(tmp_path, ".github/workflows/reprolens.yml", """\
    jobs:
      reprolens:
        runs-on: ubuntu-22.04
        steps:
          - uses: actions/setup-python@v5
            with:
              python-version: '3.11'
          - uses: actions/setup-node@v4
            with:
              node-version: '22'
    """)
    a = _analysis(tmp_path)
    a["root"] = tmp_path
    facts = {f["id"]: f["field"] for f in build_evidence_bundle(
        a["compatibility"], [], a["dev"], a["ci"])["facts"]}
    assert facts["F2"] == "docker_base_image" and facts["F5"] == "ci_runner"
    return a


def test_live_output_misattributing_dockerfile_image_is_rejected(mirrored):
    result = _validate(mirrored, LIVE_OUTPUT_RUN_2)
    assert not result.valid
    assert any(
        "'python:3.11-slim' to [F5]" in v and "[F2]" in v for v in result.violations
    )
    # The imperative verification step is not mistaken for an observation.
    assert not any("observed" in v for v in result.violations)


def test_correct_fact_value_binding_is_accepted(mirrored):
    text = (
        "Answer: Yes. The Python requirement `>=3.11` [F1] is satisfied by the CI "
        "declaration `3.11` [F3].\n"
        "- [F2] The Dockerfile base image is `python:3.11-slim`.\n"
        "Unknowns and limitations: no runtime was observed, so the executing version is unknown."
    )
    assert _validate(mirrored, text).valid


@pytest.mark.parametrize(
    "step",
    [
        "- Record the local Python version 3.11 by running `python --version`.",
        "- Compare the local runtime with Python 3.11 from CI.",
        "1. Install Python 3.11 locally and rerun the tests.",
    ],
)
def test_imperative_verification_steps_are_not_observation_claims(reference, step):
    text = _reference_answer(reference["evidence"]) + "\n" + step
    assert _validate(reference, text).valid


# ── Conflicting workflow declarations ────────────────────────────────────────


@pytest.fixture
def conflict(tmp_path):
    _write(tmp_path, "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path, ".github/workflows/a.yml", _workflow("3.12"))
    _write(tmp_path, ".github/workflows/b.yml", _workflow("3.9"))
    a = _analysis(tmp_path)
    a["root"] = tmp_path
    return a


def test_conflict_check_reports_per_value_results(conflict):
    bundle = build_evidence_bundle(conflict["compatibility"], [], conflict["dev"], conflict["ci"])
    check = next(c for c in bundle["checks"] if c["feature"] == "python_requirement_violation")
    assert check["outcome"] == "failed"
    assert check["meaning"].startswith("At least one recorded CI python declaration")
    assert "1 of 2" in check["meaning"]
    assert [(p["ci_value"], p["result"]) for p in check["per_ci_value"]] == [
        ("3.12", "satisfies"), ("3.9", "violates"),
    ]
    declaration = next(f for f in bundle["facts"] if f["section"] == "runtime_declarations")
    assert declaration["conflict"] is True and "value" not in declaration


def test_conflict_universal_wording_is_rejected(conflict):
    for text in (
        "Answer: All CI workflows declare a Python version that violates the requirement.",
        "Answer: Every workflow satisfies the Python requirement.",
    ):
        result = _validate(conflict, text)
        assert not result.valid, text


def test_conflict_at_least_one_wording_is_accepted(conflict):
    text = (
        "Answer: No. At least one recorded CI workflow declares a Python version "
        "(3.9, in .github/workflows/b.yml) that violates the requirement >=3.11; "
        "python_requirement_violation = 1.\n"
        "Unknowns and limitations: no runtime was observed, so the executing version is unknown."
    )
    result = _validate(conflict, text)
    assert result.valid, result.violations


# ── Question awareness ───────────────────────────────────────────────────────


def test_answer_must_come_first(reference):
    text = _reference_answer(reference["evidence"]).replace("Answer: ", "", 1)
    result = _validate(reference, text)
    assert any("does not begin with a direct 'Answer:'" in v for v in result.violations)


def test_prediction_verdict_must_not_lead_factual_answer(reference):
    text = _reference_answer(reference["evidence"]).replace(
        "Answer: Yes.", "Answer: The prototype prediction class is 0 (lower-risk class). Yes."
    )
    result = _validate(reference, text)
    assert any("prototype prediction" in v for v in result.violations)


def test_prediction_may_lead_when_question_asks_for_it(reference):
    text = "Answer: The prototype prediction class is 0 (lower-risk class); risk score 0.346."
    assert _validate(reference, text, question="What is the failure risk?").valid


def test_answer_must_address_the_asked_runtime(reference):
    text = "Answer: The repository contains a Dockerfile-free layout.\nEvidence: none."
    result = _validate(reference, text)
    assert any("python question" in v for v in result.violations)


def test_question_checks_are_skipped_without_question(reference):
    # Free-form validation (no question) keeps the previous contract.
    assert validate_explanation(
        "The requirement is met.", reference["dev"], reference["ci"],
        reference["compatibility"], [], reference["root"],
    ).valid


# ── Orchestrator integration ─────────────────────────────────────────────────


class _RecordingLLM:
    provider = "mock"
    model = "deterministic"
    prompts: list = []
    workflow = ".github/workflows/reprolens.yml"

    def generate(self, prompt):
        type(self).prompts.append(prompt)
        return _reference_answer(_authoritative(prompt), workflow=self.workflow)


def test_orchestrator_returns_validated_reference_answer(tmp_path, monkeypatch):
    _reference_repo(tmp_path)
    _RecordingLLM.prompts = []
    monkeypatch.setattr(orchestrator, "LLMService", _RecordingLLM)

    result = orchestrator.analyze_repository(
        tmp_path, question=REFERENCE_QUESTION, use_sourcegraph=False, use_llm=True
    )

    assert result["llm_validation"] == {"valid": True, "violations": []}
    assert result["explanation"].startswith("Answer: Yes.")
    assert result["llm_metadata"] == {"provider": "mock", "model": "deterministic"}
    assert all(
        not c["path"].startswith("tests/") for c in result["retrieved_context"]
    )
    assert REFERENCE_QUESTION in _RecordingLLM.prompts[0]


def test_orchestrator_replaces_fabricated_answer_with_grounded_fallback(tmp_path, monkeypatch):
    _reference_repo(tmp_path)

    class FabricatingLLM(_RecordingLLM):
        workflow = ".github/workflows/ci.yml"

    monkeypatch.setattr(orchestrator, "LLMService", FabricatingLLM)
    result = orchestrator.analyze_repository(
        tmp_path, question=REFERENCE_QUESTION, use_sourcegraph=False, use_llm=True
    )

    assert result["llm_validation"]["valid"] is False
    fallback = result["explanation"]
    assert "could not be fully validated" in fallback
    assert "python_requirement_violation = 0 (passed)" in fallback
    assert "pyproject.toml" in fallback
    assert ".github/workflows/reprolens.yml" in fallback
    assert "No runtime was observed" in fallback
    assert ".github/workflows/ci.yml" not in fallback


def test_default_question_is_a_diagnosis_not_the_retrieval_keywords(tmp_path, monkeypatch):
    _reference_repo(tmp_path)
    _RecordingLLM.prompts = []
    monkeypatch.setattr(orchestrator, "LLMService", _RecordingLLM)
    orchestrator.analyze_repository(tmp_path, use_sourcegraph=False, use_llm=True)
    prompt = _RecordingLLM.prompts[0]
    question = prompt.split("QUESTION:\n", 1)[1].split("\n", 1)[0]
    assert question.startswith("Summarise the environment compatibility")
    assert "add a 'Prediction:' section" in prompt


def test_llm_disabled_path_is_unchanged(tmp_path):
    _reference_repo(tmp_path)
    result = orchestrator.analyze_repository(
        tmp_path, question=REFERENCE_QUESTION, use_sourcegraph=False, use_llm=False
    )
    assert result["llm_status"] == "disabled"
    assert result["explanation"] is None and result["llm_validation"] is None
    assert result["compatibility"]["features"]["python_requirement_violation"] == 0


def test_lexical_fallback_path_with_llm(tmp_path, monkeypatch):
    _reference_repo(tmp_path)
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "mock-embed")

    def offline(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("reprolens.services.rag_service.urllib.request.urlopen", offline)
    monkeypatch.setattr(orchestrator, "LLMService", _RecordingLLM)
    result = orchestrator.analyze_repository(
        tmp_path, question=REFERENCE_QUESTION, use_sourcegraph=False, use_llm=True
    )
    assert result["retrieval_status"] == "lexical_fallback"
    assert result["llm_validation"]["valid"] is True
