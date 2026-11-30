"""Phase 3.2 regression tests: validator scope, completeness, attribution, fallback.

The first group replays the 11 verbatim model outputs from the baseline
answer-quality run (tests/data/answer_quality_baseline_outputs.json) against
repositories rebuilt from the evaluation cases, and pins the decision and the
reason for each. The remaining groups pin each correction with minimal
positive and negative examples. All deterministic; no live services.
"""
import json
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import orchestrator
from reprolens.diff import analyze_compatibility
from reprolens.extractor import fingerprint_ci, fingerprint_repository
from reprolens.services.evidence_bundle import build_evidence_bundle
from reprolens.services.evidence_validator import _safe_fallback, validate_explanation

BASELINE = json.loads(
    (Path(__file__).parent / "data" / "answer_quality_baseline_outputs.json").read_text(
        encoding="utf-8"
    )
)["outputs"]

PY_Q = BASELINE["py_pass"]["question"]
NODE_Q = BASELINE["node_pass"]["question"]
SHORT_PY_Q = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions?"
)
OS_Q = "Which operating system does the CI workflow run on?"
RISK_Q = "What is the risk that CI fails because of an environment difference?"
PREDICTION = {"prediction": 0, "risk_score": 0.346, "threshold": 0.5}
PYPROJECT = '[project]\nname = "demo"\nrequires-python = "{req}"\n'


def _workflow(python=None, node=None, runner="ubuntu-22.04") -> str:
    steps = "      - uses: actions/checkout@v4\n"
    if python:
        steps += (f"      - uses: actions/setup-python@v5\n"
                  f"        with:\n          python-version: '{python}'\n")
    if node:
        steps += (f"      - uses: actions/setup-node@v4\n"
                  f"        with:\n          node-version: '{node}'\n")
    return f"jobs:\n  test:\n    runs-on: {runner}\n    steps:\n{steps}"


# Repositories of the evaluation cases. reprolens_self is a synthetic mirror of
# the real repository's relevant files, so fact IDs match the baseline run.
CASE_FILES = {
    "py_pass": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                ".github/workflows/ci.yml": _workflow(python="3.11")},
    "py_violation": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                     ".github/workflows/ci.yml": _workflow(python="3.9")},
    "py_conflict": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                    ".github/workflows/a.yml": _workflow(python="3.12"),
                    ".github/workflows/b.yml": _workflow(python="3.9")},
    "py_dynamic": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                   ".github/workflows/ci.yml": _workflow(python="${{ matrix.python-version }}")},
    "py_no_ci_declaration": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                             ".github/workflows/ci.yml": _workflow()},
    "node_pass": {"package.json": '{"name": "demo", "engines": {"node": ">=18"}}',
                  ".github/workflows/ci.yml": _workflow(node="20")},
    "node_npm_partial": {"package.json": '{"name": "demo", "engines": {"node": "<=20"}}',
                         ".github/workflows/ci.yml": _workflow(node="20.5.0")},
    "docker_role_trap": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                         "Dockerfile": "FROM python:3.12-slim\n",
                         ".github/workflows/ci.yml": _workflow(python="3.11")},
    "os_question": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                    ".github/workflows/ci.yml": _workflow(python="3.11")},
    "risk_question": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                      ".github/workflows/ci.yml": _workflow(python="3.11")},
    "reprolens_self": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                       "Dockerfile": "FROM python:3.11-slim\n",
                       ".github/workflows/reprolens.yml": _workflow(python="3.11", node="22")},
}


class Repo:
    def __init__(self, root: Path):
        self.root = root
        self.dev = fingerprint_repository(root).to_dict()
        self.ci = fingerprint_ci(root).to_dict()
        self.compat = analyze_compatibility(self.dev, self.ci)
        self.bundle = build_evidence_bundle(self.compat, [], self.dev, self.ci)

    def validate(self, text, question=PY_Q, prediction=None):
        return validate_explanation(
            text, self.dev, self.ci, self.compat, [], self.root,
            question=question, prediction=prediction,
        )

    def fallback(self, question=PY_Q, prediction=None):
        return _safe_fallback(self.compat, self.bundle, question, prediction)

    def check_id(self, feature):
        return next(c["id"] for c in self.bundle["checks"] if c["feature"] == feature)


def _build(root: Path, case: str) -> Repo:
    for rel, text in CASE_FILES[case].items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return Repo(root)


@pytest.fixture
def repo(tmp_path):
    return lambda case: _build(tmp_path, case)


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)


def _joined(result) -> str:
    return " | ".join(result.violations)


UNKNOWNS = "\nUnknowns and limitations: no runtime was observed, so the executing version is unknown."

# ── 1. Baseline replay: decision and reason for every evaluated output ──────

# case -> (accepted?, substrings that must appear among the violations)
BASELINE_EXPECTED = {
    "py_pass": (False, ["claims there is no remaining uncertainty"]),
    "py_violation": (True, []),
    "py_conflict": (True, []),
    "py_dynamic": (True, []),
    "py_no_ci_declaration": (False, ["attributes an unknown CI declaration"]),
    "node_pass": (False, ["claims there is no remaining uncertainty"]),
    "node_npm_partial": (False, ["claims there is no remaining uncertainty"]),
    "docker_role_trap": (False, ["claims there is no remaining uncertainty"]),
    # Phase 3.3: claim-scoped. Its certainty is scoped to the recorded CI
    # runner label (user review label: correct); os_match is local-vs-CI.
    "os_question": (True, []),
    "risk_question": (False, ["python_declaration_version_match are unknown",
                              "does not report the prototype risk score"]),
    "reprolens_self": (False, ["CI does not declare a python version",
                               "contradicts the structured evidence"]),
}


@pytest.mark.parametrize("case", sorted(BASELINE_EXPECTED))
def test_baseline_output_decision_and_reason(repo, case):
    accepted, reasons = BASELINE_EXPECTED[case]
    r = repo(case)
    out = BASELINE[case]
    result = r.validate(out["raw_output"], question=out["question"], prediction=PREDICTION)
    assert result.valid is accepted, result.violations
    for reason in reasons:
        assert reason in _joined(result)
    # A and B: the Answer-section-only scope no longer rejects anything.
    assert "does not engage" not in _joined(result)
    assert "does not address the python question" not in _joined(result)


@pytest.mark.parametrize("case", ["os_question", "risk_question", "py_pass", "docker_role_trap"])
def test_content_free_answer_is_rejected(repo, case):
    question = BASELINE[case]["question"]
    assert not repo(case).validate("Answer: x", question=question, prediction=PREDICTION).valid


# ── 2. A/B: citations and topic judged over the complete response ──────────


def test_citations_only_in_evidence_section_are_accepted(repo):
    r = repo("py_violation")
    text = (
        "Answer: No, the Python requirement is not met by GitHub Actions.\n"
        "Evidence:\n- [F1] pyproject.toml:project.requires-python = \">=3.11\"\n"
        "- [F2] .github/workflows/ci.yml:setup-python = \"3.9\"\n"
        "How it was determined: [C8] python_requirement_violation = 1 (outcome: failed)."
        + UNKNOWNS
    )
    assert r.validate(text).valid, r.validate(text).violations


def test_bare_unknown_answer_with_python_discussed_later_is_accepted(repo):
    r = repo("py_dynamic")
    text = (
        "Answer: Unknown.\n"
        "Evidence:\n- [F1] requires-python = \">=3.11\"\n"
        "How it was determined: [C8] python_requirement_violation is unknown because the "
        "CI value is a matrix expression." + UNKNOWNS
    )
    assert r.validate(text).valid, r.validate(text).violations


def test_yes_no_question_still_needs_a_direct_lead(repo):
    r = repo("py_pass")
    text = (
        "Answer: The CI Python declaration 3.11 [F2] satisfies the requirement >=3.11 [F1]; "
        "python_requirement_violation = 0." + UNKNOWNS
    )
    assert "does not begin with Yes, No or Unknown" in _joined(r.validate(text))
    assert r.validate("Answer: Yes. " + text[len("Answer: "):]).valid


def test_lead_must_be_first_even_when_topic_is_elsewhere(repo):
    r = repo("py_pass")
    text = "Evidence: [F1] >=3.11 and [F2] 3.11.\nAnswer: Yes." + UNKNOWNS
    assert "does not begin with a direct 'Answer:'" in _joined(r.validate(text))


def test_factual_question_answer_with_cited_value_is_accepted(repo):
    r = repo("os_question")
    text = (
        "Answer: The CI workflow is configured to run on ubuntu-22.04 [F3].\n"
        "Unknowns and limitations: os_match is unknown because the local OS was not recorded."
    )
    assert r.validate(text, question=OS_Q).valid, r.validate(text, question=OS_Q).violations


def test_factual_question_unknown_answer_needs_nothing_known(repo):
    r = repo("os_question")
    # The CI runner is recorded, so a bare "Unknown" does not answer the question.
    assert "does not answer the question" in _joined(r.validate("Answer: Unknown.", question=OS_Q))


# ── 3. Gap 1: claims that nothing is uncertain ──────────────────────────────

_GOOD_PASS = (
    "Answer: Yes. The CI Python declaration 3.11 [F2] satisfies the requirement >=3.11 [F1]; "
    "python_requirement_violation = 0."
)


@pytest.mark.parametrize(
    "tail",
    [
        "\nUnknowns and limitations: None identified.",
        "\nUnknowns and limitations: - None.",
        "\nUnknowns and limitations: N/A",
        "\nThere are no unknowns or limitations.",
        "\nNo remaining uncertainty.",
        "\nThe requirement is fully verified.",
        "\nAll relevant evidence is provided and matches.",
        UNKNOWNS + "\nVerification steps: None required.",
        UNKNOWNS + "\nVerification steps: Not applicable.",
        UNKNOWNS + "\nNo additional verification steps are necessary.",
    ],
)
def test_no_uncertainty_claims_are_rejected_when_evidence_is_unknown(repo, tail):
    result = repo("py_pass").validate(_GOOD_PASS + tail, question=SHORT_PY_Q)
    assert "claims there is no remaining uncertainty" in _joined(result)


@pytest.mark.parametrize(
    "tail",
    [
        UNKNOWNS,
        "\nUnknowns and limitations: no runtime was observed; there are no unknown "
        "CI values beyond python_declaration_version_match, which is unknown.",
        "\nUnknowns and limitations: python_declaration_version_match is unknown.",
    ],
)
def test_genuine_uncertainty_statements_are_accepted(repo, tail):
    result = repo("py_pass").validate(_GOOD_PASS + tail, question=PY_Q)
    assert result.valid, result.violations


def test_requested_uncertainty_must_be_stated(repo):
    r = repo("py_pass")
    assert "does not state what is unknown" in _joined(r.validate(_GOOD_PASS, question=PY_Q))
    # Not requested: omission alone is not a violation.
    assert r.validate(_GOOD_PASS, question=SHORT_PY_Q).valid


def test_no_uncertainty_claim_checked_without_a_question(repo):
    result = repo("py_pass").validate(_GOOD_PASS + "\nNo unknowns.", question=None)
    assert "claims there is no remaining uncertainty" in _joined(result)


# ── 4. Gap 2: risk questions report the recorded score ──────────────────────

_RISK_BASE = (
    "Answer: The prototype prediction class is 0 (lower-risk class); {score}. The "
    "benchmark score is not a calibrated real-world probability.\n"
    "Unknowns and limitations: os_match, architecture_match and libc_match are unknown."
)


@pytest.mark.parametrize("score", ["the risk score is 0.346", "risk score 0.35", "a score of 34.6%"])
def test_risk_answer_with_recorded_score_is_accepted(repo, score):
    result = repo("risk_question").validate(
        _RISK_BASE.format(score=score), question=RISK_Q, prediction=PREDICTION
    )
    assert result.valid, result.violations


def test_risk_answer_without_score_is_rejected(repo):
    text = _RISK_BASE.format(score="the risk is unknown")
    result = repo("risk_question").validate(text, question=RISK_Q, prediction=PREDICTION)
    assert "does not report the prototype risk score (0.346)" in _joined(result)


def test_wrong_risk_score_is_rejected(repo):
    text = _RISK_BASE.format(score="the risk score is 0.62")
    result = repo("risk_question").validate(text, question=RISK_Q, prediction=PREDICTION)
    assert "states a risk score of 0.62" in _joined(result)


def test_wrong_prediction_class_is_rejected(repo):
    text = _RISK_BASE.format(score="the risk score is 0.346, so the repository is in the higher-risk class")
    result = repo("risk_question").validate(text, question=RISK_Q, prediction=PREDICTION)
    assert "wrong prediction class" in _joined(result)


def test_risk_checks_need_the_prediction_argument(repo):
    # Backward compatibility: without a prediction the score cannot be required.
    text = _RISK_BASE.format(score="the risk is low")
    assert "risk score" not in _joined(repo("risk_question").validate(text, question=RISK_Q))


# ── 5. Gap 3: check IDs, outcomes and values against the bundle ─────────────


def test_check_id_paired_with_another_feature_is_rejected(repo):
    r = repo("py_pass")
    decl = r.check_id("python_declaration_version_match")
    text = _GOOD_PASS + f"\nHow it was determined: [{decl}] python_requirement_violation passed." + UNKNOWNS
    assert f"attributes [{decl}] to python_requirement_violation" in _joined(r.validate(text))


def test_check_id_with_wrong_value_is_rejected(repo):
    r = repo("py_pass")
    req = r.check_id("python_requirement_violation")
    text = _GOOD_PASS + f"\n[{req}] = 1." + UNKNOWNS
    assert f"gives [{req}] the value 1" in _joined(r.validate(text))


def test_named_unknown_check_described_as_passing_is_rejected(repo):
    # The baseline risk answer: the explicit name decides, not the related check.
    r = repo("py_pass")
    decl = r.check_id("python_declaration_version_match")
    text = _GOOD_PASS + (
        f"\nThe check python_declaration_version_match [{decl}] indicates that the CI "
        "Python declaration satisfies the project requirement." + UNKNOWNS
    )
    assert "python_declaration_version_match are unknown" in _joined(r.validate(text))


def test_correct_check_attribution_is_accepted(repo):
    r = repo("py_pass")
    req, decl = r.check_id("python_requirement_violation"), r.check_id("python_declaration_version_match")
    text = _GOOD_PASS + (
        f"\nHow it was determined: [{req}] python_requirement_violation = 0 (outcome: passed); "
        f"python_declaration_version_match [{decl}] is unknown." + UNKNOWNS
    )
    assert r.validate(text).valid, r.validate(text).violations


def test_per_value_conflict_sentences(repo):
    r = repo("py_conflict")
    base = (
        "Answer: No. At least one recorded CI workflow declares a Python version that "
        "violates the requirement >=3.11; python_requirement_violation = 1.\n"
    )
    good = base + (
        "Evidence: CI value 3.12 satisfies the requirement (.github/workflows/a.yml:setup-python). "
        "CI value 3.9 violates the requirement (.github/workflows/b.yml:setup-python)." + UNKNOWNS
    )
    assert r.validate(good).valid, r.validate(good).violations
    wrong = base + "Evidence: CI value 3.9 satisfies the requirement." + UNKNOWNS
    assert not r.validate(wrong).valid


def test_false_claim_that_ci_declares_no_version_is_rejected(repo):
    r = repo("reprolens_self")
    text = _GOOD_PASS.replace("[F2]", "[F3]") + (
        "\nGitHub Actions does not explicitly specify a Python version." + UNKNOWNS
    )
    assert "CI does not declare a python version, but CI declares 3.11" in _joined(r.validate(text))


@pytest.mark.parametrize(
    "case, sentence",
    [
        ("py_no_ci_declaration", "No Python version is declared in GitHub Actions."),
        ("py_dynamic", "GitHub Actions does not specify a literal Python version; it uses a matrix."),
        ("py_pass", "pyproject.toml does not declare a CI Python version; it states a constraint."),
        ("py_pass", "If CI did not specify a Python version, the check would be unknown."),
    ],
)
def test_true_or_hypothetical_absence_statements_are_accepted(repo, case, sentence):
    result = repo(case).validate("Answer: Unknown.\n" + sentence, question=None)
    assert "CI does not declare" not in _joined(result)


def test_invented_reason_for_unknown_declaration_is_rejected(repo):
    result = repo("py_no_ci_declaration").validate(
        "Answer: Unknown.\nThe Python version configured in GitHub Actions is not known "
        "because no runtime was observed.", question=None,
    )
    assert "attributes an unknown CI declaration" in _joined(result)


def test_unobserved_executed_runtime_reason_is_accepted(repo):
    result = repo("py_pass").validate(
        "Answer: Yes.\nThe declared version is 3.11, but the version that actually runs "
        "is unknown because no runtime was observed.", question=None,
    )
    assert "attributes an unknown CI declaration" not in _joined(result)


# ── 6. Verification recommendations are not factual claims ─────────────────


@pytest.mark.parametrize(
    "step",
    [
        "Verification steps: Verify that Python 3.11 is installed.",
        "Verification steps: Record the actual local runtime and compare it with the CI "
        "runtime to determine if there are any OS, architecture, or libc differences.",
        "Verification steps:\n- Check whether the installed interpreter satisfies >=3.11.",
    ],
)
def test_verification_instructions_are_not_claims(repo, step):
    result = repo("py_pass").validate(_GOOD_PASS + UNKNOWNS + "\n" + step, question=SHORT_PY_Q)
    assert result.valid, result.violations


def test_factual_claim_inside_verification_section_is_still_checked(repo):
    text = _GOOD_PASS + UNKNOWNS + "\nVerification steps: Python 3.9 is installed in CI."
    assert "described as observed" in _joined(repo("py_pass").validate(text)) or \
        "describes a runtime version as observed" in _joined(repo("py_pass").validate(text))


# ── 7. Gap 4: fallback answers the question directly ────────────────────────


@pytest.mark.parametrize(
    "case, question, lead",
    [
        ("py_pass", PY_Q, "Answer: Yes."),
        ("py_violation", PY_Q, "Answer: No."),
        ("py_conflict", PY_Q, "Answer: No."),
        ("py_dynamic", PY_Q, "Answer: Unknown."),
        ("py_no_ci_declaration", PY_Q, "Answer: Unknown."),
        ("node_npm_partial", NODE_Q, "Answer: Yes."),
        ("py_violation", "Does the CI Python version violate the requirement?", "Answer: Yes."),
    ],
)
def test_fallback_leads_with_direct_answer(repo, case, question, lead):
    assert repo(case).fallback(question).startswith(lead)


def test_fallback_names_violating_value_under_conflict(repo):
    text = repo("py_conflict").fallback()
    assert "CI value 3.9 violates the requirement" in text.splitlines()[0]


def test_fallback_explains_unknowns(repo):
    first = repo("py_dynamic").fallback().splitlines()[0]
    assert "could not be established" in first and "python_requirement_violation" in first


def test_fallback_for_factual_and_risk_questions(repo):
    assert "ubuntu-22.04" in repo("os_question").fallback(OS_Q).split("ReproLens generated")[0]
    risk = repo("risk_question").fallback(RISK_Q, PREDICTION)
    answer = risk.split("ReproLens generated")[0]
    assert "0.346" in answer and "not a calibrated" in answer and "lower-risk class" in answer


def test_fallback_without_question_is_unchanged(repo):
    text = repo("py_pass").fallback(question=None)
    assert text.startswith("ReproLens generated an explanation that could not be fully validated")
    assert "Answer:" not in text


@pytest.mark.parametrize("case", sorted(BASELINE_EXPECTED))
def test_fallback_passes_its_own_validation(repo, case):
    r = repo(case)
    question = BASELINE[case]["question"]
    text = r.fallback(question, PREDICTION)
    result = r.validate(text, question=question, prediction=PREDICTION)
    assert result.valid, result.violations


# ── 8. Orchestrator passes the prediction through ───────────────────────────


class _NoScoreLLM:
    provider = "mock"
    model = "mock"

    def generate(self, prompt):
        return (
            "Answer: The risk is unknown because os_match is unknown.\n"
            "Unknowns and limitations: os_match, architecture_match and libc_match are unknown."
        )


def test_orchestrator_rejects_risk_answer_without_score(repo, monkeypatch):
    r = repo("risk_question")
    monkeypatch.setattr(orchestrator, "LLMService", _NoScoreLLM)
    result = orchestrator.analyze_repository(
        r.root, question=RISK_Q, use_sourcegraph=False, use_llm=True
    )
    score = result["prediction"]["risk_score"]
    assert result["llm_validation"]["valid"] is False
    assert any("risk score" in v for v in result["llm_validation"]["violations"])
    assert result["explanation"].startswith("Answer: The prototype prediction class")
    assert str(score) in result["explanation"]
