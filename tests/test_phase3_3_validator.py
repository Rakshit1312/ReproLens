"""Phase 3.3 regression tests: claim-scoped certainty and question-specific leads.

Every correction is pinned from both sides:

* correctly scoped certainty passes;
* unscoped, vague or residual certainty fails while material unknowns remain;
* an unrelated unknown does not invalidate an established, scoped claim;
* a genuine unknown is never accepted as established;
* a yes/no lead is derived from the check or fact that decides the question,
  and the fallback gives that same lead.

Deterministic; no live services.
"""
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase3_2_validator import (  # noqa: E402  (shared fixtures, not tests)
    BASELINE,
    CASE_FILES,
    OS_Q,
    PREDICTION,
    PYPROJECT,
    SHORT_PY_Q,
    Repo,
    _workflow,
)

NODE_Q = BASELINE["node_pass"]["question"]
DOCKER_Q = BASELINE["docker_role_trap"]["question"]
NOT_OBSERVED = " The actual runtime was not observed."

GOOD_PY = (
    "Answer: Yes. The CI Python declaration 3.11 [F2] satisfies the requirement >=3.11 [F1]; "
    "python_requirement_violation = 0.\n"
)
GOOD_DYNAMIC = (
    "Answer: Unknown. The CI Python value is a matrix expression [F2], so "
    "python_requirement_violation is unknown.\n"
)
GOOD_OS = "Answer: The CI workflow runs on ubuntu-22.04 [F3].\n"
GOOD_NODE = (
    "Answer: Yes. The CI Node declaration 20 [F2] satisfies the Node requirement >=18 [F1]; "
    "node_requirement_violation = 0.\n"
)
NODE_BASE = BASELINE["node_pass"]["raw_output"].split("Unknowns and limitations:")[0]

EXTRA_FILES = {
    "docker39": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                 "Dockerfile": "FROM python:3.9-slim\n",
                 ".github/workflows/ci.yml": _workflow(python="3.11")},
    "below312": {"pyproject.toml": PYPROJECT.format(req=">=3.11,<3.12"),
                 ".github/workflows/ci.yml": _workflow(python="3.11")},
    "windows": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                ".github/workflows/ci.yml": _workflow(python="3.11", runner="windows-latest")},
    # A workflow without runs-on: no CI runner fact is recorded.
    "no_runner": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": "jobs:\n  test:\n    steps:\n"
                                              "      - uses: actions/checkout@v4\n"},
    "dynamic_runner": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                       ".github/workflows/ci.yml": _workflow(python="3.11",
                                                             runner="${{ matrix.os }}")},
}


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)


@pytest.fixture
def repo(tmp_path):
    built = {}

    def build(case):
        if case not in built:
            root = tmp_path / case
            for rel, text in {**CASE_FILES, **EXTRA_FILES}[case].items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(text), encoding="utf-8")
            built[case] = Repo(root)
        return built[case]

    return build


def _check(repo, case, question, text):
    return repo(case).validate(text, question=question, prediction=PREDICTION)


def _joined(result) -> str:
    return " | ".join(result.violations)


# ── 1. Claim scope: established scoped certainty passes ─────────────────────

SCOPED_ACCEPTED = [
    # The user-labelled baseline answer: certainty scoped to the CI OS label,
    # verification reason = the recorded label; os_match is local-vs-CI.
    ("os baseline", "os_question", OS_Q, BASELINE["os_question"]["raw_output"]),
    ("CI OS label", "os_question", OS_Q,
     GOOD_OS + "Unknowns and limitations: No unknowns about the CI operating-system label."),
    ("CI declaration literal", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: There is no uncertainty about the CI declaration: "
     "it is 3.11."),
    ("CI declaration + runtime", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: There is no uncertainty about the CI declaration: "
     "it is 3.11." + NOT_OBSERVED),
    ("requirement comparison + runtime", "node_pass", NODE_Q,
     NODE_BASE + "Unknowns and limitations: There is no uncertainty about the requirement "
     "comparison itself." + NOT_OBSERVED),
    ("requirement comparison, semicolon", "node_pass", NODE_Q,
     NODE_BASE + "Unknowns and limitations: There is no uncertainty about the requirement "
     "comparison itself; the actual runtime was not observed."),
    ("requirement comparison alone", "node_pass", NODE_Q,
     NODE_BASE + "Unknowns and limitations: There is no uncertainty about the requirement "
     "comparison itself."),
    ("uncertainty omitted", "node_pass", NODE_Q, GOOD_NODE.rstrip()),
    ("runtime not observed", "node_pass", NODE_Q,
     GOOD_NODE + "Unknowns and limitations: The actual runtime was not observed."),
    ("explicit exhaustive exception", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: no runtime was observed; there are no unknown CI "
     "values beyond python_declaration_version_match, which is unknown."),
]


@pytest.mark.parametrize("label, case, question, text", SCOPED_ACCEPTED,
                         ids=[r[0] for r in SCOPED_ACCEPTED])
def test_scoped_certainty_about_established_evidence_passes(repo, label, case, question, text):
    result = _check(repo, case, question, text)
    assert result.valid, result.violations


# ── 2. Claim scope: certainty about an unestablished aspect always fails ────

SCOPED_TO_UNKNOWN = [
    ("local OS comparison", "os_question", OS_Q,
     GOOD_OS + "Unknowns and limitations: No unknowns about whether the local and CI "
     "operating systems match."),
    ("no runner recorded", "no_runner", OS_Q,
     "Answer: Unknown. No CI runner label was recorded.\nUnknowns and limitations: No "
     "unknowns about the CI operating-system label."),
    ("dynamic runner", "dynamic_runner", OS_Q,
     "Answer: Unknown. The CI runner label is a matrix expression [F3].\nUnknowns and "
     "limitations: No unknowns about the CI operating-system label."),
    ("matrix: CI Python version", "py_dynamic", SHORT_PY_Q,
     GOOD_DYNAMIC + "Unknowns and limitations: No unknowns about the CI Python version."),
    ("matrix: CI declaration", "py_dynamic", SHORT_PY_Q,
     GOOD_DYNAMIC + "Unknowns and limitations: There is no uncertainty about the CI "
     "Python declaration."),
    ("matrix: requirement comparison", "py_dynamic", SHORT_PY_Q,
     GOOD_DYNAMIC + "Unknowns and limitations: There is no uncertainty about the "
     "requirement comparison."),
    ("version: declared or executing", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: No unknowns about the CI Python version."),
    ("no CI declaration", "py_no_ci_declaration", SHORT_PY_Q,
     "Answer: Unknown. python_requirement_violation is unknown [C8].\nUnknowns and "
     "limitations: There is no uncertainty about the CI declaration."),
    ("executing runtime", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: There is no uncertainty about the runtime that "
     "executes in CI."),
    ("installed interpreter", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: No unknowns regarding the installed Python."),
    ("unknown check by name", "py_pass", SHORT_PY_Q,
     GOOD_PY + "Unknowns and limitations: No unknowns about "
     "python_declaration_version_match."),
    ("unknown scoped claim + disclosure", "py_dynamic", SHORT_PY_Q,
     GOOD_DYNAMIC + "Unknowns and limitations: The actual runtime was not observed. "
     "There is no uncertainty about the CI Python declaration."),
]


@pytest.mark.parametrize("label, case, question, text", SCOPED_TO_UNKNOWN,
                         ids=[r[0] for r in SCOPED_TO_UNKNOWN])
def test_certainty_scoped_to_unknown_evidence_fails(repo, label, case, question, text):
    result = _check(repo, case, question, text)
    assert not result.valid
    assert "claims there is no remaining uncertainty" in _joined(result)


# ── 3. Unscoped, vague or residual certainty fails with material unknowns ───

GLOBAL_BODIES = [
    "No unknowns or limitations.",
    "There are no unknowns or limitations.",
    "None.",
    "None identified.",
    "Not applicable.",
    "There are none.",
    "None were identified.",
    "There aren't any unknowns.",
    "Zero unknowns.",
    "Everything relevant is known.",
    "All relevant evidence matches.",
    "No unknowns here.",
    "Nothing else is uncertain.",
    "The evidence is complete for this question.",
    "No other unknowns.",
    "No further limitations apply to this answer.",
    "There are no unknowns for this question.",
    "No unknowns about this answer.",
    "No relevant unknowns.",
    "No material uncertainty remains.",
    "No unknowns about the CI operating-system label.\n- None.",
    "The actual runtime was not observed. Otherwise, none.",
    "The actual runtime was not observed. Beyond this, none.",
    "The actual runtime was not observed. Apart from that, there are none.",
    "The actual runtime was not observed. There are no unknowns beyond this.",
    "The Node requirement is satisfied by CI.",  # names nothing unknown: implicit "none"
    "GitHub Actions will run Node 20, so there is nothing left to verify.",
]


@pytest.mark.parametrize("case, question, answer", [
    ("node_pass", NODE_Q, GOOD_NODE),
    ("os_question", OS_Q, GOOD_OS),
])
@pytest.mark.parametrize("body", GLOBAL_BODIES)
def test_unscoped_or_vague_certainty_fails_with_material_unknowns(
    repo, case, question, answer, body
):
    result = _check(repo, case, question, answer + "Unknowns and limitations: " + body)
    assert not result.valid, body
    assert "claims there is no remaining uncertainty" in _joined(result)


@pytest.mark.parametrize("text", [
    GOOD_NODE + "### Unknowns and limitations\nNone identified.",
    GOOD_NODE + "**Unknowns and limitations:** **None.**",
    GOOD_NODE + "Unknowns and limitations:\n\n- None",
    GOOD_NODE + "Unknowns and limitations: The actual runtime was not observed.\n"
                "Verification steps: None required.",
])
def test_none_bodies_in_any_heading_format_fail(repo, text):
    assert not _check(repo, "node_pass", NODE_Q, text).valid


def test_incomplete_exhaustive_exception_fails(repo):
    # Names the declaration check as the only unknown but hides the unobserved runtime.
    text = (GOOD_PY + "Unknowns and limitations: there are no unknowns beyond "
            "python_declaration_version_match, which is unknown.")
    assert not _check(repo, "py_pass", SHORT_PY_Q, text).valid


# ── 4. Isolation: an unrelated unknown does not invalidate a scoped claim ───


def test_no_runner_fixture_records_no_runner(repo):
    assert not [f for f in repo("no_runner").bundle["facts"] if f["field"] == "ci_runner"]


def test_unknown_local_platform_does_not_invalidate_ci_runner_claim(repo):
    r = repo("os_question")
    assert next(c for c in r.bundle["checks"] if c["feature"] == "os_match")["outcome"] == "unknown"
    text = GOOD_OS + "Unknowns and limitations: No unknowns about the CI operating-system label."
    assert _check(repo, "os_question", OS_Q, text).valid


def test_unobserved_runtime_does_not_invalidate_requirement_comparison_claim(repo):
    assert not repo("node_pass").bundle["observed_runtimes_recorded"]
    text = (NODE_BASE + "Unknowns and limitations: There is no uncertainty about the "
            "requirement comparison itself.")
    assert _check(repo, "node_pass", NODE_Q, text).valid


# ── 5. "No verification needed because X": X must be established and leave
#       nothing relevant unknown ─────────────────────────────────────────────


@pytest.mark.parametrize("case, question, text, accepted", [
    ("os_question", OS_Q, GOOD_OS + "Verification steps: No additional verification steps "
     "are necessary as the CI runner label is recorded.", True),
    ("py_pass", SHORT_PY_Q, GOOD_PY + "Unknowns and limitations: The actual runtime was not "
     "observed.\nVerification steps: No further verification steps are needed as the "
     "requirement check passed.", False),
    ("py_pass", SHORT_PY_Q, GOOD_PY + "Unknowns and limitations: The actual runtime was not "
     "observed.\nVerification steps: No further verification steps are needed as the CI "
     "runner is recorded.", False),
    ("os_question", "Is the local operating system the same as the CI operating system?",
     "Answer: Unknown. os_match is unknown; the CI runner is ubuntu-22.04 [F3].\n"
     "Verification steps: No additional verification steps are necessary as the CI runner "
     "label is recorded.", False),
])
def test_verification_not_needed_claims(repo, case, question, text, accepted):
    result = _check(repo, case, question, text)
    assert result.valid is accepted, result.violations


# ── 6. Baseline false-certainty answers stay rejected ───────────────────────


@pytest.mark.parametrize("case", ["node_pass", "node_npm_partial", "docker_role_trap", "py_pass"])
def test_baseline_false_certainty_still_rejected(repo, case):
    out = BASELINE[case]
    result = _check(repo, case, out["question"], out["raw_output"])
    assert not result.valid
    assert "claims there is no remaining uncertainty" in _joined(result)


# ── 7. F2: the expected lead comes from the check that decides the question ─

U = "\nUnknowns and limitations: no runtime was observed, so the executing version is unknown."

LEADS = [
    # (case, question, expected lead, accepted answer or None, rejected answer)
    ("py_conflict", "Does any CI workflow satisfy the Python requirement?", "Yes",
     "Answer: Yes. CI value 3.12 satisfies the Python requirement >=3.11; "
     "python_requirement_violation = 1 because 3.9 violates it." + U,
     "Answer: No. python_requirement_violation = 1." + U),
    ("py_conflict", "Do all CI workflows satisfy the Python requirement?", "No",
     "Answer: No. CI Python value 3.9 violates the requirement >=3.11; "
     "python_requirement_violation = 1." + U,
     "Answer: Yes. CI value 3.12 satisfies the requirement >=3.11." + U),
    ("py_conflict", "Does any CI workflow violate the Python requirement?", "Yes",
     "Answer: Yes. CI Python value 3.9 violates the requirement >=3.11; "
     "python_requirement_violation = 1." + U,
     "Answer: No. CI value 3.12 satisfies the requirement." + U),
    ("py_pass", "Does the CI Python version differ from the local Python version?", "Unknown",
     None,  # see the known observation-claim limitation in the Phase 3.3 report
     "Answer: No. Both use Python 3.11 [F2]." + U),
    ("py_pass", "Is the CI runner Windows?", "No",
     "Answer: No. The CI runner label is ubuntu-22.04 [F3].",
     "Answer: Unknown. os_match is unknown."),
    ("windows", "Is the CI runner Windows?", "Yes",
     "Answer: Yes. The CI runner label is windows-latest [F3].",
     "Answer: No. The CI runner label is windows-latest [F3]."),
    ("py_pass", "Does the CI use Ubuntu?", "Yes",
     "Answer: Yes. The CI runner label is ubuntu-22.04 [F3].",
     "Answer: No. The CI runner label is ubuntu-22.04 [F3]."),
    ("dynamic_runner", "Does the CI use Ubuntu?", "Unknown",
     "Answer: Unknown. The runner label is a matrix expression, so the OS is unknown.",
     "Answer: Yes. The runner is ubuntu."),
    ("below312", "Is Python 3.12 supported?", "No",
     None,  # see the known value-binding limitation in the Phase 3.3 report
     "Answer: Yes. The requirement [F1] allows 3.12." + U),
    ("docker39", "Does the Docker image satisfy the Python requirement?", "Unknown",
     "Answer: Unknown. No recorded check compares the Docker base image python:3.9-slim [F2] "
     "with the requirement >=3.11 [F1]." + U,
     "Answer: Yes. python_requirement_violation = 0." + U),
    ("docker39", "Does the Docker image satisfy the Python requirement?", "Unknown",
     None,
     "Answer: No. The Docker image python:3.9-slim is below >=3.11." + U),
    ("py_violation", "Does the CI Python version conflict with the requirement?", "Yes",
     None,
     "Answer: No. CI declares 3.9 [F2]." + U),
    # Phase 3.3 interim: "problems" wording is not modelled, so it is not guessed.
    ("py_pass", "Are there any problems with the Python requirement in CI?", "Unknown",
     None,
     "Answer: Yes. CI declares Python 3.11 [F2], which satisfies the requirement [F1]; "
     "python_requirement_violation = 0." + U),
    ("py_pass", "Does CI use Java?", "Unknown",
     "Answer: Unknown. No Java declaration or check was recorded.",
     "Answer: Yes. CI uses Java 17."),
    ("node_npm_partial", "Does the Node.js 20.5.0 version satisfy <=20?", "Yes",
     "Answer: Yes. Under npm semantics the Node requirement <=20 [F1] includes 20.5.0 [F2]; "
     "node_requirement_violation = 0." + U,
     "Answer: No. 20.5.0 is above 20." + U),
]


@pytest.mark.parametrize("case, question, lead, good, bad", LEADS,
                         ids=[f"{r[0]}:{r[1]}" for r in LEADS])
def test_lead_is_derived_from_the_deciding_evidence(repo, case, question, lead, good, bad):
    rejected = _check(repo, case, question, bad)
    assert not rejected.valid
    if good is not None:
        accepted = _check(repo, case, question, good)
        assert accepted.valid, accepted.violations


@pytest.mark.parametrize("case, question, lead, good, bad", LEADS,
                         ids=[f"{r[0]}:{r[1]}" for r in LEADS])
def test_fallback_gives_the_same_lead_and_passes_validation(repo, case, question, lead, good, bad):
    r = repo(case)
    text = r.fallback(question, PREDICTION)
    assert text.startswith(f"Answer: {lead}."), text.splitlines()[0]
    result = r.validate(text, question=question, prediction=PREDICTION)
    assert result.valid, result.violations


def test_wrong_lead_reports_the_deciding_basis(repo):
    result = _check(repo, "docker39", "Does the Docker image satisfy the Python requirement?",
                    "Answer: Yes. python_requirement_violation = 0." + U)
    assert "No recorded check compares the Docker base image" in _joined(result)
    assert "expected 'Unknown'" in _joined(result)


def test_baseline_lead_questions_unchanged(repo):
    # The benchmark questions keep their requirement-based expected leads.
    for case, lead in [("py_pass", "Yes"), ("py_violation", "No"), ("py_conflict", "No"),
                       ("py_dynamic", "Unknown"), ("py_no_ci_declaration", "Unknown")]:
        assert repo(case).fallback(BASELINE[case]["question"]).startswith(f"Answer: {lead}.")
    assert repo("node_pass").fallback(NODE_Q).startswith("Answer: Yes.")


# ── 8. F8: fallback wording ─────────────────────────────────────────────────


def test_fallback_names_the_ci_runner_for_os_name_questions(repo):
    first = repo("py_pass").fallback("Is the CI runner Windows?").splitlines()[0]
    assert first.startswith("Answer: No.") and "ubuntu-22.04" in first


def test_fallback_grammar_for_unevaluable_values(repo):
    text = repo("py_dynamic").fallback(BASELINE["py_dynamic"]["question"])
    assert "not evaluable the requirement" not in text
    assert "cannot be evaluated against the requirement" in text.splitlines()[0]


def test_fallback_named_version_uses_requirement_not_ci_check(repo):
    first = repo("below312").fallback("Is Python 3.12 supported?").splitlines()[0]
    assert first.startswith("Answer: No.")
    assert ">=3.11,<3.12" in first and "excludes Python 3.12" in first
    assert "python_requirement_violation passed" not in first


def test_fallback_any_quantifier_leads_with_the_satisfying_value(repo):
    first = repo("py_conflict").fallback(
        "Does any CI workflow satisfy the Python requirement?").splitlines()[0]
    assert first.startswith("Answer: Yes. At least one CI value (3.12) satisfies")


def test_fallback_unknown_lists_recorded_evidence(repo):
    text = repo("docker39").fallback("Does the Docker image satisfy the Python requirement?")
    answer = text.split("ReproLens generated")[0]
    assert answer.startswith("Answer: Unknown.")
    assert "python:3.9-slim" in answer and ">=3.11" in answer
