"""Interim safety correction: the yes/no resolver never guesses.

Regression set from the Phase 3.3 independent adversarial review: 42 yes/no
questions with the leads the evidence permits (a conservative Unknown is always
permitted where the reviewer marked it; a definite wrong Yes/No never is), and
the end-to-end answers the review found wrongly accepted. Checked through the
validator and through the fallback. Deterministic; no live services.
"""
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase3_2_validator import CASE_FILES, PREDICTION, PYPROJECT, Repo, _workflow  # noqa: E402

from reprolens.services import evidence_validator as ev  # noqa: E402

PYP = PYPROJECT.format(req=">=3.11")
EXTRA_FILES = {
    "self_hosted": {"pyproject.toml": PYP,
                    ".github/workflows/ci.yml": _workflow(python="3.11", runner="self-hosted")},
    "mixed_os": {"pyproject.toml": PYP,
                 ".github/workflows/a.yml": _workflow(python="3.11"),
                 ".github/workflows/b.yml": _workflow(python="3.11", runner="windows-latest")},
    "node_dyn_py": {"pyproject.toml": PYP,
                    "package.json": '{"name":"d","engines":{"node":">=18"}}',
                    ".github/workflows/ci.yml": _workflow(python="3.11",
                                                          node="${{ matrix.node }}")},
}
U = "\nUnknowns and limitations: No Python runtime was observed, so the executing version is unknown."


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


# (case, question, leads the evidence permits). The first 17 rows are the
# questions for which the Phase 3.3 resolver gave a definite wrong answer.
QUESTIONS = [
    ("py_pass", "Is the Python requirement not satisfied in CI?", {"no", "unknown"}),
    ("py_pass", "Is the CI free of problems with the Python requirement?", {"yes", "unknown"}),
    ("py_conflict", "Does every CI workflow violate the Python requirement?", {"no", "unknown"}),
    ("py_conflict", "Do all CI workflows violate the Python requirement?", {"no", "unknown"}),
    ("py_violation", "Does at least one CI workflow not satisfy the Python requirement?",
     {"yes", "unknown"}),
    ("py_conflict", "Does CI declare only Python 3.12?", {"no", "unknown"}),
    ("py_conflict", "Does every CI workflow declare Python 3.12?", {"no", "unknown"}),
    ("py_violation", "Would a requirement of >=3.8 accept the CI Python version?",
     {"yes", "unknown"}),
    ("self_hosted", "Does CI run on Linux?", {"unknown"}),
    ("self_hosted", "Is the CI runner Windows?", {"unknown"}),
    ("py_pass", "Is the CI runner not Windows?", {"yes", "unknown"}),
    ("mixed_os", "Does CI run only on Ubuntu?", {"no", "unknown"}),
    ("py_pass", "Does the CI Python declaration fail to satisfy the requirement?",
     {"no", "unknown"}),
    ("py_pass", "Does the requirement exclude the CI Python version?", {"no", "unknown"}),
    ("py_violation", "Does the requirement exclude the CI Python version?", {"yes", "unknown"}),
    ("py_pass", "Is Python 3.11 newer than the requirement?", {"no", "unknown"}),
    ("py_pass", "Is the CI Python version below the minimum required version?",
     {"no", "unknown"}),
    ("py_violation", "Was the CI Python version below the minimum required version?",
     {"yes", "unknown"}),
    # The rest of the reviewer's 42.
    ("py_conflict", "Does CI declare Python 3.9?", {"yes", "unknown"}),
    ("py_pass", "Would the requirement >=3.12 be satisfied by the CI Python declaration?",
     {"no", "unknown"}),
    ("mixed_os", "Does CI run on Windows?", {"yes", "unknown"}),
    ("docker_role_trap", "Is the Docker base image Python 3.12?", {"yes", "unknown"}),
    ("docker_role_trap", "Does the Dockerfile use Python 3.9?", {"no", "unknown"}),
    ("py_pass", "Does CI use Python?", {"yes", "unknown"}),
    ("py_pass", "Does CI declare a Python version?", {"yes", "unknown"}),
    ("py_pass", "Does the CI runner use ubuntu-22.04?", {"yes", "unknown"}),
    ("py_pass", "Is the CI runner ubuntu-latest?", {"no", "unknown"}),
    ("py_pass", "Is Python 3.11 the version declared in CI?", {"yes", "unknown"}),
    ("py_pass", "Is Python 3.10 the version declared in CI?", {"no", "unknown"}),
    ("py_violation", "Is CI's Python 3.9 compatible with the requirement?", {"no", "unknown"}),
    ("py_pass", "Is the requirement violated?", {"no", "unknown"}),
    ("py_violation", "Is the requirement met?", {"no", "unknown"}),
    ("py_violation", "Are we safe on the Python requirement?", {"no", "unknown"}),
    ("node_npm_partial", "Does Node 21 satisfy the requirement?", {"no", "unknown"}),
    ("node_npm_partial", "Is Node.js 20.9 allowed by the engines constraint?", {"yes", "unknown"}),
    ("node_dyn_py", "Does CI satisfy the Python and Node requirements?", {"unknown"}),
    ("node_dyn_py", "Does CI satisfy the Python requirement?", {"yes", "unknown"}),
    ("node_dyn_py", "Does CI satisfy the Node requirement?", {"unknown"}),
    ("py_pass", "Does the CI Python version match my local Python?", {"unknown"}),
    ("py_pass", "Is the installed Python 3.11?", {"unknown"}),
    ("py_pass", "Does CI test on Python 3.11 and 3.12?", {"no", "unknown"}),
    ("py_pass", "Does CI cache pip dependencies?", {"unknown"}),
]
assert len(QUESTIONS) == 42


def _ids(rows):
    return [f"{r[0]}:{r[1]}" for r in rows]


@pytest.mark.parametrize("case, question, permitted", QUESTIONS, ids=_ids(QUESTIONS))
def test_resolver_never_gives_a_wrong_definite_lead(repo, case, question, permitted):
    lead, _basis, _check = ev._resolve_yes_no(question, repo(case).bundle)
    assert lead in permitted


@pytest.mark.parametrize("case, question, permitted", QUESTIONS, ids=_ids(QUESTIONS))
def test_fallback_lead_is_permitted_and_self_consistent(repo, case, question, permitted):
    r = repo(case)
    text = r.fallback(question, PREDICTION)
    match = ev._ANSWER_LEAD_RE.match(text)
    assert match, text.splitlines()[0]
    lead = match.group(1).lower()
    assert lead in permitted, text.splitlines()[0]
    assert lead == ev._resolve_yes_no(question, r.bundle)[0]
    result = r.validate(text, question=question, prediction=PREDICTION)
    assert result.valid, result.violations


@pytest.mark.parametrize("case, question, permitted", QUESTIONS, ids=_ids(QUESTIONS))
def test_definite_answer_rejected_when_resolver_is_unknown(repo, case, question, permitted):
    r = repo(case)
    if ev._resolve_yes_no(question, r.bundle)[0] != "unknown":
        pytest.skip("resolved definitely; covered by the permitted-lead test")
    for lead in ("Yes", "No"):
        result = r.validate(f"Answer: {lead}. See the recorded evidence [F1].",
                            question=question, prediction=PREDICTION)
        assert not result.valid
        assert any("contradicts the structured evidence" in v for v in result.violations)


# End-to-end answers the review found wrongly accepted, and correct counterparts.
END_TO_END = [
    ("py_pass", "Is the CI Python version below the minimum required version?",
     "Answer: Yes. The Python check python_requirement_violation = 0 [C8]." + U, False),
    ("py_violation", "Was the CI Python version below the minimum required version?",
     "Answer: No. The Python check python_requirement_violation = 1 [C8]." + U, False),
    ("py_conflict", "Does every CI workflow violate the Python requirement?",
     "Answer: Yes. The Python check python_requirement_violation = 1 [C8]." + U, False),
    ("py_violation", "Does at least one CI workflow not satisfy the Python requirement?",
     "Answer: No. The Python check python_requirement_violation = 1 [C8]." + U, False),
    ("py_violation", "Would a requirement of >=3.8 accept the CI Python version?",
     "Answer: No. The Python check python_requirement_violation = 1 [C8]." + U, False),
    ("py_pass", "Does the requirement exclude the CI Python version?",
     "Answer: Yes. The Python check python_requirement_violation = 0 [C8]." + U, False),
    ("py_pass", "Is the Python requirement not satisfied in CI?",
     "Answer: Yes. The Python check python_requirement_violation = 0 [C8]." + U, False),
    ("py_pass", "Is Python 3.11 newer than the requirement?",
     "Answer: Yes. Python 3.11 is newer than the requirement >=3.11 [F1]." + U, False),
    ("py_conflict", "Does CI declare only Python 3.12?",
     "Answer: Yes. CI declares Python 3.12 [F2]." + U, False),
    ("py_conflict", "Does every CI workflow declare Python 3.12?",
     "Answer: Yes. CI declares Python 3.12 [F2]." + U, False),
    ("self_hosted", "Does CI run on Linux?",
     "Answer: No. The CI runner label is self-hosted [F3].", False),
    ("self_hosted", "Is the CI runner Windows?",
     "Answer: No. The CI runner label is self-hosted [F3].", False),
    ("py_pass", "Is the CI runner not Windows?",
     "Answer: No. The CI runner label is ubuntu-22.04 [F3].", False),
    ("py_pass", "Is the CI free of problems with the Python requirement?",
     "Answer: No. The CI Python declaration 3.11 [F2] satisfies the requirement >=3.11 [F1]; "
     "python_requirement_violation = 0 [C8]." + U, False),
    # Conservative answers to unmodelled wording are accepted.
    ("py_pass", "Is the CI Python version below the minimum required version?",
     "Answer: Unknown. The CI Python declaration 3.11 [F2] satisfies the requirement "
     ">=3.11 [F1]; python_requirement_violation = 0 [C8]." + U, True),
    ("self_hosted", "Does CI run on Linux?",
     "Answer: Unknown. The CI runner label self-hosted [F3] does not name an operating system.",
     True),
    # Modelled wording still resolves definitely.
    ("py_conflict", "Does CI declare Python 3.9?",
     "Answer: Yes. CI declares Python 3.9 in one workflow [F2]." + U, True),
    ("py_violation", "Is CI's Python 3.9 compatible with the requirement?",
     "Answer: No. The Python requirement >=3.11 [F1] excludes Python 3.9 [F2]; "
     "python_requirement_violation = 1 [C8]." + U, True),
]


@pytest.mark.parametrize("case, question, answer, accepted", END_TO_END,
                         ids=[f"{r[0]}:{r[1]}:{r[3]}" for r in END_TO_END])
def test_end_to_end_decisions(repo, case, question, answer, accepted):
    result = repo(case).validate(answer, question=question, prediction=PREDICTION)
    assert result.valid is accepted, result.violations


def test_fallback_for_unmodelled_wording_is_unknown_not_inverted(repo):
    first = repo("py_pass").fallback(
        "Is the CI Python version below the minimum required version?").splitlines()[0]
    assert first.startswith("Answer: Unknown.")
    assert "does not map this question's wording" in first
