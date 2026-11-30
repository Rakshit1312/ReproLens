"""Phase 4a: structured-claims contract, validator, renderer, fallback, flag.

Pins design v3 and the three implementation guardrails:
  G1  the aggregate cross-check never overrides the quantifier logic;
  G2  unknowns are disclosed in one place only (never via Evidence);
  G3  every basis claim is bound to the exact contract check, values and facts.
Deterministic; no live services.
"""
import copy
import json
import re
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase3_2_validator import (  # noqa: E402  (shared fixtures, not tests)
    BASELINE, BASELINE_EXPECTED, CASE_FILES, PYPROJECT, Repo, _workflow,
)
from test_phase3_3_resolver_safety import EXTRA_FILES as RESOLVER_FILES  # noqa: E402
from test_phase3_3_resolver_safety import QUESTIONS as RESOLVER_QUESTIONS  # noqa: E402

from reprolens import orchestrator  # noqa: E402
from reprolens.services import claims_contract as cc  # noqa: E402
from reprolens.services import claims_renderer as cr  # noqa: E402
from reprolens.services import claims_validator as cv  # noqa: E402
from reprolens.services import evidence_validator as ev  # noqa: E402
from reprolens.services import llm_service  # noqa: E402

P = {"prediction": 0, "risk_score": 0.346, "threshold": 0.5}
PY_Q = BASELINE["py_pass"]["question"]
ANY_Q = "Does any CI workflow satisfy the Python requirement?"
RISK_Q = BASELINE["risk_question"]["question"]
PYP = PYPROJECT.format(req=">=3.11")
FILES = {
    **CASE_FILES,
    **RESOLVER_FILES,
    "matrix_conflict": {
        "pyproject.toml": PYP,
        ".github/workflows/a.yml": _workflow(python="${{ matrix.py }}"),
        ".github/workflows/b.yml": _workflow(python="3.9"),
    },
}


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("REPROLENS_LLM_CONTRACT", raising=False)
    monkeypatch.delenv("REPROLENS_LLM_JSON_MODE", raising=False)


@pytest.fixture
def repo(tmp_path):
    built = {}

    def build(case):
        if case not in built:
            root = tmp_path / case
            for rel, text in FILES[case].items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(textwrap.dedent(text), encoding="utf-8")
            built[case] = Repo(root)
        return built[case]

    return build


def _contract(r, question, prediction=P):
    return cc.build_contract(question, r.bundle, prediction)


def _doc(contract, polarity, basis, claims):
    return {"schema": "reprolens.claims/1", "question_id": contract["question_id"],
            "answer": {"polarity": polarity, "basis": basis}, "claims": claims}


def _c(cid, kind, **assertion):
    return {"id": cid, "category": cv.KIND_SPEC[kind][0], "kind": kind, "assertion": assertion}


def _validate(doc, contract, r):
    return cv.validate_claims(json.dumps(doc), contract, r.bundle)


def _id(r, field, section=None):
    return next(f["id"] for f in r.bundle["facts"]
                if f["field"] == field and (section is None or f["section"] == section))


def _check(r, feature):
    return next(c["id"] for c in r.bundle["checks"] if c["feature"] == feature)


# ── 1. Three-valued quantifier logic (design v3 §3.6.1) ─────────────────────

S, V, NE = cc.SATISFIES, cc.VIOLATES, cc.NOT_EVALUABLE
THREE_VALUED = [
    # (results, wanted, form, expected answer)
    ([S], S, "any", "yes"), ([V], S, "any", "no"), ([S, V], S, "any", "yes"),
    ([NE], S, "any", "unknown"), ([NE, S], S, "any", "yes"), ([NE, V], S, "any", "unknown"),
    ([], S, "any", "unknown"),
    ([S], S, "all", "yes"), ([V], S, "all", "no"), ([S, V], S, "all", "no"),
    ([NE], S, "all", "unknown"), ([NE, S], S, "all", "unknown"), ([NE, V], S, "all", "no"),
    ([], S, "all", "unknown"),
    # unquantified negative = any with W = violates
    ([V], V, "any", "yes"), ([S], V, "any", "no"), ([NE, S], V, "any", "unknown"),
    ([NE, V], V, "any", "yes"),
    # all with W = violates
    ([V, V], V, "all", "yes"), ([S, V], V, "all", "no"), ([NE, V], V, "all", "unknown"),
]


@pytest.mark.parametrize("results, wanted, form, expected", THREE_VALUED)
def test_three_valued_logic(results, wanted, form, expected):
    assert cc.three_valued(results, wanted, form)[0] == expected


def test_g1_any_satisfies_with_not_evaluable_and_violating_value_is_unknown(repo):
    r = repo("matrix_conflict")
    check = next(c for c in r.bundle["checks"] if c["feature"] == "python_requirement_violation")
    results = sorted(e["result"] for e in cc.per_value_entries(check))
    assert results == [NE, V] and check["outcome"] == "failed"  # aggregate failure
    contract = _contract(r, ANY_Q)
    assert contract["expected"]["polarity"] == "unknown"
    assert contract["defects"] == []  # the aggregate agrees with its own aggregation
    # The unquantified positive question is decided by the violating value: No.
    assert _contract(r, PY_Q)["expected"]["polarity"] == "no"


def test_g1_disagreeing_aggregate_resolves_unknown_and_reports_defect(repo):
    r = repo("py_conflict")
    bundle = copy.deepcopy(r.bundle)
    next(c for c in bundle["checks"]
         if c["feature"] == "python_requirement_violation")["outcome"] = "passed"
    contract = cc.build_contract(ANY_Q, bundle, P)
    assert contract["expected"]["polarity"] == "unknown"
    assert contract["defects"] and "disagrees" in contract["defects"][0]


# ── 2. Design examples (complete documents) ─────────────────────────────────


def test_example_a_requirement_met(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    assert c["expected"] == {"type": "polarity", "polarity": "yes", "rule": "R-EVERY"}
    claims = [
        _c("c1", "fact_value", fact="F1", field="python", value=">=3.11"),
        _c("c2", "fact_value", fact="F2", field="python", value="3.11"),
        _c("c3", "check_outcome", check="C8", outcome="passed"),
        _c("c4", "per_value_result", check="C8", ci_value="3.11",
           source=".github/workflows/ci.yml:setup-python", result="satisfies"),
        _c("c5", "scoped_certainty", scope=["C8"]),
        _c("c6", "recommendation", action="inspect_ci_log",
           target={"runtime": "python", "side": "ci"}),
    ]
    assert _validate(_doc(c, "yes", ["c3", "c4"], claims), c, r).valid
    mixed = copy.deepcopy(claims)
    mixed[4]["assertion"]["scope"] = ["C8", "C7"]
    assert not _validate(_doc(c, "yes", ["c3", "c4"], mixed), c, r).valid
    with_confidence = _doc(c, "yes", ["c3", "c4"], claims)
    with_confidence["claims"][0]["confidence"] = 0.9
    assert not _validate(with_confidence, c, r).valid


def _example_b(c):
    return [
        _c("c1", "conflict_values", fact="F2", field="python", values=[
            {"value": "3.12", "source": ".github/workflows/a.yml:setup-python"},
            {"value": "3.9", "source": ".github/workflows/b.yml:setup-python"}]),
        _c("c2", "per_value_result", check="C8", ci_value="3.12",
           source=".github/workflows/a.yml:setup-python", result="satisfies"),
        _c("c3", "check_outcome", check="C8", outcome="failed"),
    ]


def test_example_b_existential_question_and_its_rejections(repo):
    r = repo("py_conflict")
    c = _contract(r, ANY_Q)
    assert c["expected"]["rule"] == "R-EXISTS" and c["expected"]["polarity"] == "yes"
    assert _validate(_doc(c, "yes", ["c2"], _example_b(c)), c, r).valid
    # The failed aggregate in the basis of an any-yes answer is rejected.
    assert not _validate(_doc(c, "yes", ["c2", "c3"], _example_b(c)), c, r).valid
    swapped = _example_b(c)
    swapped[1]["assertion"]["source"] = ".github/workflows/b.yml:setup-python"
    assert not _validate(_doc(c, "yes", ["c2"], swapped), c, r).valid
    subset = _example_b(c)
    subset[0]["assertion"]["values"] = subset[0]["assertion"]["values"][:1]
    assert not _validate(_doc(c, "yes", ["c2"], subset), c, r).valid
    wrong_field = _example_b(c)
    wrong_field[0]["assertion"]["field"] = "node"
    assert not _validate(_doc(c, "yes", ["c2"], wrong_field), c, r).valid
    assert not _validate(_doc(c, "no", ["c2"], _example_b(c)), c, r).valid


def test_example_b_prime_not_evaluable_value(repo):
    r = repo("matrix_conflict")
    c = _contract(r, ANY_Q)
    assert c["expected"]["rule"] == "R-UNK"
    entries = cc.per_value_entries(next(
        x for x in r.bundle["checks"] if x["feature"] == "python_requirement_violation"))
    claims = [
        _c(f"c{i}", "per_value_result", check="C8", ci_value=e["ci_value"],
           source=e["sources"][0], result=e["result"])
        for i, e in enumerate(entries, 1)
    ]
    basis = [x["id"] for x in claims]
    assert _validate(_doc(c, "unknown", basis, claims), c, r).valid
    assert not _validate(_doc(c, "no", basis, claims), c, r).valid
    assert r.fallback  # sanity
    text, extra = cr.fallback(c, r.bundle, r.compat)
    assert extra == [] and text.startswith("Answer: Unknown.")
    assert "could not be evaluated against the requirement" in text


def test_example_c_unknown_runtime_unsupported_wording(repo):
    r = repo("py_pass")
    c = _contract(r, "Which Python version actually runs in CI?")
    assert c["template"] == "unsupported" and c["expected"]["polarity"] == "unknown"
    claims = [
        _c("c1", "fact_value", fact="F2", field="python", value="3.11"),
        _c("c2", "unknown", target={"runtime": "python", "side": "ci"}, reason="not_observed"),
    ]
    assert _validate(_doc(c, "unknown", ["c1", "c2"], claims), c, r).valid
    wrong_reason = copy.deepcopy(claims)
    wrong_reason[1]["assertion"]["reason"] = "check_unknown"
    assert not _validate(_doc(c, "unknown", ["c1", "c2"], wrong_reason), c, r).valid
    runner_as_runtime = claims + [_c("c3", "relation", left="F3", relation="satisfies",
                                     right="F1")]
    assert not _validate(_doc(c, "unknown", ["c1"], runner_as_runtime), c, r).valid
    assert not _validate(_doc(c, "yes", ["c1"], claims), c, r).valid


def _risk_claims():
    return [
        _c("c1", "prediction", ref="P1", **{"class": 0}, score=0.346, threshold=0.5,
           comparison="below"),
        _c("c2", "unknown", target={"check": "C4"}, reason="check_unknown"),
    ]


def test_example_d_risk(repo):
    r = repo("risk_question")
    c = _contract(r, RISK_Q)
    assert c["expected"]["rule"] == "R-RISK"
    assert _validate(_doc(c, "not_yes_no", ["c1"], _risk_claims()), c, r).valid
    for slot, value in (("class", 1), ("comparison", "at_or_above"), ("score", 0.62)):
        claims = _risk_claims()
        claims[0]["assertion"][slot] = value
        assert not _validate(_doc(c, "not_yes_no", ["c1"], claims), c, r).valid


@pytest.mark.parametrize("prediction", [
    {"prediction": 1, "risk_score": 0.7},
    {"prediction": 1, "risk_score": 0.2, "threshold": 0.5},
    {"prediction": True, "risk_score": 0.7, "threshold": 0.5},
    {"prediction": 0, "risk_score": float("nan"), "threshold": 0.5},
    None,
])
def test_example_d_prime_no_usable_prediction(repo, prediction):
    r = repo("risk_question")
    c = _contract(r, RISK_Q, prediction)
    assert c["p1"] is None and c["expected"]["type"] == "risk_unavailable"
    assert not _validate(_doc(c, "unknown", ["c1"], _risk_claims()), c, r).valid
    text, extra = cr.fallback(c, r.bundle, r.compat)
    answer = text.split("ReproLens generated")[0]
    assert extra == [] and answer.startswith("Answer: Unknown. No prototype prediction")
    assert "risk score" not in answer.lower() and "[P1]" not in answer


# ── 3. Guardrail 3: basis bound to the exact contract items ─────────────────


def test_g3_basis_must_cite_the_deciding_value(repo):
    r = repo("py_conflict")
    c = _contract(r, ANY_Q)
    claims = _example_b(c)
    claims.append(_c("c4", "per_value_result", check="C8", ci_value="3.9",
                     source=".github/workflows/b.yml:setup-python", result="violates"))
    result = _validate(_doc(c, "yes", ["c4"], claims), c, r)
    assert not result.valid and any("deciding result" in v for v in result.violations)


def test_g3_basis_must_cite_the_contract_check(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    claims = [
        _c("c1", "per_value_result", check="C8", ci_value="3.11",
           source=".github/workflows/ci.yml:setup-python", result="satisfies"),
        _c("c2", "check_outcome", check="C7", outcome="unknown"),
    ]
    assert not _validate(_doc(c, "yes", ["c1", "c2"], claims), c, r).valid
    claims[1] = _c("c2", "check_outcome", check="C8", outcome="passed")
    assert _validate(_doc(c, "yes", ["c1", "c2"], claims), c, r).valid


def test_g3_every_value_needed_for_r_every(repo):
    r = repo("py_conflict")
    c = _contract(r, "Do all CI workflows violate the Python requirement?")
    # all + violates over {3.12 satisfies, 3.9 violates}: No, decided by 3.12 (R-EXISTS).
    assert c["expected"]["polarity"] == "no" and c["expected"]["rule"] == "R-EXISTS"
    c2 = _contract(r, "Does any CI workflow violate the Python requirement?")
    assert c2["expected"]["polarity"] == "yes"
    every = _contract(repo("py_violation"), "Does any CI workflow satisfy the Python requirement?")
    assert every["expected"]["rule"] == "R-EVERY" and every["expected"]["polarity"] == "no"


def test_g3_facts_rule_needs_exactly_the_bound_facts(repo):
    r = repo("os_question")
    c = _contract(r, "Which operating system does the CI workflow run on?")
    assert c["expected"]["rule"] == "R-FACTS"
    ok = [_c("c1", "fact_value", fact="F3", field="ci_runner", value="ubuntu-22.04")]
    assert _validate(_doc(c, "not_yes_no", ["c1"], ok), c, r).valid
    extra = ok + [_c("c2", "fact_value", fact="F2", field="python", value="3.11")]
    assert not _validate(_doc(c, "not_yes_no", ["c1", "c2"], extra), c, r).valid
    wrong = [_c("c1", "fact_value", fact="F3", field="ci_runner", value="windows-latest")]
    assert not _validate(_doc(c, "not_yes_no", ["c1"], wrong), c, r).valid


# ── 4. Guardrail 2 and I6: unknowns are disclosed in one place only ─────────


def test_g2_model_unknown_claims_never_change_the_rendering(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    base = [
        _c("c1", "check_outcome", check="C8", outcome="passed"),
        _c("c2", "per_value_result", check="C8", ci_value="3.11",
           source=".github/workflows/ci.yml:setup-python", result="satisfies"),
    ]
    noisy = base + [
        _c("c3", "check_outcome", check="C7", outcome="unknown"),
        _c("c4", "unknown", target={"check": "C7"}, reason="check_unknown"),
        _c("c5", "unknown", target={"check": "C4"}, reason="check_unknown"),
        _c("c6", "unknown", target={"runtime": "python", "side": "local"}, reason="not_observed"),
    ]
    quiet = _validate(_doc(c, "yes", ["c1", "c2"], base), c, r)
    loud = _validate(_doc(c, "yes", ["c1", "c2"], noisy), c, r)
    assert quiet.valid and loud.valid
    assert cr.render(c, quiet.document, r.bundle) == cr.render(c, loud.document, r.bundle)
    text = cr.render(c, loud.document, r.bundle)
    evidence = text.split("Evidence:")[1].split("How it was determined:")[0]
    assert "C7" not in evidence and "unknown" not in evidence.lower()
    unknowns = text.split("Unknowns and limitations:")[1].split("Verification steps:")[0]
    assert unknowns.count("[C7]") == 1
    footer = text.split("Other recorded unknowns")[1]
    assert "C7" not in footer and "C4 os_match" in footer


def test_g2_unknown_sections_equal_the_contract_sets(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    text, _ = cr.fallback(c, r.bundle, r.compat)
    body = text.split("Unknowns and limitations:")[1].split("Verification steps:")[0]
    lines = [line[2:] for line in body.strip().splitlines()]
    assert lines == [m["text"] for m in c["material_unknowns"]]


# ── 5. Unknown pairings (U1–U6) ─────────────────────────────────────────────

PAIRINGS = [
    # (case, target, reason, valid)
    ("py_pass", {"check": "C7"}, "check_unknown", True),
    ("py_pass", {"check": "C8"}, "check_unknown", False),
    ("py_pass", {"check": "C7"}, "not_observed", False),
    ("py_pass", {"runtime": "python", "side": "ci"}, "not_observed", True),
    ("py_pass", {"runtime": "python", "side": "local"}, "not_observed", True),
    ("py_pass", {"runtime": "python", "side": "ci"}, "check_unknown", False),
    ("py_dynamic", {"fact": "F2", "field": "python"}, "dynamic_value", True),
    ("py_pass", {"fact": "F2", "field": "python"}, "dynamic_value", False),
    ("py_conflict", {"fact": "F2", "field": "python"}, "conflicting_values", True),
    ("py_conflict", {"fact": "F2", "field": "node"}, "conflicting_values", False),
    ("py_no_ci_declaration",
     {"missing": {"section": "runtime_declarations", "field": "python", "side": "ci"}},
     "not_recorded", True),
    ("py_pass",
     {"missing": {"section": "runtime_declarations", "field": "python", "side": "ci"}},
     "not_recorded", False),
    ("matrix_conflict", {"check": "C8", "ci_value": "${{ matrix.py }}",
                         "source": ".github/workflows/a.yml:setup-python"},
     "unsupported_constraint", True),
    ("py_conflict", {"check": "C8", "ci_value": "3.9",
                     "source": ".github/workflows/b.yml:setup-python"},
     "unsupported_constraint", False),
]


@pytest.mark.parametrize("case, target, reason, valid", PAIRINGS)
def test_unknown_pairings(repo, case, target, reason, valid):
    r = repo(case)
    c = _contract(r, "Which Python version actually runs in CI?")
    claims = [_c("c1", "unknown", target=target, reason=reason)]
    result = _validate(_doc(c, "unknown", [], claims), c, r)
    assert result.valid is valid, result.violations


def test_local_runtime_not_observed_is_false_when_observed(repo):
    r = repo("py_pass")
    bundle = copy.deepcopy(r.bundle)
    bundle["facts"].append({"id": "F9", "fingerprint": "local", "section": "runtimes",
                            "field": "python", "value": "3.12.1", "sources": ["local"],
                            "role": "observed"})
    c = cc.build_contract("Which Python version actually runs in CI?", bundle, P)
    claims = [_c("c1", "unknown", target={"runtime": "python", "side": "local"},
                 reason="not_observed")]
    assert not cv.validate_claims(json.dumps(_doc(c, "unknown", [], claims)), c, bundle).valid
    # The CI side stays unobserved even with a local observation (review H2).
    claims = [_c("c1", "unknown", target={"runtime": "python", "side": "ci"},
                 reason="not_observed")]
    assert cv.validate_claims(json.dumps(_doc(c, "unknown", [], claims)), c, bundle).valid


# ── 6. Schema robustness ────────────────────────────────────────────────────


def test_schema_rejections(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    good = _doc(c, "yes", ["c1"], [
        _c("c1", "per_value_result", check="C8", ci_value="3.11",
           source=".github/workflows/ci.yml:setup-python", result="satisfies")])
    assert _validate(good, c, r).valid
    text = json.dumps(good)
    for bad in (
        "Answer: Yes. " + text,
        text + "\nThat is my answer.",
        "```json\n" + text + "\n```",
        text.replace('"schema"', '"schema": "x", "schema"', 1),
        "",
        "[]",
        text.replace('"yes"', "NaN", 1),
        text.replace('"result": "satisfies"', '"result": "satisfies", "confidence": 0.9', 1),
    ):
        assert not cv.validate_claims(bad, c, r.bundle).valid
    wrong_qid = copy.deepcopy(good)
    wrong_qid["question_id"] = "q-000000000000"
    assert not _validate(wrong_qid, c, r).valid
    excerpt_as_fact = copy.deepcopy(good)
    excerpt_as_fact["claims"].append(_c("c2", "fact_value", fact="R1", field="python",
                                        value="3.9"))
    assert not _validate(excerpt_as_fact, c, r).valid
    invented = _doc(c, "yes", ["c1"], [_c("c1", "relation", left={"literal_version": "3.12"},
                                          relation="satisfies", right="F1")])
    assert not _validate(invented, c, r).valid


def test_r_every_without_aggregate_is_accepted(repo):
    r = repo("py_pass")
    c = _contract(r, PY_Q)
    claims = [_c("c1", "per_value_result", check="C8", ci_value="3.11",
                 source=".github/workflows/ci.yml:setup-python", result="satisfies")]
    # The per-value result for every value is the whole R-EVERY requirement.
    assert _validate(_doc(c, "yes", ["c1"], claims), c, r).valid


# ── 7. Fallback and contract consistency over every known question ──────────


ALL_QUESTIONS = [(case, BASELINE[case]["question"]) for case in sorted(BASELINE_EXPECTED)] + [
    (case, question) for case, question, _ in RESOLVER_QUESTIONS
]


@pytest.mark.parametrize("case, question", ALL_QUESTIONS,
                         ids=[f"{c}:{q[:50]}" for c, q in ALL_QUESTIONS])
def test_fallback_passes_validator_and_matches_resolver(repo, case, question):
    r = repo(case)
    c = _contract(r, question)
    document = cr.deterministic_document(c, r.bundle)
    assert _validate(document, c, r).valid
    text, extra = cr.fallback(c, r.bundle, r.compat)
    assert extra == [] and text.startswith("Answer:")
    if c["yes_no"] and c["template"] != "risk":
        old = ev._resolve_yes_no(question, r.bundle)
        if old is not None and c["template"] != "unsupported":
            assert c["expected"]["polarity"] == old[0]
        if old is not None and old[0] != "unknown":
            assert c["expected"]["polarity"] == old[0]


@pytest.mark.parametrize("case, question, permitted", RESOLVER_QUESTIONS,
                         ids=[f"{c}:{q[:50]}" for c, q, _ in RESOLVER_QUESTIONS])
def test_contract_never_gives_a_wrong_definite_answer(repo, case, question, permitted):
    assert _contract(repo(case), question)["expected"]["polarity"] in permitted


def test_atomic_fact_invariant(repo):
    for case in FILES:
        for fact in repo(case).bundle["facts"]:
            assert ("value" in fact) != bool(fact.get("conflict")), fact
            assert isinstance(fact["field"], str) and fact["field"]


# ── 8. Prompt contents (decision 7) ─────────────────────────────────────────


def test_prompt_withholds_expected_answer_and_unknown_sets(repo):
    from reprolens.services.claims_prompt import claims_prompt

    r = repo("py_pass")
    c = _contract(r, PY_Q)
    prompt = claims_prompt(PY_Q, c, r.bundle)
    assert f"QUESTION_ID: {c['question_id']}" in prompt and "TEMPLATE: requirement" in prompt
    for secret in ("R-EVERY", "R-UNK", "material", "other_unknowns", "expected"):
        assert secret not in prompt
    for item in c["material_unknowns"]:
        assert item["text"] not in prompt
    no_p1 = claims_prompt(RISK_Q, _contract(repo("risk_question"), RISK_Q, None), r.bundle)
    assert "PREDICTION P1" not in no_p1


# ── 9. Feature flag and orchestrator integration ────────────────────────────


class _ClaimsLLM:
    provider = "mock"
    model = "mock"
    calls: list = []

    def __init__(self, respond):
        self.respond = respond

    def generate(self, prompt, json_mode=False):
        _ClaimsLLM.calls.append({"json_mode": json_mode})
        question_id = re.search(r"QUESTION_ID: (q-[0-9a-f]+)", prompt).group(1)
        return self.respond(question_id)


def _analyze(monkeypatch, root, respond, question=PY_Q):
    monkeypatch.setattr(orchestrator, "LLMService", lambda: _ClaimsLLM(respond))
    return orchestrator.analyze_repository(root, question=question, use_sourcegraph=False,
                                           use_llm=True)


def _valid_answer(question_id):
    return json.dumps({
        "schema": "reprolens.claims/1", "question_id": question_id,
        "answer": {"polarity": "yes", "basis": ["c1"]},
        "claims": [_c("c1", "per_value_result", check="C8", ci_value="3.11",
                      source=".github/workflows/ci.yml:setup-python", result="satisfies")],
    })


def test_flag_default_is_prose(repo, monkeypatch):
    assert orchestrator._llm_contract_mode() == "prose"
    monkeypatch.setenv("REPROLENS_LLM_CONTRACT", "bogus")
    with pytest.raises(llm_service.LLMConfigurationError):
        orchestrator._llm_contract_mode()


def test_claims_mode_accepts_valid_document(repo, monkeypatch):
    r = repo("py_pass")
    monkeypatch.setenv("REPROLENS_LLM_CONTRACT", "claims")
    _ClaimsLLM.calls = []
    result = _analyze(monkeypatch, r.root, _valid_answer)
    assert result["llm_validation"] == {"valid": True, "violations": []}
    assert result["explanation"].startswith("Answer: Yes. CI Python value 3.11")
    assert _ClaimsLLM.calls == [{"json_mode": False}]


def test_claims_mode_falls_back_on_invalid_document(repo, monkeypatch):
    r = repo("py_pass")
    monkeypatch.setenv("REPROLENS_LLM_CONTRACT", "claims")
    monkeypatch.setenv("REPROLENS_LLM_JSON_MODE", "1")
    _ClaimsLLM.calls = []
    result = _analyze(monkeypatch, r.root, lambda qid: "Answer: Yes, everything matches.")
    assert result["llm_validation"]["valid"] is False
    assert any("[parse]" in v for v in result["llm_validation"]["violations"])
    assert result["explanation"].startswith("Answer: Yes.")
    assert "could not be fully validated" in result["explanation"]
    assert "everything matches" not in result["explanation"]
    assert _ClaimsLLM.calls == [{"json_mode": True}]


def test_response_keys_identical_in_both_modes(repo, monkeypatch):
    r = repo("py_pass")
    monkeypatch.setenv("REPROLENS_LLM_CONTRACT", "claims")
    claims_keys = set(_analyze(monkeypatch, r.root, _valid_answer))
    monkeypatch.setenv("REPROLENS_LLM_CONTRACT", "prose")

    class _Prose:
        provider = model = "mock"

        def generate(self, prompt):
            return "Answer: Unknown."

    monkeypatch.setattr(orchestrator, "LLMService", lambda: _Prose())
    prose = orchestrator.analyze_repository(r.root, question=PY_Q, use_sourcegraph=False,
                                            use_llm=True)
    assert claims_keys == set(prose)
    assert set(prose["llm_validation"]) == {"valid", "violations"}


@pytest.mark.parametrize("provider, key, value", [
    ("ollama", "format", "json"),
    ("openai-compatible", "response_format", {"type": "json_object"}),
])
def test_json_mode_payload(monkeypatch, provider, key, value):
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            body = {"response": "{}"} if provider == "ollama" else {
                "choices": [{"message": {"content": "{}"}}]}
            return json.dumps(body).encode("utf-8")

    def fake_urlopen(request, timeout=None):
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return _Response()

    monkeypatch.setattr(llm_service.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("REPROLENS_LLM_PROVIDER", provider)
    monkeypatch.setenv("REPROLENS_LLM_MODEL", "m")
    monkeypatch.setenv("REPROLENS_LLM_API_KEY", "test-key-not-real")
    service = llm_service.LLMService()
    service.generate("p")
    assert key not in captured["payload"]
    service.generate("p", json_mode=True)
    assert captured["payload"][key] == value
