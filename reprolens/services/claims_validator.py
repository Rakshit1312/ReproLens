"""Phase 4 claim validator (design v3, §3).

A pure function of (model output text, question contract, evidence bundle).
It never reads natural language. Stages, in order: parse → schema →
references and slot roles → values → unknown pairings → inferential claims →
answer and basis rule. The document is accepted only if every stage passes for
every claim (all-or-nothing, §3.7).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from . import claims_contract as cc

SCHEMA_ID = "reprolens.claims/1"
MAX_CLAIMS = 20
POLARITIES = ("yes", "no", "unknown", "not_yes_no")
OUTCOMES = ("passed", "failed", "unknown")
RESULTS = (cc.SATISFIES, cc.VIOLATES, cc.NOT_EVALUABLE)
RELATIONS = ("satisfies", "violates", "equals", "differs")
REASONS = (
    "check_unknown", "unsupported_constraint", "not_observed",
    "dynamic_value", "conflicting_values", "not_recorded",
)
ACTIONS = (
    "record_runtime", "inspect_ci_log", "resolve_dynamic_value",
    "reconcile_conflict", "record_platform", "pin_declaration",
)
_ID_RE = re.compile(r"^(?:[FCR][1-9]\d*|P1)$")
_CLAIM_ID_RE = re.compile(r"^c(?:[1-9]|1\d|20)$")

# kind -> (category, {slot: type})
KIND_SPEC: dict[str, tuple[str, dict[str, Any]]] = {
    "fact_value": ("factual", {"fact": "id", "field": "str", "value": "str"}),
    "conflict_values": ("factual", {"fact": "id", "field": "str", "values": "value_list"}),
    "check_outcome": ("factual", {"check": "id", "outcome": OUTCOMES}),
    "per_value_result": ("factual", {
        "check": "id", "ci_value": "str", "source": "str", "result": RESULTS,
    }),
    "unknown": ("factual", {"target": "target", "reason": REASONS}),
    "scoped_certainty": ("inferential", {"scope": "id_list"}),
    "relation": ("inferential", {"left": "left", "relation": RELATIONS, "right": "right"}),
    "prediction": ("factual", {
        "ref": "id", "class": "int01", "score": "unit", "threshold": "unit",
        "comparison": ("below", "at_or_above"),
    }),
    "excerpt_quote": ("factual", {"excerpt": "id", "quote": "str"}),
    "recommendation": ("recommendation", {"action": ACTIONS, "target": "target"}),
}
_TARGET_SHAPES = {
    frozenset({"check"}): "U1",
    frozenset({"check", "ci_value", "source"}): "U2",
    frozenset({"runtime", "side"}): "U3",
    frozenset({"fact", "field"}): "U4/U5",
    frozenset({"missing"}): "U6",
}
_SHAPE_REASONS = {
    "U1": {"check_unknown"},
    "U2": {"unsupported_constraint"},
    "U3": {"not_observed"},
    "U4/U5": {"dynamic_value", "conflicting_values"},
    "U6": {"not_recorded"},
}
# Which recommendation actions fit which target shapes.
_SHAPE_ACTIONS = {
    "U1": {"record_platform", "record_runtime"},
    "U2": {"resolve_dynamic_value", "pin_declaration"},
    "U3": {"record_runtime", "inspect_ci_log"},
    "U4/U5": {"resolve_dynamic_value", "reconcile_conflict", "pin_declaration"},
    "U6": {"pin_declaration"},
}
# Kinds allowed in the answer basis, per rule (design v3 §3.6).
_BASIS_KINDS = {
    "R-EXISTS": {"per_value_result", "fact_value", "conflict_values"},
    "R-EVERY": {"per_value_result", "check_outcome", "fact_value", "conflict_values"},
    "R-NAMED": {"relation", "fact_value"},
    "R-DECL": {"fact_value", "conflict_values"},
    "R-RUNNER": {"fact_value"},
    "R-LOCAL": {"check_outcome"},
    "R-FACTS": {"fact_value", "conflict_values"},
    "R-RISK": {"prediction"},
    "R-UNK": {"unknown", "fact_value", "conflict_values", "per_value_result"},
}


class ClaimError(Exception):
    def __init__(self, stage: str, code: str, detail: str, claim_id: str | None = None):
        super().__init__(detail)
        self.stage, self.code, self.detail, self.claim_id = stage, code, detail, claim_id

    def as_dict(self) -> dict:
        return {"claim_id": self.claim_id, "stage": self.stage, "code": self.code,
                "detail": self.detail}

    def message(self) -> str:
        where = f"claim {self.claim_id}" if self.claim_id else "document"
        return f"[{self.stage}] {where}: {self.detail}"


@dataclass
class ClaimsValidation:
    valid: bool
    violations: list[str] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    document: dict | None = None


# ── Parse and schema ────────────────────────────────────────────────────────


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate key(s) {sorted({k for k in keys if keys.count(k) > 1})}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"non-finite number {name}")


def parse_document(text: Any) -> dict:
    """Strict JSON: one object and nothing else. No repair, no extraction."""
    if not isinstance(text, str) or not text.strip():
        raise ClaimError("parse", "empty", "the model returned no JSON document")
    try:
        document = json.loads(
            text.strip(), object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, json.JSONDecodeError) as exc:
        raise ClaimError("parse", "not_json", f"not a single JSON document ({exc})") from None
    if not isinstance(document, dict):
        raise ClaimError("parse", "not_object", "the JSON document is not an object")
    return document


def _exact_keys(obj: Any, keys: set[str], where: str, claim_id=None) -> None:
    if not isinstance(obj, dict):
        raise ClaimError("schema", "type", f"{where} must be an object", claim_id)
    if set(obj) != keys:
        extra, missing = sorted(set(obj) - keys), sorted(keys - set(obj))
        raise ClaimError(
            "schema", "keys",
            f"{where} has unexpected fields {extra} or is missing {missing}", claim_id,
        )


def _is_str(x):
    return isinstance(x, str) and x.strip() != ""


def _check_slot(kind: str, slot: str, spec: Any, value: Any, claim_id: str) -> None:
    def bad(msg):
        raise ClaimError("schema", "slot", f"{kind}.{slot} {msg}", claim_id)

    if isinstance(spec, tuple):
        if value not in spec or not isinstance(value, str):
            bad(f"must be one of {list(spec)}")
    elif spec == "id":
        if not isinstance(value, str) or not _ID_RE.match(value):
            bad("must be an evidence ID (F#, C#, R#, P1)")
    elif spec == "str":
        if not _is_str(value):
            bad("must be a non-empty string")
    elif spec == "int01":
        if isinstance(value, bool) or value not in (0, 1) or not isinstance(value, int):
            bad("must be 0 or 1")
    elif spec == "unit":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            bad("must be a number")
    elif spec == "id_list":
        if not isinstance(value, list) or not value or not all(
            isinstance(v, str) and _ID_RE.match(v) for v in value
        ) or len(set(value)) != len(value):
            bad("must be a non-empty list of distinct evidence IDs")
    elif spec == "value_list":
        if not isinstance(value, list) or not value:
            bad("must be a non-empty list")
        for entry in value:
            _exact_keys(entry, {"value", "source"}, f"{kind}.{slot} entry", claim_id)
            if not (_is_str(entry["value"]) and _is_str(entry["source"])):
                bad("entries need string value and source")
    elif spec == "target":
        _target_shape(value, kind, claim_id)
    elif spec == "left":
        if isinstance(value, dict):
            _exact_keys(value, {"literal_version"}, f"{kind}.left", claim_id)
            if not _is_str(value["literal_version"]):
                bad("literal_version must be a string")
        elif not (isinstance(value, str) and _ID_RE.match(value)):
            bad("must be an evidence ID or {literal_version}")
    elif spec == "right":
        if isinstance(value, dict):
            _exact_keys(value, {"literal_constraint"}, f"{kind}.right", claim_id)
            if not _is_str(value["literal_constraint"]):
                bad("literal_constraint must be a string")
        elif not (isinstance(value, str) and _ID_RE.match(value)):
            bad("must be an evidence ID or {literal_constraint}")


def _target_shape(target: Any, kind: str, claim_id: str) -> str:
    if not isinstance(target, dict) or frozenset(target) not in _TARGET_SHAPES:
        raise ClaimError("schema", "target", f"{kind}.target has no allowed shape", claim_id)
    shape = _TARGET_SHAPES[frozenset(target)]
    if shape == "U6":
        _exact_keys(target["missing"], {"section", "field", "side"}, f"{kind}.target.missing",
                    claim_id)
        missing = target["missing"]
        if missing["section"] not in ("requirements", "runtime_declarations", "platform") \
                or missing["side"] not in ("repository", "ci") or not _is_str(missing["field"]):
            raise ClaimError("schema", "target", f"{kind}.target.missing is malformed", claim_id)
    elif shape == "U3":
        if target["side"] not in ("local", "ci") or not _is_str(target["runtime"]):
            raise ClaimError("schema", "target", f"{kind}.target runtime/side is malformed",
                             claim_id)
    else:
        for key, value in target.items():
            if not _is_str(value):
                raise ClaimError("schema", "target", f"{kind}.target.{key} must be a string",
                                 claim_id)
    return shape


def check_schema(document: dict) -> None:
    _exact_keys(document, {"schema", "question_id", "answer", "claims"}, "document")
    if document["schema"] != SCHEMA_ID:
        raise ClaimError("schema", "version", f"schema must be {SCHEMA_ID!r}")
    if not _is_str(document["question_id"]):
        raise ClaimError("schema", "question_id", "question_id must be a string")
    answer = document["answer"]
    _exact_keys(answer, {"polarity", "basis"}, "answer")
    if answer["polarity"] not in POLARITIES:
        raise ClaimError("schema", "polarity", f"answer.polarity must be one of {POLARITIES}")
    if not isinstance(answer["basis"], list) or not all(
        isinstance(b, str) for b in answer["basis"]
    ) or len(set(answer["basis"])) != len(answer["basis"]):
        raise ClaimError("schema", "basis", "answer.basis must be a list of distinct claim IDs")
    claims = document["claims"]
    if not isinstance(claims, list) or len(claims) > MAX_CLAIMS:
        raise ClaimError("schema", "claims", f"claims must be a list of at most {MAX_CLAIMS}")
    seen = set()
    for claim in claims:
        _exact_keys(claim, {"id", "category", "kind", "assertion"}, "claim")
        claim_id = claim["id"]
        if not isinstance(claim_id, str) or not _CLAIM_ID_RE.match(claim_id) or claim_id in seen:
            raise ClaimError("schema", "claim_id", f"invalid or duplicate claim id {claim_id!r}")
        seen.add(claim_id)
        kind = claim["kind"]
        if kind not in KIND_SPEC:
            raise ClaimError("schema", "kind", f"unknown kind {kind!r}", claim_id)
        category, slots = KIND_SPEC[kind]
        if claim["category"] != category:
            raise ClaimError("schema", "category", f"{kind} must have category {category!r}",
                             claim_id)
        _exact_keys(claim["assertion"], set(slots), f"{kind}.assertion", claim_id)
        for slot, spec in slots.items():
            _check_slot(kind, slot, spec, claim["assertion"][slot], claim_id)


# ── Per-claim stages ────────────────────────────────────────────────────────


def _norm(value: Any) -> str:
    text = str(value).strip().strip("\"'`").strip().lower()
    return text[1:] if re.match(r"^v\d", text) else text


def _appears_in_question(literal: str, question: str, constraint: bool = False) -> bool:
    if constraint:
        return re.sub(r"\s+", "", literal.lower()) in re.sub(r"\s+", "", question.lower())
    return bool(re.search(
        r"(?<![\w.])" + re.escape(literal.strip().lower()) + r"(?![\w.])", question.lower()
    ))


class _Context:
    def __init__(self, contract: dict, bundle: dict):
        self.contract, self.bundle = contract, bundle
        self.items = cc.index(bundle)
        self.p1 = contract.get("p1")

    def get(self, ref: str, claim_id: str, slot: str) -> dict:
        if ref == "P1":
            if self.p1 is None:
                raise ClaimError("reference", "missing_p1",
                                 f"{slot} references P1, but no prediction is available",
                                 claim_id)
            return self.p1
        if ref not in self.items:
            raise ClaimError("reference", "unknown_id", f"{slot} references unknown ID {ref}",
                             claim_id)
        return self.items[ref]

    def role(self, ref: str) -> str:
        if ref == "P1":
            return "prediction"
        item = self.items[ref]
        if ref.startswith("F"):
            return cc.fact_role(item, self.bundle)
        if ref.startswith("C"):
            return cc.check_role(item)
        return "retrieved_excerpt"


def _require(cond: bool, stage: str, code: str, detail: str, claim_id: str) -> None:
    if not cond:
        raise ClaimError(stage, code, detail, claim_id)


def _validate_fact_value(a, ctx, cid):
    fact = ctx.get(a["fact"], cid, "fact")
    _require(a["fact"].startswith("F"), "reference", "slot_role", "fact must be an F# ID", cid)
    _require(cc.stateable_value(fact), "reference", "slot_role",
             f"{a['fact']} has no single recorded value", cid)
    _require(a["field"] == fact["field"], "value", "field",
             f"{a['fact']} records field {fact['field']!r}, not {a['field']!r}", cid)
    _require(_norm(a["value"]) == _norm(fact["value"]), "value", "value",
             f"{a['fact']} records {fact['value']!r}, not {a['value']!r}", cid)


def _validate_conflict_values(a, ctx, cid):
    fact = ctx.get(a["fact"], cid, "fact")
    _require(a["fact"].startswith("F") and cc.stateable_conflict(fact), "reference",
             "slot_role", f"{a['fact']} is not a fact with recorded conflicting values", cid)
    _require(a["field"] == fact["field"], "value", "field",
             f"{a['fact']} records field {fact['field']!r}, not {a['field']!r}", cid)
    recorded = {
        (_norm(e.get("value")), source)
        for e in fact["declared_values"] for source in (e.get("sources") or [""])
    }
    claimed = {(_norm(e["value"]), e["source"]) for e in a["values"]}
    _require(claimed == recorded and len(claimed) == len(a["values"]), "value", "values",
             f"{a['fact']} records exactly {sorted(recorded)}", cid)


def _validate_check_outcome(a, ctx, cid):
    check = ctx.get(a["check"], cid, "check")
    _require(a["check"].startswith("C"), "reference", "slot_role", "check must be a C# ID", cid)
    _require(a["outcome"] == check["outcome"], "value", "outcome",
             f"{a['check']} outcome is {check['outcome']}, not {a['outcome']}", cid)


def _validate_per_value(a, ctx, cid):
    check = ctx.get(a["check"], cid, "check")
    _require(a["check"].startswith("C") and ctx.role(a["check"]) == "requirement_check",
             "reference", "slot_role", f"{a['check']} is not a requirement check", cid)
    entry = next(
        (e for e in cc.per_value_entries(check)
         if _norm(e["ci_value"]) == _norm(a["ci_value"]) and a["source"] in e["sources"]),
        None,
    )
    _require(entry is not None, "value", "per_value",
             f"{a['check']} records no CI value {a['ci_value']!r} at {a['source']!r}", cid)
    _require(entry["result"] == a["result"], "value", "result",
             f"{a['check']} records {entry['result']} for {a['ci_value']!r}, "
             f"not {a['result']}", cid)


def _target_true(target: dict, shape: str, reason: str | None, ctx: _Context, cid: str) -> None:
    """The target is currently unknown, under ``reason`` (or any paired reason)."""
    bundle = ctx.bundle
    if reason is not None:
        _require(reason in _SHAPE_REASONS[shape], "unknown", "pairing",
                 f"reason {reason!r} is not allowed for a {shape} target", cid)
    if shape == "U1":
        check = ctx.get(target["check"], cid, "target.check")
        _require(target["check"].startswith("C") and check["outcome"] == "unknown",
                 "unknown", "U1", f"{target['check']} is not an unknown check", cid)
    elif shape == "U2":
        check = ctx.get(target["check"], cid, "target.check")
        ok = target["check"].startswith("C") and any(
            _norm(e["ci_value"]) == _norm(target["ci_value"])
            and target["source"] in e["sources"] and e["result"] == cc.NOT_EVALUABLE
            for e in cc.per_value_entries(check)
        )
        _require(ok, "unknown", "U2",
                 f"{target['check']} has no not-evaluable value {target['ci_value']!r} "
                 f"at {target['source']!r}", cid)
    elif shape == "U3":
        _require(not cc.observed(bundle, target["runtime"], target["side"]), "unknown", "U3",
                 f"a {target['runtime']} runtime was observed on the {target['side']} side",
                 cid)
    elif shape == "U4/U5":
        fact = ctx.get(target["fact"], cid, "target.fact")
        _require(target["fact"].startswith("F") and fact["field"] == target["field"],
                 "unknown", "U4/U5", f"{target['fact']} does not record {target['field']!r}",
                 cid)
        dynamic = cc.stateable_value(fact) and cc.is_dynamic(fact["value"])
        conflict = bool(fact.get("conflict"))
        if reason == "dynamic_value":
            _require(dynamic, "unknown", "U4", f"{target['fact']} is not dynamic", cid)
        elif reason == "conflicting_values":
            _require(conflict, "unknown", "U5", f"{target['fact']} is not conflicting", cid)
        else:
            _require(dynamic or conflict, "unknown", "U4/U5",
                     f"{target['fact']} is established", cid)
    else:  # U6
        missing = target["missing"]
        _require(not cc.facts_for(bundle, missing["section"], missing["field"], missing["side"]),
                 "unknown", "U6",
                 f"a {missing['section']}/{missing['field']} fact exists on the "
                 f"{missing['side']} side", cid)


def _validate_unknown(a, ctx, cid):
    shape = _TARGET_SHAPES[frozenset(a["target"])]
    _target_true(a["target"], shape, a["reason"], ctx, cid)


def _validate_recommendation(a, ctx, cid):
    shape = _TARGET_SHAPES[frozenset(a["target"])]
    _require(a["action"] in _SHAPE_ACTIONS[shape], "unknown", "action",
             f"action {a['action']!r} does not apply to a {shape} target", cid)
    _target_true(a["target"], shape, None, ctx, cid)
    if shape == "U3" and a["action"] == "inspect_ci_log":
        _require(a["target"]["side"] == "ci", "unknown", "action",
                 "inspect_ci_log applies to the CI side only", cid)
    if shape == "U1":
        role = ctx.role(a["target"]["check"])
        wanted = "platform_match_check" if a["action"] == "record_platform" else \
            "observed_match_check"
        _require(role == wanted, "unknown", "action",
                 f"{a['action']} does not apply to {a['target']['check']}", cid)


def _validate_scoped_certainty(a, ctx, cid):
    for ref in a["scope"]:
        item = ctx.get(ref, cid, "scope")
        if ref == "P1":
            continue
        if ref.startswith("R"):
            raise ClaimError("reference", "slot_role", "scope may not contain R# IDs", cid)
        if ref.startswith("C"):
            _require(item["outcome"] != "unknown", "inference", "scope",
                     f"{ref} is unknown, so it is not established", cid)
        else:
            _require(cc.established_fact(item), "inference", "scope",
                     f"{ref} has no single literal value, so it is not established", cid)


def _relation_operand_value(ref, ctx, cid, slot, roles):
    item = ctx.get(ref, cid, slot)
    _require(ref.startswith("F") and ctx.role(ref) in roles, "reference", "slot_role",
             f"{slot} {ref} has role {ctx.role(ref) if ref in ctx.items else '?'}, "
             f"expected one of {sorted(roles)}", cid)
    _require(cc.established_fact(item), "inference", "operand",
             f"{slot} {ref} has no single literal value", cid)
    return str(item["value"]), item["field"]


_DECLARATION_ROLES = {"ci_runtime_declaration", "repository_runtime_declaration"}


def _validate_relation(a, ctx, cid):
    question = ctx.contract["question"]
    runtimes: set[str] = set()
    left, right, relation = a["left"], a["right"], a["relation"]
    if isinstance(left, str):
        left_value, runtime = _relation_operand_value(left, ctx, cid, "left", _DECLARATION_ROLES)
        runtimes.add(runtime)
    else:
        left_value = left["literal_version"]
        _require(_appears_in_question(left_value, question), "inference", "literal",
                 f"literal_version {left_value!r} does not appear in the question", cid)
    if relation in ("satisfies", "violates"):
        if isinstance(right, str):
            right_value, runtime = _relation_operand_value(
                right, ctx, cid, "right", {"project_requirement"})
            runtimes.add(runtime)
        else:
            right_value = right["literal_constraint"]
            _require(_appears_in_question(right_value, question, constraint=True),
                     "inference", "literal",
                     f"literal_constraint {right_value!r} does not appear in the question", cid)
        if not runtimes:
            runtimes = set(ctx.contract.get("runtimes") or [])
        _require(len(runtimes) == 1, "inference", "runtime",
                 "the relation's runtime is not determined", cid)
        runtime = runtimes.pop()
        evaluator = cc.EVALUATORS.get(runtime)
        _require(evaluator is not None, "inference", "evaluator",
                 f"no evaluator for {runtime} requirements", cid)
        result = evaluator[0](right_value, left_value)
        _require(result is not None, "inference", "undecidable",
                 f"{left_value} against {right_value} is not decidable", cid)
        actual = "satisfies" if result == 0 else "violates"
        _require(actual == relation, "inference", "relation",
                 f"{left_value} {actual} {right_value}, not {relation}", cid)
    else:
        _require(isinstance(right, str), "schema", "slot",
                 "equals/differs needs a declaration fact on the right", cid)
        right_value, _ = _relation_operand_value(right, ctx, cid, "right", _DECLARATION_ROLES)
        actual = "equals" if _norm(left_value) == _norm(right_value) else "differs"
        _require(actual == relation, "inference", "relation",
                 f"{left_value} {actual} {right_value}, not {relation}", cid)


def _validate_prediction(a, ctx, cid):
    _require(a["ref"] == "P1", "reference", "slot_role", "ref must be P1", cid)
    p1 = ctx.get("P1", cid, "ref")
    _require(a["class"] == p1["class"], "value", "class",
             f"P1 class is {p1['class']}, not {a['class']}", cid)
    _require(abs(float(a["score"]) - p1["score"]) < 1e-9, "value", "score",
             f"P1 score is {p1['score']}, not {a['score']}", cid)
    _require(abs(float(a["threshold"]) - p1["threshold"]) < 1e-9, "value", "threshold",
             f"P1 threshold is {p1['threshold']}, not {a['threshold']}", cid)
    _require(a["comparison"] == p1["comparison"], "value", "comparison",
             f"P1 comparison is {p1['comparison']}, not {a['comparison']}", cid)


def _validate_excerpt(a, ctx, cid):
    item = ctx.get(a["excerpt"], cid, "excerpt")
    _require(a["excerpt"].startswith("R"), "reference", "slot_role",
             "excerpt must be an R# ID", cid)
    _require(len(a["quote"].strip()) >= 3 and a["quote"] in item.get("text", ""), "value",
             "quote", f"the quote is not a verbatim substring of {a['excerpt']}", cid)


_VALIDATORS = {
    "fact_value": _validate_fact_value,
    "conflict_values": _validate_conflict_values,
    "check_outcome": _validate_check_outcome,
    "per_value_result": _validate_per_value,
    "unknown": _validate_unknown,
    "scoped_certainty": _validate_scoped_certainty,
    "relation": _validate_relation,
    "prediction": _validate_prediction,
    "excerpt_quote": _validate_excerpt,
    "recommendation": _validate_recommendation,
}


# ── Answer and basis rules (design v3 §3.6) ─────────────────────────────────


def _answer_error(detail: str, code: str = "basis") -> ClaimError:
    return ClaimError("answer", code, detail)


def _covered_facts(basis: list[dict]) -> set[str]:
    return {c["assertion"]["fact"] for c in basis if c["kind"] in ("fact_value", "conflict_values")}


def check_answer(document: dict, contract: dict) -> None:
    expected = contract["expected"]
    answer = document["answer"]
    if document["question_id"] != contract["question_id"]:
        raise ClaimError("answer", "question_id",
                         "question_id does not match the question contract")
    if answer["polarity"] != expected["polarity"]:
        raise _answer_error(
            f"answer polarity {answer['polarity']!r} is not the established answer "
            f"{expected['polarity']!r}", "polarity")
    claims = {c["id"]: c for c in document["claims"]}
    missing = [b for b in answer["basis"] if b not in claims]
    if missing:
        raise _answer_error(f"basis references unknown claim(s) {missing}")
    basis = [claims[b] for b in answer["basis"]]
    rule = expected["rule"]
    allowed = _BASIS_KINDS[rule]
    wrong = [c["id"] for c in basis if c["kind"] not in allowed]
    if wrong:
        raise _answer_error(f"basis claim(s) {wrong} are not allowed under {rule}")
    binding = contract.get("binding") or {}
    relevant = set(contract.get("relevant") or [])

    if rule in ("R-EXISTS", "R-EVERY"):
        pvs = [c for c in basis if c["kind"] == "per_value_result"]
        for c in pvs:  # guardrail 3: the exact contract check and values
            a = c["assertion"]
            if a["check"] != binding["check"]:
                raise _answer_error(f"{c['id']} cites {a['check']}, not the deciding check "
                                    f"{binding['check']}")
            if a["result"] != binding["result"]:
                raise _answer_error(f"{c['id']} has result {a['result']}, not the deciding "
                                    f"result {binding['result']}")
            if not any(_norm(e["ci_value"]) == _norm(a["ci_value"])
                       and a["source"] in e["sources"] for e in binding["entries"]):
                raise _answer_error(f"{c['id']} cites a CI value the answer does not rest on")
        for c in basis:
            if c["kind"] == "check_outcome":
                a = c["assertion"]
                if rule == "R-EXISTS":
                    raise _answer_error("the aggregate check outcome may not be in an "
                                        "R-EXISTS basis")
                if a["check"] != binding["check"] or a["outcome"] != binding["aggregate"]:
                    raise _answer_error(f"{c['id']} is not the deciding check with an "
                                        "agreeing outcome")
            if c["kind"] in ("fact_value", "conflict_values") and \
                    c["assertion"]["fact"] not in relevant:
                raise _answer_error(f"{c['id']} cites a fact unrelated to the question")
        if rule == "R-EXISTS" and not pvs:
            raise _answer_error("R-EXISTS needs at least one per-value result with the "
                                "deciding result")
        if rule == "R-EVERY":
            for entry in binding["entries"]:
                if not any(_norm(c["assertion"]["ci_value"]) == _norm(entry["ci_value"])
                           for c in pvs):
                    raise _answer_error(f"R-EVERY needs a per-value result for CI value "
                                        f"{entry['ci_value']}")
    elif rule == "R-NAMED":
        right = binding["right"]
        matching = [
            c for c in basis if c["kind"] == "relation"
            and isinstance(c["assertion"]["left"], dict)
            and _norm(c["assertion"]["left"]["literal_version"]) == _norm(binding["version"])
            and c["assertion"]["relation"] == binding["result"]
            and (
                c["assertion"]["right"] == right.get("fact")
                if "fact" in right
                else isinstance(c["assertion"]["right"], dict)
                and re.sub(r"\s+", "", c["assertion"]["right"]["literal_constraint"])
                == re.sub(r"\s+", "", right["constraint"])
            )
        ]
        if not matching:
            raise _answer_error("R-NAMED needs the relation between the named version and "
                                "the contract's requirement or constraint")
        for c in basis:
            if c["kind"] == "fact_value" and c["assertion"]["fact"] not in relevant:
                raise _answer_error(f"{c['id']} cites a fact unrelated to the question")
    elif rule in ("R-DECL", "R-RUNNER", "R-FACTS"):
        covered = _covered_facts(basis)
        if covered != set(binding["facts"]):
            raise _answer_error(f"{rule} needs exactly the facts {binding['facts']} in the basis")
    elif rule == "R-LOCAL":
        cited = {c["assertion"]["check"] for c in basis}
        if cited != set(binding["checks"]):
            raise _answer_error(f"R-LOCAL needs exactly the checks {binding['checks']}")
    elif rule == "R-RISK":
        if len(basis) != 1:
            raise _answer_error("R-RISK needs exactly the prediction claim")
    elif rule == "R-UNK":
        for c in basis:
            a = c["assertion"]
            ref = a.get("fact") or a.get("check")
            if c["kind"] == "unknown":
                ref = a["target"].get("check") or a["target"].get("fact")
            if ref is not None and ref not in relevant:
                raise _answer_error(f"{c['id']} cites {ref}, which is not relevant to the "
                                    "question")
            if c["kind"] == "per_value_result" and binding.get("check") \
                    and a["check"] != binding["check"]:
                raise _answer_error(f"{c['id']} cites a check other than the question's")


# ── Public entry point ──────────────────────────────────────────────────────


def validate_claims(text: Any, contract: dict, bundle: dict) -> ClaimsValidation:
    """Validate a claims document. All-or-nothing (design v3 §3.7)."""
    failures: list[ClaimError] = []
    try:
        document = parse_document(text)
        check_schema(document)
    except ClaimError as error:
        return ClaimsValidation(False, [error.message()], [error.as_dict()], None)
    ctx = _Context(contract, bundle)
    for claim in document["claims"]:
        try:
            _VALIDATORS[claim["kind"]](claim["assertion"], ctx, claim["id"])
        except ClaimError as error:
            failures.append(error)
    try:
        check_answer(document, contract)
    except ClaimError as error:
        failures.append(error)
    if failures:
        return ClaimsValidation(
            False, [f.message() for f in failures], [f.as_dict() for f in failures], document,
        )
    return ClaimsValidation(True, [], [], document)
