"""Phase 4 renderer, deterministic fallback and pipeline (design v3, §5).

The renderer writes the user-facing explanation from the question contract,
the accepted claims document and the evidence bundle. Values and sources are
printed from the bundle (or P1), never from the claim text. Retrieved
excerpts are never rendered on any path (S1). Unknown
disclosures come only from the contract's two unknown sets (I6): model
``unknown`` claims, ``check_outcome: unknown`` and not-evaluable per-value
results are never rendered.

The fallback is the same renderer fed deterministic claims, after those claims
have passed the ordinary validator (decision 8).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from . import claims_contract as cc
from .claims_prompt import claims_prompt
from .claims_validator import KIND_SPEC, MAX_CLAIMS, validate_claims
from .evidence_bundle import build_evidence_bundle

STATIC_MESSAGE = (
    "ReproLens could not produce a grounded explanation for this analysis. "
    "Review the structured fingerprint and compatibility data directly."
)
_LEADS = {"yes": "Yes.", "no": "No.", "unknown": "Unknown."}
ROLE_LABELS = {
    "project_requirement": "Project requirement",
    "ci_runtime_declaration": "CI declaration",
    "repository_runtime_declaration": "Repository declaration",
    "observed_runtime": "Observed local runtime",
    "ci_runner": "CI runner label",
    "docker_base_image": "Dockerfile base image",
    "devcontainer_image": "Devcontainer image",
    "local_platform": "Local platform value",
    "other_recorded": "Recorded value",
}
_ACTION_TEXT = {
    "record_runtime": "Record the {label} version that actually runs locally (for example "
                      "`{command}`) and compare it with the CI declaration.",
    "inspect_ci_log": "Inspect the CI log of the setup step to see which {label} version "
                      "actually ran.",
    "resolve_dynamic_value": "Resolve {subject} to a literal version so it can be evaluated.",
    "reconcile_conflict": "Reconcile the conflicting values of {subject}.",
    "record_platform": "Record the local {subject} and compare it with the CI runner.",
    "pin_declaration": "Declare {subject} explicitly.",
}
_COMMANDS = {"python": "python --version", "node": "node --version",
             "java": "java -version", "ruby": "ruby --version"}


# ── Target keys (match the contract's unknown keys) ─────────────────────────


def target_key(target: dict) -> str:
    if set(target) == {"check"}:
        return f"check:{target['check']}"
    if set(target) == {"check", "ci_value", "source"}:
        return f"pv:{target['check']}:{target['ci_value']}"
    if set(target) == {"runtime", "side"}:
        return f"runtime:{target['runtime']}:{target['side']}"
    if set(target) == {"fact", "field"}:
        return f"fact:{target['fact']}"
    missing = target["missing"]
    return f"missing:{missing['section']}:{missing['field']}:{missing['side']}"


def _default_action(item: dict, bundle: dict) -> str | None:
    shape = item["shape"]
    target = item["target"]
    if shape == "U1":
        check = cc.index(bundle).get(target["check"])
        role = cc.check_role(check) if check else ""
        return {"platform_match_check": "record_platform",
                "observed_match_check": "record_runtime"}.get(role)
    if shape == "U2":
        return "resolve_dynamic_value"
    if shape == "U3":
        return "inspect_ci_log" if target["side"] == "ci" else "record_runtime"
    if shape == "U4":
        return "resolve_dynamic_value"
    if shape == "U5":
        return "reconcile_conflict"
    return "pin_declaration"


def _action_text(action: str, item: dict, bundle: dict) -> str:
    target = item["target"]
    runtime = target.get("runtime")
    if runtime is None and "check" in target:
        check = cc.index(bundle).get(target["check"])
        if check:
            runtime = check["feature"].split("_", 1)[0]
            if action == "record_platform":
                subject = check["feature"].replace("_match", "")
                return _ACTION_TEXT[action].format(subject=subject)
    if "fact" in target:
        subject = f"{target['field']} [{target['fact']}]"
    elif "missing" in target:
        missing = target["missing"]
        subject = f"the {missing['side']} {missing['field']} " + (
            "requirement" if missing["section"] == "requirements" else
            "declaration" if missing["section"] == "runtime_declarations" else "value"
        )
    elif "ci_value" in target:
        subject = f"CI value {target['ci_value']} ({target['source']})"
    else:
        subject = item.get("text", "this value")
    label = cc.RUNTIME_LABELS.get(runtime or "", runtime or "runtime")
    return _ACTION_TEXT[action].format(
        label=label, command=_COMMANDS.get(runtime or "", "--version"), subject=subject,
    )


# ── Sentences and evidence lines (bundle values only) ───────────────────────


def _sources(values: list[str]) -> str:
    return f" ({', '.join(values)})" if values else ""


def _requirement_text(check: dict, items: dict) -> str:
    for ref in check.get("inputs") or []:
        fact = items.get(ref)
        if fact and fact["section"] == "requirements" and cc.stateable_value(fact):
            return f" {fact['value']} [{ref}]"
    return ""


def _entry(check: dict, ci_value: str, source: str) -> dict | None:
    for entry in cc.per_value_entries(check):
        if entry["ci_value"].strip().lower() == str(ci_value).strip().lower() \
                and source in entry["sources"]:
            return entry
    return None


def _fact_sentence(fact: dict, bundle: dict) -> str:
    label = ROLE_LABELS[cc.fact_role(fact, bundle)]
    if cc.stateable_value(fact):
        return (f"{label} {fact['field']} is {fact['value']} [{fact['id']}]"
                f"{_sources(fact.get('sources') or [])}.")
    values = ", ".join(
        f"{e.get('value')}{_sources(e.get('sources') or [])}" for e in fact["declared_values"]
    )
    return f"{label} {fact['field']} has conflicting values {values} [{fact['id']}]."


def _prediction_sentence(p1: dict) -> str:
    from .llm_service import _prediction_interpretation

    text = _prediction_interpretation(
        {"prediction": p1["class"], "risk_score": p1["score"], "threshold": p1["threshold"]}
    )[1]
    return text.replace("This benchmark score", "[P1] This benchmark score", 1)


def _relation_sentence(assertion: dict, contract: dict, bundle: dict, items: dict) -> str:
    left, right = assertion["left"], assertion["right"]
    runtime = (contract.get("runtimes") or [""])[0]
    label = cc.RUNTIME_LABELS.get(runtime, runtime)
    if isinstance(left, dict):
        left_text = f"{label} {left['literal_version']}"
    else:
        fact = items[left]
        left_text = f"{ROLE_LABELS[cc.fact_role(fact, bundle)]} {fact['value']} [{left}]"
    if isinstance(right, dict):
        right_text = f"the constraint {right['literal_constraint']} stated in the question"
    else:
        right_text = f"the project requirement {items[right]['value']} [{right}]"
    relation = assertion["relation"]
    if relation in ("satisfies", "violates"):
        verb = "allows" if relation == "satisfies" else "excludes"
        return f"{right_text[0].upper()}{right_text[1:]} {verb} {left_text}. " \
               "This evaluates the named version only."
    return f"{left_text} {relation} {right_text}."


def _answer_sentence(claim: dict, contract: dict, bundle: dict, items: dict) -> str | None:
    kind, a = claim["kind"], claim["assertion"]
    if kind == "per_value_result":
        check = items[a["check"]]
        entry = _entry(check, a["ci_value"], a["source"])
        if entry is None or entry["result"] == cc.NOT_EVALUABLE:
            return None
        runtime = check["feature"].split("_", 1)[0]
        label = cc.RUNTIME_LABELS.get(runtime, runtime)
        return (f"CI {label} value {entry['ci_value']} ({a['source']}) {entry['result']} "
                f"the project requirement{_requirement_text(check, items)} [{check['id']}].")
    if kind == "check_outcome":
        check = items[a["check"]]
        if check["outcome"] == "unknown":
            return None
        meaning = (check.get("meaning") or "").rstrip(".")
        return f"{check['feature']} [{check['id']}] {check['outcome']}" + (
            f": {meaning}." if meaning else ".")
    if kind in ("fact_value", "conflict_values"):
        return _fact_sentence(items[a["fact"]], bundle)
    if kind == "relation":
        return _relation_sentence(a, contract, bundle, items)
    if kind == "prediction":
        return _prediction_sentence(contract["p1"])
    return None  # unknown and others: never rendered (I6)


def _evidence_line(claim: dict, contract: dict, bundle: dict, items: dict) -> str | None:
    kind, a = claim["kind"], claim["assertion"]
    if kind in ("fact_value", "conflict_values"):
        fact = items[a["fact"]]
        label = ROLE_LABELS[cc.fact_role(fact, bundle)]
        if cc.stateable_value(fact):
            return (f"- [{fact['id']}] {label}: {fact['field']} = {fact['value']}"
                    f"{_sources(fact.get('sources') or [])}")
        values = "; ".join(
            f"{e.get('value')}{_sources(e.get('sources') or [])}" for e in fact["declared_values"]
        )
        return f"- [{fact['id']}] {label}: {fact['field']} has conflicting values {values}"
    if kind == "check_outcome":
        check = items[a["check"]]
        if check["outcome"] == "unknown":
            return None  # guardrail 2: unknowns are disclosed only in Unknowns
        return f"- [{check['id']}] {check['feature']} = {check['value']} ({check['outcome']})"
    if kind == "per_value_result":
        check = items[a["check"]]
        entry = _entry(check, a["ci_value"], a["source"])
        if entry is None or entry["result"] == cc.NOT_EVALUABLE:
            return None  # disclosed only through material_unknowns (U2)
        return (f"- [{check['id']}] CI value {entry['ci_value']} ({a['source']}) "
                f"{entry['result']} the requirement")
    if kind == "prediction":
        p1 = contract["p1"]
        return (f"- [P1] Prototype prediction: class {p1['class']}, risk score "
                f"{p1['score']:g}, threshold {p1['threshold']:g}")
    # excerpt_quote is validated (and kept for audit) but never rendered:
    # retrieved text is attacker-controllable and must not reach the user
    # (Phase 4b finding S1).
    return None


def _how_lines(contract: dict, basis: list[dict], items: dict) -> list[str]:
    rule = contract["expected"]["rule"]
    lines: list[str] = []
    seen: set[str] = set()
    for claim in basis:
        a = claim["assertion"]
        if claim["kind"] in ("per_value_result", "check_outcome") and a["check"] not in seen:
            seen.add(a["check"])
            check = items[a["check"]]
            text = f"- [{check['id']}] {check['feature']}: {check.get('meaning', '')}".rstrip()
            if check.get("method"):
                text += f" Method: {check['method']}"
            lines.append(text)
        if claim["kind"] == "relation":
            runtime = (contract.get("runtimes") or [""])[0]
            method = cc.EVALUATORS.get(runtime, (None, "the recorded evaluator"))[1]
            lines.append(f"- The named version was evaluated by ReproLens with {method}.")
    if rule in ("R-FACTS", "R-DECL", "R-RUNNER"):
        lines.append("- Reported from the recorded configuration fact(s); declarations are "
                     "intentions, not observed runtimes.")
    if rule == "R-RISK":
        lines.append("- Prototype benchmark model signal; it is not repository evidence and "
                     "not a calibrated real-world probability.")
    if rule == "R-UNK":
        lines.append("- No recorded check establishes a definite answer to this question as "
                     "worded.")
    return lines or ["- Derived from the recorded checks listed above."]


# ── Renderer ────────────────────────────────────────────────────────────────


def render(contract: dict, document: dict, bundle: dict) -> str:
    """The five-section explanation from an accepted document."""
    items = cc.index(bundle)
    claims = {c["id"]: c for c in document["claims"]}
    basis = [claims[b] for b in document["answer"]["basis"]]
    expected = contract["expected"]

    answer: list[str] = []
    lead = _LEADS.get(document["answer"]["polarity"])
    if lead:
        answer.append(lead)
    if expected["rule"] == "R-UNK":
        answer.append(cc.UNKNOWN_SENTENCES[expected.get("reason", "unsupported")])
    for claim in basis:
        sentence = _answer_sentence(claim, contract, bundle, items)
        if sentence and sentence not in answer:
            answer.append(sentence)

    evidence: list[str] = []
    for claim in document["claims"]:
        line = _evidence_line(claim, contract, bundle, items)
        if line and line not in evidence:
            evidence.append(line)

    material = contract["material_unknowns"]
    unknown_lines = [f"- {item['text']}" for item in material] or [
        "- No material unknowns were recorded for this question."
    ]

    material_keys = {item["key"]: item for item in material}
    steps: list[str] = []
    for claim in document["claims"]:
        if claim["kind"] == "recommendation":
            key = target_key(claim["assertion"]["target"])
            if key in material_keys:
                text = _action_text(claim["assertion"]["action"], material_keys[key], bundle)
                if f"- {text}" not in steps:
                    steps.append(f"- {text}")
    for item in material:
        action = _default_action(item, bundle)
        if action:
            text = f"- {_action_text(action, item, bundle)}"
            if text not in steps:
                steps.append(text)

    sections = [
        "Answer: " + " ".join(answer),
        "Evidence:\n" + ("\n".join(evidence) or "- No recorded evidence was cited."),
        "How it was determined:\n" + "\n".join(_how_lines(contract, basis, items)),
        "Unknowns and limitations:\n" + "\n".join(unknown_lines),
    ]
    if steps:
        sections.append("Verification steps:\n" + "\n".join(steps))
    others = contract["other_unknowns"]
    if others:
        sections.append(
            "Other recorded unknowns (not material to this question): "
            + ", ".join(f"{item['target']['check']} "
                        f"{items[item['target']['check']]['feature']}" for item in others)
            + "."
        )
    return "\n\n".join(sections)


# ── Deterministic claims for the fallback ───────────────────────────────────


def _fact_claim(fact: dict) -> tuple[str, dict] | None:
    if cc.stateable_value(fact):
        return "fact_value", {"fact": fact["id"], "field": fact["field"],
                              "value": str(fact["value"])}
    if cc.stateable_conflict(fact):
        values = [
            {"value": str(e.get("value")), "source": source}
            for e in fact["declared_values"] for source in (e.get("sources") or [])
        ]
        if values and len(values) == sum(
            len(e.get("sources") or []) or 1 for e in fact["declared_values"]
        ):
            return "conflict_values", {"fact": fact["id"], "field": fact["field"],
                                       "values": values}
    return None


def deterministic_document(contract: dict, bundle: dict) -> dict:
    """The claims a perfect model would emit for the contract (design v3 §5.2)."""
    items = cc.index(bundle)
    expected, binding = contract["expected"], contract.get("binding") or {}
    rule = expected["rule"]
    basis_claims: list[tuple[str, dict]] = []
    context_claims: list[tuple[str, dict]] = []

    def per_value(entry):
        return "per_value_result", {
            "check": binding["check"], "ci_value": entry["ci_value"],
            "source": entry["sources"][0], "result": entry["result"],
        }

    relevant_facts = [items[r] for r in contract["relevant"]
                      if r.startswith("F") and r in items]
    if rule in ("R-EXISTS", "R-EVERY"):
        basis_claims += [per_value(e) for e in binding["entries"] if e["sources"]]
        if rule == "R-EVERY":
            basis_claims.append(("check_outcome", {"check": binding["check"],
                                                   "outcome": binding["aggregate"]}))
    elif rule == "R-NAMED":
        right = binding["right"]
        basis_claims.append(("relation", {
            "left": {"literal_version": binding["version"]},
            "relation": binding["result"],
            "right": right["fact"] if "fact" in right else {
                "literal_constraint": right["constraint"]},
        }))
    elif rule in ("R-DECL", "R-RUNNER", "R-FACTS"):
        for ref in binding["facts"]:
            claim = _fact_claim(items[ref])
            if claim:
                basis_claims.append(claim)
    elif rule == "R-LOCAL":
        for ref in binding["checks"]:
            basis_claims.append(("check_outcome", {"check": ref,
                                                   "outcome": items[ref]["outcome"]}))
    elif rule == "R-RISK":
        p1 = contract["p1"]
        basis_claims.append(("prediction", {
            "ref": "P1", "class": p1["class"], "score": p1["score"],
            "threshold": p1["threshold"], "comparison": p1["comparison"],
        }))
    else:  # R-UNK
        if binding.get("check"):
            basis_claims += [per_value(e) for e in binding["entries"] if e["sources"]]
        for fact in relevant_facts:
            claim = _fact_claim(fact)
            if claim:
                basis_claims.append(claim)
        for item in contract["material_unknowns"]:
            basis_claims.append(("unknown", {"target": item["target"],
                                             "reason": item["reason"]}))
    if rule not in ("R-UNK", "R-DECL", "R-RUNNER", "R-FACTS"):
        for fact in relevant_facts:
            claim = _fact_claim(fact)
            if claim and claim not in basis_claims:
                context_claims.append(claim)

    claims, basis = [], []
    for position, (kind, assertion) in enumerate(basis_claims + context_claims):
        if len(claims) >= MAX_CLAIMS:
            break
        claim_id = f"c{len(claims) + 1}"
        claims.append({"id": claim_id, "category": KIND_SPEC[kind][0], "kind": kind,
                       "assertion": assertion})
        if position < len(basis_claims):
            basis.append(claim_id)
    return {
        "schema": "reprolens.claims/1",
        "question_id": contract["question_id"],
        "answer": {"polarity": expected["polarity"], "basis": basis},
        "claims": claims,
    }


def fallback(contract: dict, bundle: dict, compatibility: dict | None) -> tuple[str, list[str]]:
    """Deterministic claims → ordinary validator → renderer (decision 8)."""
    from .evidence_validator import _safe_fallback

    document = deterministic_document(contract, bundle)
    check = validate_claims(json.dumps(document), contract, bundle)
    if not check.valid:
        return STATIC_MESSAGE, [
            f"internal defect: deterministic claims failed validation: {v}"
            for v in check.violations
        ]
    body = render(contract, check.document, bundle)
    return body + "\n\n" + _safe_fallback(compatibility, bundle), []


# ── Pipeline ────────────────────────────────────────────────────────────────


@dataclass
class ClaimsExplanation:
    explanation: str
    valid: bool
    violations: list[str] = field(default_factory=list)
    raw_output: str | None = None
    contract: dict | None = None


def explain_with_claims(
    llm: Any,
    question: str,
    compatibility: dict | None,
    prediction: Any,
    contexts: list[dict] | None,
    development_fingerprint: dict | None,
    ci_fingerprint: dict | None,
    json_mode: bool = False,
) -> ClaimsExplanation:
    from .llm_service import MAX_PROMPT_CONTEXTS

    bundle = build_evidence_bundle(
        compatibility, contexts, development_fingerprint, ci_fingerprint,
        max_contexts=MAX_PROMPT_CONTEXTS,
    )
    contract = cc.build_contract(question, bundle, prediction)
    prompt = claims_prompt(question, contract, bundle)
    raw = llm.generate(prompt, json_mode=True) if json_mode else llm.generate(prompt)
    result = validate_claims(raw, contract, bundle)
    defects = [f"internal defect: {d}" for d in contract["defects"]]
    if result.valid:
        return ClaimsExplanation(render(contract, result.document, bundle), True, defects,
                                 raw, contract)
    text, extra = fallback(contract, bundle, compatibility)
    return ClaimsExplanation(text, False, result.violations + extra + defects, raw, contract)
