"""Phase 4 question contract (design v3, §4).

Built deterministically from (question, evidence bundle, prediction) before
any model call. It fixes what the question may be answered with:

* the template and the evidence IDs relevant to it;
* the typed expected answer: the only legal polarity and the basis rule;
* the binding: the exact check, CI values and facts the basis must reference;
* the material and other unknowns, the only unknowns ever disclosed (I6);
* P1, the prototype prediction, only when it is well formed (I7).

Template coverage reuses the Phase 3.3b resolver vocabulary, so wording the
resolver does not model stays unsupported and is answered Unknown.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any

from ..version_constraints import npm_requirement_violation, requirement_violation
from . import evidence_validator as ev
from .evidence_bundle import question_concerns_prediction, relevant_checks

# Definite requirement answers: Python and Node only (design v3 §7.4). Java
# requirements are recorded as bare compiler levels and are not evaluable.
EVALUATORS = {
    "python": (requirement_violation, "PEP 440 version comparison"),
    "node": (npm_requirement_violation, "npm semver range semantics"),
}
RUNTIME_LABELS = {"python": "Python", "node": "Node.js", "java": "Java", "ruby": "Ruby"}
SATISFIES, VIOLATES, NOT_EVALUABLE = "satisfies", "violates", "not_evaluable"
_RESULT_NAMES = {"satisfies": SATISFIES, "violates": VIOLATES, "not evaluable": NOT_EVALUABLE}

# Fixed R-UNK sentences, chosen by the contract (design v3 §5.1).
UNKNOWN_SENTENCES = {
    "unsupported": (
        "ReproLens does not map this question's wording to a single recorded check "
        "with a known polarity, so it is not answered Yes or No."
    ),
    "fact_unavailable": "The fact this question asks about is not recorded.",
    "not_evaluable": (
        "The requirement could not be evaluated for every recorded CI value, so the "
        "answer is not established."
    ),
    "no_values": "No CI value was evaluated against the requirement.",
    # Q2: an absent check and an existing check with an unknown outcome are
    # different evidence states and are worded differently.
    "check_absent": (
        "ReproLens recorded no check that compares these values, so the answer is not "
        "established."
    ),
    "check_unknown": (
        "The deciding check exists, but its outcome is unknown, so the answer is not "
        "established."
    ),
    "risk_unavailable": "No prototype prediction is available for this analysis.",
    "inconsistent": (
        "The recorded per-value results and the recorded check outcome disagree, so "
        "the answer is not established."
    ),
    "no_evaluator": "ReproLens has no evaluator for this runtime's requirement.",
}

_PLATFORM_MATCH = ("os_match", "architecture_match", "libc_match")
_FACT_COMMON = frozenset(
    "which what is are does do the a an in on by of for with to from at version "
    "versions value values".split()
)
_RUNNER_FACT_WORDS = frozenset(
    "operating system os run runs runner runners runs-on label labels image use uses "
    "platform".split()
)
_RUNNER_FACT_REQUIRED = frozenset("operating os runner runners runs-on platform".split())
_DECLARE_FACT_WORDS = frozenset(
    "declare declares declared configure configures configured specify specifies "
    "specified set pin pins pinned".split()
)
_REQUIREMENT_FACT_WORDS = frozenset("require requires".split())
_DOCKER_FACT_WORDS = frozenset("docker dockerfile base image container use uses from".split())


# ── Roles and evidence lookups ──────────────────────────────────────────────


def ci_label(bundle: dict) -> str:
    return bundle["fingerprint_labels"]["ci"]


def fact_role(fact: dict, bundle: dict) -> str:
    """Derived role of a fact (design v3 §3.2)."""
    section, field = fact["section"], fact["field"]
    if section == "requirements":
        return "project_requirement"
    if section == "runtime_declarations":
        if fact["fingerprint"] == ci_label(bundle):
            return "ci_runtime_declaration"
        return "repository_runtime_declaration"
    if section == "runtimes":
        return "observed_runtime"
    if section == "platform":
        named = {
            "ci_runner": "ci_runner",
            "docker_base_image": "docker_base_image",
            "devcontainer_image": "devcontainer_image",
        }
        if field in named:
            return named[field]
        if field in ("os", "architecture", "libc"):
            return "local_platform"
    return "other_recorded"


def check_role(check: dict) -> str:
    feature = check["feature"]
    if feature.endswith("_requirement_violation"):
        return "requirement_check"
    if feature.endswith(("_declaration_version_match", "_declaration_major_difference")):
        return "declaration_match_check"
    if feature in _PLATFORM_MATCH:
        return "platform_match_check"
    if feature.endswith(("_version_match", "_major_difference")):
        return "observed_match_check"
    return "other_check"


def index(bundle: dict) -> dict[str, dict]:
    items: dict[str, dict] = {}
    for key in ("facts", "checks", "retrieved"):
        for item in bundle.get(key) or []:
            items[item["id"]] = item
    return items


def stateable_value(fact: dict) -> bool:
    """A single recorded value (not a conflict)."""
    return "value" in fact and not fact.get("conflict")


def stateable_conflict(fact: dict) -> bool:
    return bool(fact.get("conflict")) and isinstance(fact.get("declared_values"), list)


def is_dynamic(value: Any) -> bool:
    return "${{" in str(value)


def established_fact(fact: dict) -> bool:
    return stateable_value(fact) and not is_dynamic(fact["value"])


def observed(bundle: dict, runtime: str, side: str) -> bool:
    """An observed runtime fact exists for this runtime on this side."""
    for fact in bundle["facts"]:
        if fact["section"] == "runtimes" and fact["field"] == runtime:
            if (fact["fingerprint"] == ci_label(bundle)) == (side == "ci"):
                return True
    return False


def facts_for(bundle: dict, section: str, field: str, side: str | None = None) -> list[dict]:
    found = []
    for fact in bundle["facts"]:
        if fact["section"] != section or fact["field"] != field:
            continue
        if side is not None and (fact["fingerprint"] == ci_label(bundle)) != (side == "ci"):
            continue
        found.append(fact)
    return found


def per_value_entries(check: dict) -> list[dict]:
    """per_ci_value entries with result names normalised to the claim enum."""
    return [
        {
            "ci_value": str(entry["ci_value"]),
            "sources": list(entry.get("sources") or []),
            "result": _RESULT_NAMES.get(entry.get("result"), NOT_EVALUABLE),
        }
        for entry in check.get("per_ci_value") or []
    ]


def p1_from(prediction: Any) -> dict | None:
    """P1 exists only for a well-formed prediction (design v3 §4.1, I7)."""
    if not isinstance(prediction, dict):
        return None
    cls = prediction.get("prediction")
    score = prediction.get("risk_score")
    threshold = prediction.get("threshold")

    def unit(x: Any) -> bool:
        return (
            isinstance(x, (int, float)) and not isinstance(x, bool)
            and math.isfinite(x) and 0 <= x <= 1
        )

    if isinstance(cls, bool) or cls not in (0, 1) or not unit(score) or not unit(threshold):
        return None
    if int(score >= threshold) != cls:
        return None
    return {
        "id": "P1",
        "class": int(cls),
        "score": float(score),
        "threshold": float(threshold),
        "comparison": "at_or_above" if score >= threshold else "below",
    }


# ── Unknown items (design v3 §2.6 shapes) ───────────────────────────────────


def _label(runtime: str) -> str:
    return RUNTIME_LABELS.get(runtime, runtime)


def unknown_check(check: dict) -> dict:
    meaning = (check.get("meaning") or "").rstrip(".")
    return {
        "key": f"check:{check['id']}",
        "shape": "U1",
        "target": {"check": check["id"]},
        "reason": "check_unknown",
        "text": f"{check['feature']} [{check['id']}] could not be established"
                + (f": {meaning}." if meaning else "."),
    }


def unknown_per_value(check: dict, entry: dict) -> dict:
    source = entry["sources"][0] if entry["sources"] else ""
    return {
        "key": f"pv:{check['id']}:{entry['ci_value']}",
        "shape": "U2",
        "target": {"check": check["id"], "ci_value": entry["ci_value"], "source": source},
        "reason": "unsupported_constraint",
        "text": f"CI value {entry['ci_value']}"
                + (f" ({source})" if source else "")
                + f" could not be evaluated against the requirement [{check['id']}].",
    }


def unknown_runtime(runtime: str, side: str) -> dict:
    label = _label(runtime)
    text = (
        f"The {label} runtime that actually executes in CI was not observed; the CI "
        "declaration is an intention, not a measurement."
        if side == "ci"
        else f"No local {label} runtime was observed."
    )
    return {
        "key": f"runtime:{runtime}:{side}",
        "shape": "U3",
        "target": {"runtime": runtime, "side": side},
        "reason": "not_observed",
        "text": text,
    }


def unknown_fact(fact: dict) -> dict | None:
    if fact.get("conflict"):
        values = fact.get("declared_values")
        listed = (
            ", ".join(str(e.get("value")) for e in values)
            if isinstance(values, list) else "values not recorded"
        )
        return {
            "key": f"fact:{fact['id']}",
            "shape": "U5",
            "target": {"fact": fact["id"], "field": fact["field"]},
            "reason": "conflicting_values",
            "text": f"{fact['field']} [{fact['id']}] has conflicting recorded values "
                    f"({listed}).",
        }
    if stateable_value(fact) and is_dynamic(fact["value"]):
        return {
            "key": f"fact:{fact['id']}",
            "shape": "U4",
            "target": {"fact": fact["id"], "field": fact["field"]},
            "reason": "dynamic_value",
            "text": f"{fact['field']} [{fact['id']}] is the dynamic expression "
                    f"{fact['value']}, so its value is not established.",
        }
    return None


def unknown_missing(section: str, field: str, side: str) -> dict:
    where = "CI" if side == "ci" else "repository"
    what = {
        "requirements": "requirement",
        "runtime_declarations": "declaration",
        "platform": "value",
    }[section]
    return {
        "key": f"missing:{section}:{field}:{side}",
        "shape": "U6",
        "target": {"missing": {"section": section, "field": field, "side": side}},
        "reason": "not_recorded",
        "text": f"No {where} {field} {what} was recorded.",
    }


# ── Three-valued requirement logic (design v3 §3.6.1) ───────────────────────


def three_valued(results: list[str], wanted: str, form: str) -> tuple[str, str, str | None]:
    """(answer, basis rule, deciding/required result) for any/all questions.

    ``results`` are per-value results (satisfies / violates / not_evaluable).
    """
    opposite = VIOLATES if wanted == SATISFIES else SATISFIES
    if not results:
        return "unknown", "R-UNK", None
    evaluable = all(r in (SATISFIES, VIOLATES) for r in results)
    if form == "any":
        if wanted in results:
            return "yes", "R-EXISTS", wanted
        if evaluable:
            return "no", "R-EVERY", opposite
        return "unknown", "R-UNK", None
    if evaluable and all(r == wanted for r in results):
        return "yes", "R-EVERY", wanted
    if opposite in results:
        return "no", "R-EXISTS", opposite
    return "unknown", "R-UNK", None


def aggregate_from_results(results: list[str]) -> str:
    """The existing aggregation (diff._requirement_violation semantics)."""
    if VIOLATES in results:
        return "failed"
    if results and all(r == SATISFIES for r in results):
        return "passed"
    return "unknown"


# ── Contract construction ───────────────────────────────────────────────────


def question_id(question: str, bundle: dict, p1: dict | None) -> str:
    digest = hashlib.sha256()
    digest.update(re.sub(r"\s+", " ", question.strip().lower()).encode("utf-8"))
    digest.update(json.dumps(
        {"facts": bundle["facts"], "checks": bundle["checks"], "p1": p1},
        sort_keys=True, default=str,
    ).encode("utf-8"))
    return "q-" + digest.hexdigest()[:12]


def _new_contract(question: str, bundle: dict, prediction: Any) -> dict:
    p1 = p1_from(prediction)
    return {
        "question_id": question_id(question, bundle, p1),
        "question": question,
        "yes_no": bool(ev._YES_NO_QUESTION_RE.match(question)),
        "template": "unsupported",
        "runtimes": [],
        "relevant": [],
        "expected": None,
        "binding": {},
        "material_unknowns": [],
        "other_unknowns": [],
        "p1": p1,
        "defects": [],
    }


def _set_expected(contract: dict, polarity: str, rule: str, kind: str,
                  reason: str | None = None) -> None:
    contract["expected"] = {"type": kind, "polarity": polarity, "rule": rule}
    if rule == "R-UNK":
        contract["expected"]["reason"] = reason or "unsupported"


def _unsupported(contract: dict, reason: str = "unsupported") -> None:
    contract["template"] = "unsupported"
    _set_expected(contract, "unknown", "R-UNK", "unsupported", reason)


def _runtime_check_ids(bundle: dict, runtime: str) -> list[str]:
    return [c["id"] for c in bundle["checks"] if c["feature"].startswith(runtime + "_")]


def _runtime_fact_ids(bundle: dict, runtime: str) -> list[str]:
    return [
        f["id"] for f in bundle["facts"]
        if f["field"] == runtime
        and f["section"] in ("requirements", "runtime_declarations", "runtimes")
    ]


def _requirement_question(contract, bundle, parsed, runtime, negative, quantifier):
    check = next(
        (c for c in bundle["checks"] if c["feature"] == f"{runtime}_requirement_violation"),
        None,
    )
    contract["template"] = "requirement"
    if check is None:
        _set_expected(contract, "unknown", "R-UNK", "polarity", "check_absent")
        return
    entries = per_value_entries(check)
    results = [e["result"] for e in entries]
    wanted = VIOLATES if negative else SATISFIES
    form = quantifier or ("any" if negative else "all")
    answer, rule, decided = three_valued(results, wanted, form)
    # Guardrail 1: cross-check the recorded aggregate against the existing
    # aggregation of the per-value results, never against the Yes/No answer.
    if aggregate_from_results(results) != check["outcome"]:
        contract["defects"].append(
            f"{check['feature']} [{check['id']}] outcome {check['outcome']} disagrees "
            f"with its per-value results {results}."
        )
        _set_expected(contract, "unknown", "R-UNK", "polarity", "inconsistent")
        return
    if rule == "R-UNK":
        reason = "no_values" if not results else "not_evaluable"
        _set_expected(contract, "unknown", "R-UNK", "polarity", reason)
        contract["binding"] = {"check": check["id"], "entries": entries}
        return
    _set_expected(contract, answer, rule, "polarity")
    binding = {
        "check": check["id"],
        "result": decided,
        "entries": entries,
        "aggregate": "passed" if decided == SATISFIES else "failed",
    }
    if rule == "R-EXISTS":
        binding["entries"] = [e for e in entries if e["result"] == decided]
    contract["binding"] = binding


def _named_version_question(contract, bundle, parsed, runtime, negative, support_only):
    contract["template"] = "named_version"
    version = parsed["versions"][0]
    evaluator = EVALUATORS.get(runtime)
    if evaluator is None:
        _set_expected(contract, "unknown", "R-UNK", "polarity", "no_evaluator")
        return
    if parsed["constraints"]:
        target = (" " if runtime == "node" else ",").join(parsed["constraints"])
        right = {"constraint": target}
    else:
        if not (set(parsed["tokens"]) & ev._REQUIREMENT_WORDS or support_only):
            _unsupported(contract)
            return
        facts = [f for f in facts_for(bundle, "requirements", runtime) if established_fact(f)]
        if len(facts) != 1:
            _set_expected(contract, "unknown", "R-UNK", "polarity", "fact_unavailable")
            return
        target = str(facts[0]["value"])
        right = {"fact": facts[0]["id"]}
    result = evaluator[0](target, version)
    if result is None:
        _set_expected(contract, "unknown", "R-UNK", "polarity", "not_evaluable")
        return
    relation = SATISFIES if result == 0 else VIOLATES
    answer = "yes" if result == 0 else "no"
    if negative:
        answer = "no" if answer == "yes" else "yes"
    _set_expected(contract, answer, "R-NAMED", "polarity")
    contract["binding"] = {
        "runtime": runtime, "version": version, "right": right, "result": relation,
    }


def _declared_question(contract, bundle, parsed, runtime, universal):
    contract["template"] = "declared_version"
    facts = facts_for(bundle, "runtime_declarations", runtime, "ci")
    lead = ev._resolve_declared_version(parsed, runtime, bundle, universal)[0]
    if lead == "unknown" or not facts or not all(
        stateable_value(f) or stateable_conflict(f) for f in facts
    ):
        _set_expected(contract, "unknown", "R-UNK", "polarity",
                      "fact_unavailable" if not facts else "unsupported")
        return
    _set_expected(contract, lead, "R-DECL", "polarity")
    contract["binding"] = {"facts": [f["id"] for f in facts]}


def _runtime_yes_no(contract, bundle, parsed, runtime):
    tokens = parsed["tokens"]
    if not ev._only_words(
        tokens, ev._FILLER_WORDS, ev._CI_WORDS, ev._REQUIREMENT_WORDS,
        ev._POSITIVE_REQUIREMENT_RELATIONS, ev._NEGATIVE_REQUIREMENT_RELATIONS,
        ev._SUPPORT_RELATIONS, ev._DECLARE_RELATIONS, ev._EXISTENTIAL_WORDS,
        ev._UNIVERSAL_WORDS,
    ):
        _unsupported(contract)
        return
    positive = [t for t in tokens if t in ev._POSITIVE_REQUIREMENT_RELATIONS]
    negative = [t for t in tokens if t in ev._NEGATIVE_REQUIREMENT_RELATIONS]
    support = [t for t in tokens if t in ev._SUPPORT_RELATIONS]
    declare = [t for t in tokens if t in ev._DECLARE_RELATIONS]
    existential = [t for t in tokens if t in ev._EXISTENTIAL_WORDS]
    universal = [t for t in tokens if t in ev._UNIVERSAL_WORDS]
    kinds = sum(bool(k) for k in (positive, negative, support, declare))
    if (
        kinds != 1 or (existential and universal) or len(parsed["versions"]) > 1
        or parsed["labels"]
    ):
        _unsupported(contract)
        return
    quantifier = "any" if existential else "all" if universal else None
    if declare:
        if existential or parsed["constraints"]:
            _unsupported(contract)
            return
        _declared_question(contract, bundle, parsed, runtime, bool(universal))
    elif parsed["versions"]:
        if quantifier:
            _unsupported(contract)
            return
        _named_version_question(contract, bundle, parsed, runtime, bool(negative), bool(support))
    elif parsed["constraints"] or support:
        _unsupported(contract)
    else:
        _requirement_question(contract, bundle, parsed, runtime, bool(negative), quantifier)


def _local_yes_no(contract, bundle, parsed, runtimes):
    contract["template"] = "local_vs_ci"
    tokens = parsed["tokens"]
    positive = [t for t in tokens if t in ev._POSITIVE_LOCAL_RELATIONS]
    negative = [t for t in tokens if t in ev._NEGATIVE_LOCAL_RELATIONS]
    if (
        parsed["versions"] or parsed["constraints"] or parsed["labels"]
        or bool(positive) == bool(negative) or len(runtimes) > 1
        or not ev._only_words(
            tokens, ev._FILLER_WORDS, ev._CI_WORDS, ev._LOCAL_WORDS,
            ev._POSITIVE_LOCAL_RELATIONS, ev._NEGATIVE_LOCAL_RELATIONS, ev._LOCAL_EXTRA,
        )
    ):
        _unsupported(contract)
        return
    checks = {c["feature"]: c for c in bundle["checks"]}
    if runtimes:
        feature = f"{runtimes[0]}_version_match"
    elif {"os", "operating"} & set(tokens):
        feature = "os_match"
    else:
        _unsupported(contract)
        return
    check = checks.get(feature)
    if check is None:
        _set_expected(contract, "unknown", "R-UNK", "polarity", "check_absent")
        return
    if check["outcome"] == "unknown":
        _set_expected(contract, "unknown", "R-UNK", "polarity", "check_unknown")
        contract["binding"] = {"checks": [check["id"]]}
        return
    answer = "yes" if check["outcome"] == "passed" else "no"
    if negative:
        answer = "no" if answer == "yes" else "yes"
    _set_expected(contract, answer, "R-LOCAL", "polarity")
    contract["binding"] = {"checks": [check["id"]]}


def _runner_yes_no(contract, bundle, parsed):
    contract["template"] = "runner_os"
    lead = ev._resolve_runner_question(parsed, bundle)[0]
    facts = [f for f in bundle["facts"] if f["field"] == "ci_runner"]
    if lead == "unknown" or not facts or not all(stateable_value(f) for f in facts):
        reason = "fact_unavailable" if not facts else "unsupported"
        _set_expected(contract, "unknown", "R-UNK", "polarity", reason)
        return
    _set_expected(contract, lead, "R-RUNNER", "polarity")
    contract["binding"] = {"facts": [f["id"] for f in facts]}


def _risk(contract):
    contract["template"] = "risk"
    polarity = "unknown" if contract["yes_no"] else "not_yes_no"
    if contract["p1"] is None:
        _set_expected(contract, "unknown", "R-UNK", "risk_unavailable", "risk_unavailable")
        return
    _set_expected(contract, polarity, "R-RISK", "risk")


def _factual(contract, bundle, parsed, runtimes) -> bool:
    """Which/what questions answered by reporting recorded facts."""
    tokens = set(parsed["tokens"])
    if parsed["versions"] or parsed["constraints"] or parsed["labels"]:
        return False
    if not tokens & {"which", "what"}:
        return False
    facts: list[dict] | None = None
    if not runtimes and tokens & {"docker", "dockerfile"} and ev._only_words(
        parsed["tokens"], _FACT_COMMON, _DOCKER_FACT_WORDS
    ):
        facts = [f for f in bundle["facts"] if f["field"] == "docker_base_image"]
        contract["template"] = "factual_docker"
    elif not runtimes and tokens & _RUNNER_FACT_REQUIRED and ev._only_words(
        parsed["tokens"], _FACT_COMMON, ev._CI_WORDS, _RUNNER_FACT_WORDS
    ):
        facts = [f for f in bundle["facts"] if f["field"] == "ci_runner"]
        contract["template"] = "factual_runner"
    elif len(runtimes) == 1 and tokens & _DECLARE_FACT_WORDS and tokens & ev._CI_WORDS \
            and ev._only_words(parsed["tokens"], _FACT_COMMON, ev._CI_WORDS, _DECLARE_FACT_WORDS):
        facts = facts_for(bundle, "runtime_declarations", runtimes[0], "ci")
        contract["template"] = "factual_declaration"
    elif len(runtimes) == 1 and tokens & ev._REQUIREMENT_WORDS and ev._only_words(
        parsed["tokens"], _FACT_COMMON, ev._REQUIREMENT_WORDS, _REQUIREMENT_FACT_WORDS
    ):
        facts = facts_for(bundle, "requirements", runtimes[0])
        contract["template"] = "factual_requirement"
    if facts is None:
        return False
    available = bool(facts) and all(stateable_value(f) or stateable_conflict(f) for f in facts)
    if available:
        _set_expected(contract, "not_yes_no", "R-FACTS", "facts")
        contract["binding"] = {"facts": [f["id"] for f in facts]}
    else:
        _set_expected(contract, "unknown", "R-UNK", "facts", "fact_unavailable")
    return True


def _classify(contract: dict, bundle: dict) -> None:
    question = contract["question"]
    runtimes = ev._named_runtimes(question)
    contract["runtimes"] = runtimes
    platform = [
        c for c in relevant_checks(question, bundle) if c["feature"] in _PLATFORM_MATCH
    ]
    runner_like = bool(
        ev._RUNNER_LABEL_RE.search(question)
        or re.search(r"\brunners?\b|runs-on", question, re.IGNORECASE)
    )
    platformish = bool(platform) or runner_like
    if not runtimes and not platformish and question_concerns_prediction(question):
        _risk(contract)
        return
    if ev._DOCKER_CUE_RE.search(question) and contract["yes_no"]:
        _unsupported(contract)
        return
    parsed = ev._parse_question(question)
    if parsed is None:
        _unsupported(contract)
        return
    if not contract["yes_no"]:
        if not _factual(contract, bundle, parsed, runtimes):
            _unsupported(contract)
        return
    tokens = set(parsed["tokens"])
    if tokens & ev._LOCAL_WORDS:
        _local_yes_no(contract, bundle, parsed, runtimes)
        return
    if not runtimes:
        if tokens & (ev._RUNNER_WORDS | ev._OS_TERMS) or parsed["labels"]:
            _runner_yes_no(contract, bundle, parsed)
            return
        with_check = [
            r for r in ev._RUNTIMES
            if any(c["feature"] == f"{r}_requirement_violation" for c in bundle["checks"])
        ]
        if len(with_check) != 1 or not ev._REQUIREMENT_SUBJECT_RE.search(question):
            _unsupported(contract)
            return
        runtimes = with_check
        contract["runtimes"] = runtimes
    if len(runtimes) != 1:
        _unsupported(contract)  # several runtimes: not decided in v1
        return
    _runtime_yes_no(contract, bundle, parsed, runtimes[0])


# ── Relevant evidence and unknown sets (design v3 §4.3) ─────────────────────


def _relevant_and_material(contract: dict, bundle: dict) -> tuple[list[str], list[dict]]:
    template = contract["template"]
    runtimes = contract["runtimes"]
    checks = {c["id"]: c for c in bundle["checks"]}
    facts = {f["id"]: f for f in bundle["facts"]}
    relevant: list[str] = []
    material: list[dict] = []

    def add_check_unknowns(ids):
        for cid in ids:
            if checks[cid]["outcome"] == "unknown":
                material.append(unknown_check(checks[cid]))

    def add_fact_unknowns(ids):
        for fid in ids:
            item = unknown_fact(facts[fid])
            if item:
                material.append(item)

    if template in ("requirement", "named_version", "declared_version", "unsupported") \
            and runtimes:
        for runtime in runtimes:
            check_ids = _runtime_check_ids(bundle, runtime)
            fact_ids = _runtime_fact_ids(bundle, runtime)
            relevant += check_ids + fact_ids
            add_check_unknowns(check_ids)
            add_fact_unknowns(fact_ids)
            requirement = next(
                (checks[c] for c in check_ids
                 if checks[c]["feature"].endswith("_requirement_violation")), None,
            )
            if requirement is not None:
                for entry in per_value_entries(requirement):
                    if entry["result"] == NOT_EVALUABLE:
                        material.append(unknown_per_value(requirement, entry))
            if not facts_for(bundle, "runtime_declarations", runtime, "ci"):
                material.append(unknown_missing("runtime_declarations", runtime, "ci"))
            if template != "declared_version" and not facts_for(bundle, "requirements", runtime):
                material.append(unknown_missing("requirements", runtime, "repository"))
            for side in ("local", "ci"):
                if not observed(bundle, runtime, side):
                    material.append(unknown_runtime(runtime, side))
    elif template == "local_vs_ci":
        relevant += list(contract["binding"].get("checks", []))
        for runtime in runtimes:
            relevant += _runtime_fact_ids(bundle, runtime)
            for side in ("local", "ci"):
                if not observed(bundle, runtime, side):
                    material.append(unknown_runtime(runtime, side))
        feature = f"{runtimes[0]}_version_match" if runtimes else "os_match"
        relevant += [c["id"] for c in bundle["checks"] if c["feature"] == feature]
        add_check_unknowns([c for c in relevant if c in checks])
    elif template in ("runner_os", "factual_runner"):
        runner_ids = [f["id"] for f in bundle["facts"] if f["field"] == "ci_runner"]
        relevant += runner_ids
        add_fact_unknowns(runner_ids)
        if not runner_ids:
            material.append(unknown_missing("platform", "ci_runner", "ci"))
    elif template == "factual_declaration":
        runtime = runtimes[0]
        ids = [f["id"] for f in facts_for(bundle, "runtime_declarations", runtime, "ci")]
        relevant += ids
        add_fact_unknowns(ids)
        if not ids:
            material.append(unknown_missing("runtime_declarations", runtime, "ci"))
        if not observed(bundle, runtime, "ci"):
            material.append(unknown_runtime(runtime, "ci"))
    elif template == "factual_requirement":
        runtime = runtimes[0]
        ids = [f["id"] for f in facts_for(bundle, "requirements", runtime)]
        relevant += ids
        add_fact_unknowns(ids)
        if not ids:
            material.append(unknown_missing("requirements", runtime, "repository"))
    elif template == "factual_docker":
        ids = [f["id"] for f in bundle["facts"] if f["field"] == "docker_base_image"]
        relevant += ids
        if not ids:
            material.append(unknown_missing("platform", "docker_base_image", "repository"))
    elif template == "risk":
        relevant += [c["id"] for c in bundle["checks"]]
        if contract["p1"] is not None:
            relevant.append("P1")
        add_check_unknowns([c["id"] for c in bundle["checks"]])
        seen = {f["field"] for f in bundle["facts"]
                if f["section"] in ("requirements", "runtime_declarations")}
        for runtime in [r for r in ev._RUNTIMES if r in seen]:
            for side in ("local", "ci"):
                if not observed(bundle, runtime, side):
                    material.append(unknown_runtime(runtime, side))
    else:  # unsupported, no runtime named
        question = contract["question"]
        ids = [c["id"] for c in relevant_checks(question, bundle)]
        relevant += ids
        add_check_unknowns(ids)
        if ev._DOCKER_CUE_RE.search(question):
            relevant += [f["id"] for f in bundle["facts"] if f["field"] == "docker_base_image"]
        if any(checks[c]["feature"] == "os_match" for c in ids):
            relevant += [f["id"] for f in bundle["facts"] if f["field"] == "ci_runner"]
    # Q1: a question about the Docker image always has the recorded image fact
    # as relevant evidence, whichever template it resolved to.
    if ev._DOCKER_CUE_RE.search(contract["question"]):
        relevant += [f["id"] for f in bundle["facts"] if f["field"] == "docker_base_image"]
    return list(dict.fromkeys(relevant)), _dedupe(material)


def _dedupe(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for item in items:
        if item["key"] not in seen:
            seen.add(item["key"])
            out.append(item)
    return out


def build_contract(question: str, bundle: dict, prediction: Any) -> dict:
    """The question contract for (question, bundle, prediction)."""
    contract = _new_contract(question, bundle, prediction)
    _classify(contract, bundle)
    relevant, material = _relevant_and_material(contract, bundle)
    contract["relevant"] = relevant
    contract["material_unknowns"] = material
    material_checks = {m["target"].get("check") for m in material if m["shape"] == "U1"}
    contract["other_unknowns"] = [
        unknown_check(c) for c in bundle["checks"]
        if c["outcome"] == "unknown" and c["id"] not in material_checks
    ]
    return contract
