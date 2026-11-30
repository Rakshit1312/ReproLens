"""Structured, citable evidence shared by the LLM prompt and the validator.

The bundle separates the three evidence categories ReproLens hands to a model:

A. Authoritative structured evidence: fingerprint facts (``F#``) and computed
   compatibility checks (``C#``), including explicit unknown and conflicting
   states.
B. Retrieved repository context (``R#``): supplementary excerpts that never
   override category A.
C. Model interpretation: produced by the model and labelled as such.

``build_evidence_bundle`` is deterministic, so the prompt builder and the
post-generation validator derive identical IDs from the same inputs.
"""
from __future__ import annotations

from typing import Any

from ..version_constraints import npm_requirement_violation, requirement_violation
from .rag_service import classify_source

FACT_SECTIONS = (
    "runtimes",
    "runtime_declarations",
    "requirements",
    "platform",
    "package_managers",
    "build_tools",
)

SECTION_SEMANTICS = {
    "runtimes": (
        "Observed runtime values measured on the local machine only. "
        "Repository and CI fingerprints never contain observed runtimes; an "
        "empty section means nothing was observed, NOT that versions match."
    ),
    "runtime_declarations": (
        "Runtime versions declared in repository or CI configuration "
        "(e.g. .python-version, actions/setup-python). These are intentions, "
        "not measurements: they do not prove which runtime actually executed."
    ),
    "requirements": (
        "Project-supported version constraints from manifests "
        "(e.g. requires-python = '>=3.11' in pyproject.toml). These are "
        "constraints, NOT observed or declared runtime values."
    ),
    "platform": (
        "Platform values; each fact's 'role' states what it is. "
        "docker_base_image is the FROM image of the repository's Dockerfile: it "
        "describes container builds, not the CI runner and not the CI-declared "
        "runtime. ci_runner is the CI runs-on label (an operating-system image "
        "such as ubuntu-22.04), not a language runtime. os, architecture and "
        "libc are only present for local fingerprints."
    ),
}

# Plain-language role of each fact, so the model never has to infer it from
# a section or field name.
_FIELD_ROLES = {
    ("platform", "docker_base_image"): (
        "Dockerfile base image used for container builds; not CI configuration "
        "and not a runtime observation"
    ),
    ("platform", "ci_runner"): (
        "CI runner label (operating-system image); not a language runtime"
    ),
    ("platform", "devcontainer_image"): "devcontainer image; not CI configuration",
    ("platform", "ci_shell"): "shell declared for a CI step",
}
_SECTION_ROLES = {
    "requirements": "project-supported version constraint; not a declared or installed version",
    "runtimes": "runtime version observed on the local machine",
    "package_managers": "declared or observed package manager",
    "build_tools": "declared or observed build tool",
}


def fact_role(fingerprint_label: str, section: str, field: str) -> str:
    if (section, field) in _FIELD_ROLES:
        return _FIELD_ROLES[(section, field)]
    if section == "runtime_declarations":
        where = "CI configuration" if fingerprint_label.startswith("ci") else "repository configuration"
        return f"{field} version declared in {where}; an intention, not an observed runtime"
    if section == "platform":
        return f"{field} platform value"
    return _SECTION_ROLES.get(section, f"{section} value")

# Features where 1 means the check passed. Everywhere else 0 means passed.
_PASS_WHEN_ONE_SUFFIXES = ("_match",)
_FAIL_WHEN_ONE = ("_violation", "dependency_environment_conflict",
                  "required_env_missing", "resource_constraint_detected")
_RUNTIME_NAMES = ("python", "node", "java", "ruby")
_REQUIREMENT_EVALUATORS = {
    "node": (npm_requirement_violation, "npm semver range semantics"),
    "python": (requirement_violation, "PEP 440 version comparison"),
    "java": (requirement_violation, "PEP 440-style version comparison"),
}

RETRIEVED_SCOPES = {
    "test": "test code or fixtures; values do not establish active configuration",
    "documentation": "documentation; statements do not establish active configuration",
    "configuration": (
        "configuration file excerpt; supplementary to the structured facts, "
        "which take precedence"
    ),
    "ci_workflow": (
        "CI workflow excerpt; supplementary to the structured facts, which "
        "take precedence"
    ),
    "source": (
        "source code; describes program behaviour, not this repository's "
        "active configuration values"
    ),
}


def posix(path: str) -> str:
    return path.replace("\\", "/")


def source_file(source: str) -> str:
    """File part of an evidence source such as ``pyproject.toml:project.x``."""
    return posix(source).split(":", 1)[0]


def is_check_feature(key: str) -> bool:
    return (
        key.endswith("_match")
        or key.endswith("_violation")
        or key.endswith("_major_difference")
        or key in _FAIL_WHEN_ONE
    )


def check_outcome(key: str, value: Any) -> str:
    """Translate a raw feature value into passed / failed / unknown."""
    if key.endswith("_major_difference"):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return "passed" if value == 0 else "failed"
        return "unknown"
    if value not in (0, 1) or isinstance(value, bool):
        return "unknown"
    if key.endswith(_PASS_WHEN_ONE_SUFFIXES):
        return "passed" if value == 1 else "failed"
    return "passed" if value == 0 else "failed"


def _fingerprint_label(fingerprint: dict[str, Any], default: str) -> str:
    source = fingerprint.get("source")
    if isinstance(source, dict) and isinstance(source.get("type"), str):
        return source["type"]
    return default


def _conflict_for(fingerprint: dict, section: str, key: str) -> dict | None:
    for conflict in fingerprint.get("conflicts") or []:
        if (
            isinstance(conflict, dict)
            and conflict.get("section") == section
            and conflict.get("field") == key
        ):
            return conflict
    return None


def _effective_section(fingerprint: dict, label: str, section: str) -> str | None:
    """Section a fingerprint field is treated as, mirroring ``diff.py``.

    Runtimes count as observed only in local fingerprints. Schema-1.0
    repository/CI fingerprints stored declarations under ``runtimes``; any
    other non-local ``runtimes`` entry is ignored by the comparison, so it is
    not presented either.
    """
    if section != "runtimes" or label == "local":
        return section
    if fingerprint.get("schema_version") == "1.0" and label in {"repository", "ci"}:
        return "runtime_declarations"
    return None


def _build_facts(fingerprints: list[tuple[str, dict]]) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for label, fingerprint in fingerprints:
        for raw_section in FACT_SECTIONS:
            values = fingerprint.get(raw_section)
            section = _effective_section(fingerprint, label, raw_section)
            if not isinstance(values, dict) or section is None:
                continue
            for key, item in values.items():
                if not isinstance(item, dict) or item.get("value") is None:
                    continue
                sources = [
                    posix(e["source"])
                    for e in item.get("evidence") or []
                    if isinstance(e, dict)
                    and isinstance(e.get("source"), str)
                    and e["source"] != "CONFLICT"
                ]
                fact: dict[str, Any] = {
                    "id": f"F{len(facts) + 1}",
                    "fingerprint": label,
                    "section": section,
                    "field": key,
                    "role": fact_role(label, section, key),
                }
                conflict = _conflict_for(fingerprint, raw_section, key)
                has_marker = any(
                    isinstance(e, dict) and e.get("source") == "CONFLICT"
                    for e in item.get("evidence") or []
                )
                if conflict:
                    fact["conflict"] = True
                    fact["declared_values"] = [
                        {
                            "value": entry.get("value"),
                            "sources": [posix(s) for s in entry.get("sources") or []],
                        }
                        for entry in conflict.get("values") or []
                        if isinstance(entry, dict)
                    ]
                elif has_marker:
                    fact["conflict"] = True
                    fact["declared_values"] = "unrecorded"
                    fact["sources"] = sources
                else:
                    fact["value"] = item["value"]
                    fact["sources"] = sources
                facts.append(fact)
    return facts


def _find_facts(facts, fingerprint_labels, section, field) -> list[dict]:
    return [
        fact for fact in facts
        if fact["fingerprint"] in fingerprint_labels
        and fact["section"] == section
        and fact["field"] == field
    ]


def _fact_values(fact: dict) -> list[tuple[Any, list[str]]]:
    if isinstance(fact.get("declared_values"), list):
        return [(e["value"], e["sources"]) for e in fact["declared_values"]]
    if "value" in fact:
        return [(fact["value"], fact.get("sources", []))]
    return []


def _requirement_check_details(runtime, value, facts, dev_label, ci_label):
    requirement = _find_facts(facts, {dev_label}, "requirements", runtime)
    ci_facts = _find_facts(facts, {ci_label}, "runtimes", runtime) or _find_facts(
        facts, {ci_label}, "runtime_declarations", runtime
    )
    details: dict[str, Any] = {
        "inputs": [f["id"] for f in requirement + ci_facts],
    }
    evaluator, method = _REQUIREMENT_EVALUATORS.get(runtime, (None, ""))
    details["method"] = (
        f"{method}; each distinct CI value is evaluated separately. A CI "
        "version with fewer than three components (e.g. 3.11) stands for its "
        "newest patch release. Declared CI versions are compared, not the "
        "runtime that actually executed."
    )
    per_value = []
    if evaluator and requirement and "value" in requirement[0]:
        for fact in ci_facts:
            for ci_value, sources in _fact_values(fact):
                per_value.append({
                    "ci_value": ci_value,
                    "sources": sources,
                    "result": {0: "satisfies", 1: "violates"}.get(
                        evaluator(requirement[0]["value"], ci_value),
                        "not evaluable",
                    ),
                })
    if per_value:
        details["per_ci_value"] = per_value
    violating = sum(1 for p in per_value if p["result"] == "violates")
    outcome = check_outcome(f"{runtime}_requirement_violation", value)
    count = f" ({len(per_value)})" if per_value else ""
    if outcome == "passed":
        details["meaning"] = (
            f"Every recorded CI {runtime} declaration{count} "
            "satisfies the project requirement."
        )
    elif outcome == "failed":
        tally = (
            f" ({violating} of {len(per_value)} distinct values violate it)"
            if per_value else ""
        )
        details["meaning"] = (
            f"At least one recorded CI {runtime} declaration violates the "
            f"project requirement{tally}."
        )
    elif not ci_facts:
        details["meaning"] = (
            f"Unknown: no CI {runtime} declaration was recorded, so the "
            "requirement cannot be checked."
        )
    else:
        details["meaning"] = (
            "Unknown: the requirement or a CI value cannot be evaluated "
            "reliably (dynamic, unsupported, conflicting or ambiguous)."
        )
    return details


def _build_checks(features, facts, dev_label, ci_label) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for key, value in features.items():
        if not is_check_feature(key):
            continue
        outcome = check_outcome(key, value)
        check: dict[str, Any] = {
            "id": f"C{len(checks) + 1}",
            "feature": key,
            "value": value,
            "outcome": outcome,
        }
        runtime = key.split("_", 1)[0]
        if key.endswith("_requirement_violation") and runtime in _RUNTIME_NAMES:
            check.update(_requirement_check_details(runtime, value, facts, dev_label, ci_label))
        elif key.endswith("_declaration_version_match") or key.endswith(
            "_declaration_major_difference"
        ):
            inputs = _find_facts(facts, {dev_label, ci_label}, "runtime_declarations", runtime)
            check["inputs"] = [f["id"] for f in inputs]
            check["meaning"] = (
                f"Compares the repository and CI {runtime} declarations as "
                "written. A conflicting or missing side makes it unknown."
            )
        elif key.endswith("_version_match") or (
            key.endswith("_major_difference") and runtime in _RUNTIME_NAMES
        ):
            inputs = _find_facts(facts, {dev_label, ci_label}, "runtimes", runtime)
            check["inputs"] = [f["id"] for f in inputs]
            check["meaning"] = f"Compares observed {runtime} runtimes."
        elif key.split("_match")[0] in {"os", "architecture", "libc"}:
            inputs = _find_facts(facts, {dev_label, ci_label}, "platform", key.split("_match")[0])
            check["inputs"] = [f["id"] for f in inputs]
            check["meaning"] = f"Compares {key.split('_match')[0]} values."
        if outcome == "unknown" and "meaning" not in check:
            check["meaning"] = "Unknown: no evidence was recorded for this check."
        checks.append(check)
    return checks


def _build_retrieved(contexts, max_contexts, max_chars) -> list[dict[str, Any]]:
    retrieved = []
    for index, context in enumerate(contexts[:max_contexts], 1):
        source = str(context.get("source", "unknown"))
        path = str(context.get("path") or posix(source))
        source_type = context.get("source_type") or classify_source(source)
        text = str(context.get("text", ""))
        retrieved.append({
            "id": f"R{index}",
            "path": path,
            "source_type": source_type,
            "scope": RETRIEVED_SCOPES.get(source_type, RETRIEVED_SCOPES["source"]),
            "retrieval_method": context.get("retrieval_method"),
            "score": context.get("score"),
            "text": text[:max_chars],
            "truncated": len(text) > max_chars,
        })
    return retrieved


def build_evidence_bundle(
    compatibility: dict[str, Any] | None,
    contexts: list[dict[str, Any]] | None,
    development_fingerprint: dict[str, Any] | None,
    ci_fingerprint: dict[str, Any] | None,
    max_contexts: int = 5,
    max_chars: int = 1200,
) -> dict[str, Any]:
    dev = development_fingerprint or {}
    ci = ci_fingerprint or {}
    dev_label = _fingerprint_label(dev, "repository")
    ci_label = _fingerprint_label(ci, "ci")
    if ci_label == dev_label:
        ci_label = f"{ci_label}_ci"
    facts = _build_facts([(dev_label, dev), (ci_label, ci)])
    compatibility = compatibility or {}
    features = compatibility.get("features") or {}
    observed = [f for f in facts if f["section"] == "runtimes"]
    return {
        "fingerprint_labels": {"development": dev_label, "ci": ci_label},
        "facts": facts,
        "checks": _build_checks(features, facts, dev_label, ci_label),
        "statuses": compatibility.get("statuses", {}),
        "candidates": (compatibility.get("compatibility") or {}).get("candidates", []),
        "observed_runtimes_recorded": bool(observed),
        "retrieved": _build_retrieved(contexts or [], max_contexts, max_chars),
    }


def citable_paths(bundle: dict[str, Any]) -> dict[str, str]:
    """Map normalised cited file path -> evidence kind (fact / retrieved type)."""
    paths: dict[str, str] = {}
    for fact in bundle["facts"]:
        sources = list(fact.get("sources") or [])
        if isinstance(fact.get("declared_values"), list):
            for entry in fact["declared_values"]:
                sources.extend(entry["sources"])
        for source in sources:
            paths[source_file(source).lower()] = "fact"
    for item in bundle["retrieved"]:
        paths.setdefault(posix(item["path"]).lower(), item["source_type"])
    return paths


# ── Question relevance (shared by the prompt builder and the validator) ──────

PREDICTION_QUESTION_TERMS = frozenset(
    {
        "risk", "risky", "predict", "predicted", "prediction", "probability",
        "likely", "likelihood", "score", "fail", "fails", "failure", "failures",
        "failing", "break", "breaks", "safe", "safety",
    }
)

_FOCUS_TERMS = {
    "os": ("os", "operating", "platform", "windows", "linux", "macos", "ubuntu"),
    "architecture": ("architecture", "arch", "arm64", "x86", "x64", "cpu"),
    "libc": ("libc", "glibc", "musl"),
}


def _question_tokens(question: str) -> set[str]:
    return {t.strip("?!.,;:\"'()`") for t in question.lower().split()}


def question_concerns_prediction(question: str | None) -> bool:
    """True when the question asks about risk, failure or the model score."""
    if not question:
        return True
    return bool(_question_tokens(question) & PREDICTION_QUESTION_TERMS)


def relevant_checks(question: str | None, bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks for the runtimes / platform dimensions the question names."""
    if not question:
        return []
    tokens = _question_tokens(question)
    prefixes = {r for r in _RUNTIME_NAMES if r in tokens}
    if tokens & {"node.js", "nodejs", "npm"}:
        prefixes.add("node")
    prefixes |= {name for name, terms in _FOCUS_TERMS.items() if tokens & set(terms)}
    return [
        check for check in bundle["checks"]
        if check["feature"].split("_", 1)[0] in prefixes
    ]
