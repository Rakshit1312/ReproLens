from __future__ import annotations

import re
from typing import Any

from .compatibility import analyze
from .version_constraints import npm_requirement_violation, requirement_violation

# Constraint semantics per runtime. Node.js engines follow npm semver; Python
# follows PEP 440. Java keeps the PEP 440 path (its extracted requirements are
# bare compile levels, which that path reports as not evaluable).
_REQUIREMENT_EVALUATORS = {
    "node": npm_requirement_violation,
    "python": requirement_violation,
    "java": requirement_violation,
}


def _value(section, key):
    item = section.get(key)
    return item.get("value") if item else None


def _section_values(fingerprint: dict, section: str, key: str) -> tuple[list, bool]:
    """Return (distinct values, conflicted) for one fingerprint field.

    A field is conflicted when different sources declared different values.
    The distinct values come from ``fingerprint["conflicts"]``. Older
    fingerprints that only carry a ``CONFLICT`` evidence marker are reported
    as conflicted with no usable values, so no value is assumed.
    """
    item = fingerprint.get(section, {}).get(key)
    if not item:
        return [], False
    for conflict in fingerprint.get("conflicts") or []:
        if (
            isinstance(conflict, dict)
            and conflict.get("section") == section
            and conflict.get("field") == key
        ):
            values = []
            for entry in conflict.get("values") or []:
                value = entry.get("value") if isinstance(entry, dict) else None
                if value is not None and value not in values:
                    values.append(value)
            return values, True
    evidence = item.get("evidence") or []
    if any(isinstance(e, dict) and e.get("source") == "CONFLICT" for e in evidence):
        return [], True
    value = item.get("value")
    return ([value] if value is not None else []), False


def _observed_runtime(fingerprint: dict, runtime: str):
    source_type = fingerprint.get("source", {}).get("type")
    if source_type != "local":
        return None
    return _value(fingerprint.get("runtimes", {}), runtime)


def _declared_runtime_values(fingerprint: dict, runtime: str) -> tuple[list, bool]:
    """Conflict-aware counterpart of ``_declared_runtime``."""
    if fingerprint.get("runtime_declarations", {}).get(runtime):
        return _section_values(fingerprint, "runtime_declarations", runtime)
    source_type = fingerprint.get("source", {}).get("type")
    if (
        fingerprint.get("schema_version") == "1.0"
        and source_type in {"repository", "ci"}
    ):
        return _section_values(fingerprint, "runtimes", runtime)
    return [], False


def _major(value):
    if value is None:
        return None
    m = re.search(r"(?:^|\D)(\d+)(?:\.|$)", str(value))
    return int(m.group(1)) if m else None


def _ci_runtime_values(ci: dict, runtime: str) -> list:
    """CI runtime values to test against a requirement: observed, else declared.

    For conflicting declarations every distinct value is returned; for a
    conflict whose values were not recorded, none are.
    """
    observed = _observed_runtime(ci, runtime)
    if observed is not None:
        return [observed]
    values, _conflicted = _declared_runtime_values(ci, runtime)
    return [value for value in values if value]


def _requirement_violation(
    runtime: str,
    requirements: list,
    requirement_conflicted: bool,
    ci_values: list,
) -> int | None:
    """Evaluate a project requirement against every applicable CI value.

    * 1 if any CI value definitely violates the (single) requirement: that
      CI job runs an unsupported version regardless of the others.
    * 0 only if every distinct CI value definitely satisfies it.
    * None otherwise (unsupported syntax, dynamic/unparsable versions,
      undecidable ranges, missing CI declaration, conflicting requirements,
      or a CI conflict whose values are not recorded, which yields no
      ``ci_values``).
    """
    requirements = [value for value in requirements if value]
    if requirement_conflicted or len(requirements) != 1 or not ci_values:
        return None
    evaluate = _REQUIREMENT_EVALUATORS[runtime]
    results = [evaluate(requirements[0], value) for value in ci_values]
    if 1 in results:
        return 1
    if all(result == 0 for result in results):
        return 0
    return None


def compare(dev: dict, ci: dict) -> dict[str, Any]:
    features: dict[str, Any] = {
        "dependency_environment_conflict": None,
        "required_env_missing": None,
        "resource_constraint_detected": None,
        "os_match": None,
        "architecture_match": None,
        "libc_match": None,
    }

    for key in ("os", "architecture", "libc"):
        a, b = _value(dev.get("platform", {}), key), _value(ci.get("platform", {}), key)
        if a is not None or b is not None:
            features[f"{key}_match"] = (
                int(str(a).lower() == str(b).lower())
                if a is not None and b is not None
                else None
            )

    for runtime in ("node", "python", "java", "ruby"):
        a, b = _observed_runtime(dev, runtime), _observed_runtime(ci, runtime)
        if a is not None or b is not None:
            features[f"{runtime}_version_match"] = (
                int(str(a) == str(b))
                if a is not None and b is not None
                else None
            )
            if a is not None and b is not None:
                ma, mb = _major(a), _major(b)
                if ma is not None and mb is not None:
                    features[f"{runtime}_major_difference"] = abs(ma - mb)

        dev_values, dev_conflicted = _declared_runtime_values(dev, runtime)
        ci_values, ci_conflicted = _declared_runtime_values(ci, runtime)
        if dev_values or ci_values or dev_conflicted or ci_conflicted:
            # A side with conflicting declarations has no single declared
            # value, so the comparison is unknown rather than first-wins.
            comparable = (
                len(dev_values) == 1
                and len(ci_values) == 1
                and not dev_conflicted
                and not ci_conflicted
            )
            declared_dev = dev_values[0] if comparable else None
            declared_ci = ci_values[0] if comparable else None
            features[f"{runtime}_declaration_version_match"] = (
                int(str(declared_dev) == str(declared_ci))
                if comparable
                else None
            )
            if comparable:
                dev_major, ci_major = _major(declared_dev), _major(declared_ci)
                if dev_major is not None and ci_major is not None:
                    features[f"{runtime}_declaration_major_difference"] = abs(
                        dev_major - ci_major
                    )

    for tool in ("npm", "pip", "maven", "gradle"):
        a, b = _value(dev.get("package_managers", {}), tool) or _value(dev.get("build_tools", {}), tool), _value(ci.get("package_managers", {}), tool) or _value(ci.get("build_tools", {}), tool)
        if a is not None or b is not None:
            features[f"{tool}_match"] = (
                int(str(a) == str(b))
                if a is not None and b is not None
                else None
            )

    for runtime in ("node", "python", "java"):
        req_values, req_conflicted = _section_values(dev, "requirements", runtime)
        if not req_values and not req_conflicted:
            continue
        if not any(req_values) and not req_conflicted:
            continue  # empty requirement string, as before
        ci_values = _ci_runtime_values(ci, runtime)
        features[f"{runtime}_requirement_violation"] = _requirement_violation(
            runtime, req_values, req_conflicted, ci_values
        )
        if ci_values:
            features[f"{runtime}_requirement_declared"] = 1

    dev_dep = _value(dev.get("dependencies", {}), "dependency_count")
    ci_dep = _value(ci.get("dependencies", {}), "dependency_count")
    if dev_dep is not None:
        features["dependency_count_dev"] = dev_dep
    if ci_dep is not None:
        features["dependency_count_ci"] = ci_dep

    comparable_values = [
        value
        for key, value in features.items()
        if key.endswith("_match") or key.endswith("_violation")
    ] + [
        features["dependency_environment_conflict"],
        features["required_env_missing"],
        features["resource_constraint_detected"],
    ]
    known_values = [value for value in comparable_values if value in (0, 1)]
    features["environment_comparison_count"] = len(known_values)
    features["environment_difference_count"] = sum(
        1
        for key, value in features.items()
        if (
            key.endswith("_match") and value == 0
        )
        or (
            key.endswith("_violation") and value == 1
        )
        or (
            key in {
                "dependency_environment_conflict",
                "required_env_missing",
                "resource_constraint_detected",
            }
            and value == 1
        )
    )
    return features


def analyze_compatibility(dev: dict, ci: dict) -> dict[str, Any]:
    features = compare(dev, ci)
    statuses = {
        "runtime": _runtime_status(features),
        "dependencies": _status_for_feature(
            features.get("dependency_environment_conflict"), 1
        ),
        "os": _status_for_keys(
            features,
            [f"{dimension}_match" for dimension in ("os", "architecture", "libc")],
            0,
        ),
        "configuration": _status_for_feature(
            features.get("required_env_missing"), 1
        ),
        "resources": _status_for_feature(
            features.get("resource_constraint_detected"), 1
        ),
    }
    return {
        "features": features,
        "statuses": statuses,
        "compatibility": analyze(features),
    }


def _status_for_feature(value: Any, mismatch_value: int) -> str:
    if value not in (0, 1):
        return "unknown"
    return "mismatch" if value == mismatch_value else "compatible"


def _status_for_keys(
    features: dict[str, Any],
    keys: list[str],
    mismatch_value: int,
) -> str:
    applicable_keys = [key for key in keys if key in features]
    if not applicable_keys:
        return "unknown"
    return _combined_status(
        [
            _status_for_feature(features[key], mismatch_value)
            for key in applicable_keys
        ]
    )


def _runtime_status(features: dict[str, Any]) -> str:
    check_mismatch_values = {
        f"{runtime}_version_match": 0
        for runtime in ("node", "python", "java", "ruby")
    }
    check_mismatch_values.update(
        {
            f"{runtime}_declaration_version_match": 0
            for runtime in ("node", "python", "java", "ruby")
        }
    )
    check_mismatch_values.update(
        {
            f"{runtime}_requirement_violation": 1
            for runtime in ("node", "python", "java")
        }
    )
    applicable = [
        _status_for_feature(features[key], mismatch_value)
        for key, mismatch_value in check_mismatch_values.items()
        if key in features
    ]
    return _combined_status(applicable)


def _combined_status(statuses: list[str]) -> str:
    if "mismatch" in statuses:
        return "mismatch"
    if not statuses or "unknown" in statuses:
        return "unknown"
    return "compatible"
