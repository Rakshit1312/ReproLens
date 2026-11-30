"""Regression tests for Node.js ``engines`` evaluation (Phase 1.1).

npm treats a partial version in a comparator as the whole range it names
(``<=20`` means ``<21.0.0``; ``>20`` means ``>=21.0.0``). Phase 1 evaluated
these with PEP 440 zero-padding, which reported ``<=20`` vs 20.5.0 as violated.
"""
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens.diff import analyze_compatibility, compare
from reprolens.extractor import fingerprint_ci, fingerprint_repository
from reprolens.version_constraints import (
    npm_requirement_violation,
    parse_npm_range,
    requirement_violation,
)


def _node_violation(requirement, ci_node):
    dev = {"source": {"type": "repository"}, "requirements": {"node": {"value": requirement}}}
    ci = {"source": {"type": "ci"}, "runtime_declarations": {}}
    if ci_node is not None:
        ci["runtime_declarations"]["node"] = {"value": ci_node}
    return compare(dev, ci).get("node_requirement_violation")


# ── Confirmed regression table ───────────────────────────────────────────────


@pytest.mark.parametrize(
    "requirement, version, expected",
    [
        ("<=20", "20.5.0", 0),
        ("<=20", "21.0.0", 1),
        (">20", "20.5.0", 1),
        (">20", "21.0.0", 0),
        (">=20", "20.5.0", 0),
        ("<20", "20.5.0", 1),
    ],
)
def test_partial_comparator_table(requirement, version, expected):
    assert npm_requirement_violation(requirement, version) == expected
    assert _node_violation(requirement, version) == expected


# ── Comparator boundaries ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "requirement, version, expected",
    [
        # Full X.Y.Z comparators are exact bounds.
        (">=20.5.0", "20.5.0", 0),
        (">=20.5.0", "20.4.9", 1),
        (">20.5.0", "20.5.0", 1),
        (">20.5.0", "20.5.1", 0),
        ("<=20.5.0", "20.5.0", 0),
        ("<=20.5.0", "20.5.1", 1),
        ("<20.5.0", "20.4.9", 0),
        ("<20.5.0", "20.5.0", 1),
        # Two-component partials cover the whole minor line.
        ("<=20.5", "20.5.9", 0),
        ("<=20.5", "20.6.0", 1),
        (">20.5", "20.5.9", 1),
        (">20.5", "20.6.0", 0),
        (">=20.5", "20.5.0", 0),
        (">=20.5", "20.4.9", 1),
        ("<20.5", "20.4.9", 0),
        ("<20.5", "20.5.0", 1),
        # One-component partials.
        ("<=20", "20.99.99", 0),
        (">20", "20.99.99", 1),
        ("<21", "20.99.99", 0),
        # Whitespace-separated comparators are AND-ed.
        (">=18 <=20", "20.11.0", 0),
        (">=18 <=20", "21.0.0", 1),
        (">=18 <=20", "17.9.0", 1),
        (">=18 <21", "22", 1),
        (">= 18  < 21", "20", 0),
    ],
)
def test_comparator_boundaries(requirement, version, expected):
    assert npm_requirement_violation(requirement, version) == expected


# ── Partial CI / .nvmrc versions are ranges of releases ──────────────────────


@pytest.mark.parametrize(
    "requirement, ci_node, expected",
    [
        ("<=20", "20", 0),
        (">20", "20", 1),
        (">=20", "20", 0),
        ("<20", "20", 1),
        ("<21", "20", 0),
        (">=20.5", "20", None),  # 20.0.0 fails, 20.11.0 passes
        ("<=20.5", "20", None),
        ("<=20", "20.x", 0),
        (">=18", "20.11", 0),
        (">=20.11.1", "20.11", None),
        (">=20", "v20.11.0", 0),
        ("<20", "v20", 1),
    ],
)
def test_partial_ci_versions(requirement, ci_node, expected):
    assert _node_violation(requirement, ci_node) == expected


# ── Unsupported or invalid npm syntax is never guessed ───────────────────────


@pytest.mark.parametrize(
    "requirement",
    [
        "^20", "~20", "~20.5.0", "20", "20.5.0", "=20", "==20", "!=20",
        "~=20.5", "20.x", "20.*", "*", "x", ">=20.x", ">=18 || >=20",
        "18 - 20", ">=v20", ">=20.0.0-0", ">=20.0.0+build", ">=18,<21",
        ">=18<21", ">=1.2.3.4", "latest", "lts/*", ">=", "=>20", "~>20",
        ">=18 && <21", "", "   ",
    ],
)
def test_unsupported_or_invalid_npm_ranges_are_not_evaluable(requirement):
    assert parse_npm_range(requirement) is None
    assert npm_requirement_violation(requirement, "20.5.0") is None
    assert _node_violation(requirement, "20.5.0") is None


@pytest.mark.parametrize(
    "ci_node",
    [
        "${{ matrix.node-version }}", "lts/*", "lts/iron", "node", "latest",
        "current", "20.0.0-rc.1", "20.1.2.3", "Python 20", "",
    ],
)
def test_dynamic_or_unparsable_node_versions_are_not_evaluable(ci_node):
    assert _node_violation(">=18", ci_node) is None


def test_missing_ci_node_declaration_is_unknown():
    features = compare(
        {"requirements": {"node": {"value": ">=18"}}},
        {"source": {"type": "ci"}, "runtime_declarations": {}},
    )
    assert features["node_requirement_violation"] is None
    assert "node_requirement_declared" not in features


def test_unknown_node_requirement_keeps_runtime_status_unknown():
    result = analyze_compatibility(
        {"requirements": {"node": {"value": "^20"}}},
        {"source": {"type": "ci"}, "runtime_declarations": {"node": {"value": "20"}}},
    )
    assert result["features"]["node_requirement_violation"] is None
    assert result["statuses"]["runtime"] == "unknown"
    assert result["compatibility"]["candidates"] == []


# ── Multiple workflows ───────────────────────────────────────────────────────


def _project(root: Path, engines_node: str, workflow_versions: dict[str, str]) -> dict:
    (root / "package.json").write_text(
        '{"engines": {"node": "%s"}}' % engines_node, encoding="utf-8"
    )
    workflows = root / ".github" / "workflows"
    workflows.mkdir(parents=True)
    for name, version in workflow_versions.items():
        (workflows / name).write_text(
            textwrap.dedent(
                f"""\
                jobs:
                  build:
                    runs-on: ubuntu-22.04
                    steps:
                      - uses: actions/setup-node@v4
                        with:
                          node-version: '{version}'
                """
            ),
            encoding="utf-8",
        )
    dev = fingerprint_repository(root).to_dict()
    ci = fingerprint_ci(root).to_dict()
    return compare(dev, ci)


def test_workflows_all_within_npm_upper_bound_are_met(tmp_path):
    features = _project(tmp_path, ">=18 <=20", {"a.yml": "20", "b.yml": "20.11.0"})
    assert features["node_requirement_violation"] == 0


def test_any_workflow_violating_npm_range_is_reported(tmp_path):
    features = _project(tmp_path, "<=20", {"a.yml": "20.5.0", "b.yml": "22"})
    assert features["node_requirement_violation"] == 1


def test_workflow_with_dynamic_node_version_is_not_met(tmp_path):
    features = _project(
        tmp_path, ">=18", {"a.yml": "20", "b.yml": "${{ matrix.node }}"}
    )
    assert features["node_requirement_violation"] is None


def test_duplicate_workflow_node_versions_are_met(tmp_path):
    features = _project(tmp_path, ">20", {"a.yml": "22", "b.yml": "22"})
    assert features["node_requirement_violation"] == 0


# ── Python semantics are unchanged and remain separate ───────────────────────


@pytest.mark.parametrize(
    "requirement, version, python_expected, npm_expected",
    [
        # PEP 440 zero-pads partial versions; npm covers the whole range.
        ("<=3", "3.5.0", 1, 0),
        (">3", "3.5.0", 0, 1),
        ("<=3.12", "3.12.1", 1, 0),
        (">3.11", "3.11.4", 0, 1),
    ],
)
def test_python_and_npm_partial_semantics_differ(
    requirement, version, python_expected, npm_expected
):
    assert requirement_violation(requirement, version) == python_expected
    assert npm_requirement_violation(requirement, version) == npm_expected


def test_python_requirements_still_use_pep440():
    dev = {"requirements": {"python": {"value": "<=3.12"}}}
    ci = {"source": {"type": "ci"}, "runtime_declarations": {"python": {"value": "3.12.1"}}}
    assert compare(dev, ci)["python_requirement_violation"] == 1
    # Comma-separated PEP 440 clauses remain supported for Python only.
    dev["requirements"]["python"]["value"] = ">=3.10,<3.13"
    assert compare(dev, ci)["python_requirement_violation"] == 0
