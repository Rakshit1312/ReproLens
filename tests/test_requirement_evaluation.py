"""Regression tests for runtime requirement evaluation (Phase 1).

The previous implementation compared major versions only and read only the
first ``>=`` bound, so ``>=3.11`` against CI Python 3.9 reported "met".
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens.diff import analyze_compatibility, compare
from reprolens.extractor import fingerprint_ci, fingerprint_repository
from reprolens.version_constraints import (
    parse_constraint,
    parse_version_value,
    requirement_violation,
)


def _repo(requirement: str | None = None) -> dict:
    fingerprint = {
        "schema_version": "1.1",
        "source": {"type": "repository"},
        "runtimes": {},
        "runtime_declarations": {},
        "requirements": {},
    }
    if requirement is not None:
        fingerprint["requirements"]["python"] = {"value": requirement}
    return fingerprint


def _ci(python: str | None = None) -> dict:
    fingerprint = {
        "schema_version": "1.1",
        "source": {"type": "ci"},
        "runtimes": {},
        "runtime_declarations": {},
    }
    if python is not None:
        fingerprint["runtime_declarations"]["python"] = {"value": python}
    return fingerprint


def _violation(requirement: str, ci_python: str | None):
    return compare(_repo(requirement), _ci(ci_python)).get(
        "python_requirement_violation"
    )


# ── Audit table ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "requirement, ci_python, expected",
    [
        (">=3.11", "3.9", 1),
        (">=3.11", "3.10", 1),
        (">=3.11", "3.11", 0),
        (">=3.11", "3.13", 0),
        (">=3.11", "3.x", None),
        ("<3.12,>=3.10", "3.13", 1),
    ],
)
def test_audit_cases(requirement, ci_python, expected):
    assert _violation(requirement, ci_python) == expected


# ── Version components and boundaries ────────────────────────────────────────


@pytest.mark.parametrize(
    "requirement, ci_python, expected",
    [
        # Minor components matter, not just the major version.
        (">=3.10", "3.9", 1),
        (">=3.10", "3.10", 0),
        ("<3.12", "3.11", 0),
        ("<3.12", "3.12", 1),
        ("<=3.12", "3.12.0", 0),
        (">3.11", "3.11.0", 1),
        (">3.11", "3.12", 0),
        # Patch boundaries with exact CI versions.
        (">=3.11.4", "3.11.3", 1),
        (">=3.11.4", "3.11.4", 0),
        (">=3.11.4", "3.11.5", 0),
        ("<3.11.4", "3.11.4", 1),
        # Partial CI versions resolve to the newest patch: undecidable when the
        # bound falls inside that range, decidable when it does not.
        (">=3.11.4", "3.11", None),
        (">=3.11.0", "3.11", 0),
        ("<=3.11.4", "3.11", None),
        (">3.11", "3.11", None),
        # Upper/lower bounds in either order, comma or whitespace separated.
        (">=3.10,<3.13", "3.12", 0),
        (">=3.10,<3.13", "3.9", 1),
        (">=3.10, <3.13", "3.13", 1),
        (">= 3.10 , < 3.13", "3.10", 0),
        # Exclusions, equality and wildcards.
        (">=3.10,!=3.11.*", "3.11", 1),
        (">=3.10,!=3.11.*", "3.12", 0),
        ("==3.11.*", "3.11.7", 0),
        ("==3.11.*", "3.12", 1),
        ("==3.11.*", "3", None),
        ("==3.11", "3.11.0", 0),
        ("==3.11", "3.11", None),
        ("!=3.11.2", "3.11.2", 1),
        # Compatible release.
        ("~=3.10", "3.12", 0),
        ("~=3.10", "4.0.0", 1),
        ("~=3.10.2", "3.10.1", 1),
        ("~=3.10.2", "3.10.5", 0),
        ("~=3.10.2", "3.11", 1),
        # Explicit wildcards are ranges and are decided when unambiguous.
        (">=3.0", "3.x", 0),
        ("<3", "3.x", 1),
    ],
)
def test_version_components_and_boundaries(requirement, ci_python, expected):
    assert _violation(requirement, ci_python) == expected


# ── Unknown CI values stay unknown ───────────────────────────────────────────


@pytest.mark.parametrize(
    "ci_python",
    [
        "${{ matrix.python-version }}",
        "${{ env.PYTHON_VERSION }}",
        "pypy3.10",
        "3.13t",
        "3.12-dev",
        "3.13.0-alpha.1",
        "['3.10', '3.11']",
        "latest",
        "",
    ],
)
def test_dynamic_or_unparsable_ci_versions_are_not_evaluable(ci_python):
    assert _violation(">=3.11", ci_python) is None


def test_missing_ci_python_declaration_is_unknown():
    features = compare(_repo(">=3.11"), _ci(None))
    assert features["python_requirement_violation"] is None
    assert "python_requirement_declared" not in features


def test_no_requirement_produces_no_requirement_feature():
    features = compare(_repo(None), _ci("3.11"))
    assert "python_requirement_violation" not in features


@pytest.mark.parametrize(
    "requirement",
    ["3.11", "^3.11", "~3.11", ">=3.11 || <2", "3.11.x", ">=3.11rc1",
     "===3.11", ">=3.11.*", "~=3", ">=3.10<3.13", "python>=3.11"],
)
def test_unsupported_constraint_syntax_is_not_evaluable(requirement):
    assert parse_constraint(requirement) is None
    assert _violation(requirement, "3.12") is None


def test_observed_ci_runtime_with_prefix_is_parsed():
    assert parse_version_value("Python 3.12.1").components == (3, 12, 1)
    assert parse_version_value("v20.11.0").components == (20, 11, 0)
    assert requirement_violation(">=18", "v20.11.0") == 0


def test_unknown_requirement_does_not_mark_runtime_compatible():
    result = analyze_compatibility(_repo(">=3.11"), _ci("${{ matrix.python }}"))
    assert result["features"]["python_requirement_violation"] is None
    assert result["statuses"]["runtime"] == "unknown"
    assert result["compatibility"]["candidates"] == []


def test_violation_produces_runtime_mismatch_and_candidate():
    result = analyze_compatibility(_repo(">=3.11"), _ci("3.9"))
    assert result["statuses"]["runtime"] == "mismatch"
    assert result["compatibility"]["candidates"][0]["code"] == "E1"
    assert "python_requirement_violation" in (
        result["compatibility"]["candidates"][0]["features"]
    )


# ── Multiple workflows ───────────────────────────────────────────────────────


def _write_workflow(root: Path, name: str, python_version: str) -> None:
    workflows = root / ".github" / "workflows"
    workflows.mkdir(parents=True, exist_ok=True)
    (workflows / name).write_text(
        "jobs:\n"
        "  test:\n"
        "    runs-on: ubuntu-22.04\n"
        "    steps:\n"
        "      - uses: actions/setup-python@v5\n"
        "        with:\n"
        f"          python-version: '{python_version}'\n",
        encoding="utf-8",
    )


def _write_pyproject(root: Path, requirement: str) -> None:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "x"\nrequires-python = "{requirement}"\n',
        encoding="utf-8",
    )


def _analyze(root: Path) -> dict:
    dev = fingerprint_repository(root).to_dict()
    ci = fingerprint_ci(root).to_dict()
    return {"dev": dev, "ci": ci, **analyze_compatibility(dev, ci)}


def test_multiple_workflows_with_same_python_version_are_not_conflicts(tmp_path):
    _write_pyproject(tmp_path, ">=3.11")
    _write_workflow(tmp_path, "a.yml", "3.12")
    _write_workflow(tmp_path, "b.yml", "3.12")

    result = _analyze(tmp_path)

    assert result["ci"]["conflicts"] == []
    assert len(result["ci"]["runtime_declarations"]["python"]["evidence"]) == 2
    assert result["features"]["python_requirement_violation"] == 0


def test_conflicting_workflows_are_recorded_with_all_values(tmp_path):
    _write_pyproject(tmp_path, ">=3.11")
    _write_workflow(tmp_path, "a.yml", "3.11")
    _write_workflow(tmp_path, "b.yml", "3.12")

    result = _analyze(tmp_path)

    conflicts = result["ci"]["conflicts"]
    assert len(conflicts) == 1
    assert conflicts[0]["section"] == "runtime_declarations"
    assert conflicts[0]["field"] == "python"
    assert [v["value"] for v in conflicts[0]["values"]] == ["3.11", "3.12"]
    sources = [s.replace("\\", "/") for v in conflicts[0]["values"] for s in v["sources"]]
    assert sources == [
        ".github/workflows/a.yml:setup-python",
        ".github/workflows/b.yml:setup-python",
    ]
    # Every distinct value satisfies the requirement, so it is met.
    assert result["features"]["python_requirement_violation"] == 0


def test_conflicting_workflows_where_any_violates_report_violation(tmp_path):
    # The first workflow alone satisfies the requirement; first-wins would
    # have hidden the violating second workflow.
    _write_pyproject(tmp_path, ">=3.11")
    _write_workflow(tmp_path, "a.yml", "3.12")
    _write_workflow(tmp_path, "b.yml", "3.9")

    result = _analyze(tmp_path)

    assert result["features"]["python_requirement_violation"] == 1
    assert result["statuses"]["runtime"] == "mismatch"


def test_conflicting_workflows_with_dynamic_value_are_not_met(tmp_path):
    _write_pyproject(tmp_path, ">=3.11")
    _write_workflow(tmp_path, "a.yml", "3.12")
    _write_workflow(tmp_path, "b.yml", "${{ matrix.python-version }}")

    result = _analyze(tmp_path)

    assert result["features"]["python_requirement_violation"] is None


def test_conflicting_ci_declarations_make_declaration_match_unknown(tmp_path):
    (tmp_path / ".python-version").write_text("3.12\n", encoding="utf-8")
    _write_workflow(tmp_path, "a.yml", "3.12")
    _write_workflow(tmp_path, "b.yml", "3.11")

    result = _analyze(tmp_path)

    assert result["features"]["python_declaration_version_match"] is None
    assert "python_declaration_major_difference" not in result["features"]


def test_legacy_conflict_marker_without_values_is_unknown():
    ci = _ci("3.12")
    ci["runtime_declarations"]["python"]["evidence"] = [
        {"source": "a.yml:setup-python", "confidence": "high"},
        {"source": "b.yml:setup-python", "confidence": "high"},
        {"source": "CONFLICT", "confidence": "low"},
    ]
    features = compare(_repo(">=3.11"), ci)
    assert features["python_requirement_violation"] is None
    assert "python_requirement_declared" not in features


def test_conflicting_project_requirements_are_not_evaluable():
    dev = _repo(">=3.11")
    dev["conflicts"] = [
        {
            "section": "requirements",
            "field": "python",
            "values": [
                {"value": ">=3.11", "sources": ["pyproject.toml"]},
                {"value": ">=3.9", "sources": ["setup.cfg"]},
            ],
        }
    ]
    assert compare(dev, _ci("3.10"))["python_requirement_violation"] is None


def test_conflicts_do_not_change_serialised_field_shape(tmp_path):
    _write_workflow(tmp_path, "a.yml", "3.11")
    _write_workflow(tmp_path, "b.yml", "3.12")
    python = fingerprint_ci(tmp_path).to_dict()["runtime_declarations"]["python"]
    assert set(python) == {"value", "evidence"}
    assert python["value"] == "3.11"


# ── Other runtimes keep their behaviour ──────────────────────────────────────


def test_node_engine_requirements_still_evaluated():
    dev = {"runtime_declarations": {}, "requirements": {"node": {"value": ">=20"}}}
    ci = {"runtime_declarations": {"node": {"value": "18"}}}
    assert compare(dev, ci)["node_requirement_violation"] == 1
    ci["runtime_declarations"]["node"]["value"] = "22"
    assert compare(dev, ci)["node_requirement_violation"] == 0
    ci["runtime_declarations"]["node"]["value"] = "20.x"
    assert compare(dev, ci)["node_requirement_violation"] == 0
    ci["runtime_declarations"]["node"]["value"] = "lts/*"
    assert compare(dev, ci)["node_requirement_violation"] is None


def test_node_space_separated_range_is_evaluated():
    dev = {"requirements": {"node": {"value": ">=18 <21"}}}
    ci = {"runtime_declarations": {"node": {"value": "22"}}}
    assert compare(dev, ci)["node_requirement_violation"] == 1


def test_java_bare_compiler_level_remains_not_evaluable():
    # A bare level from pom.xml/Gradle is a compile target, not a range.
    dev = {"requirements": {"java": {"value": "17"}}}
    ci = {"runtime_declarations": {"java": {"value": "21"}}}
    features = compare(dev, ci)
    assert features["java_requirement_violation"] is None
    assert features["java_requirement_declared"] == 1


def test_this_repository_python_requirement_is_met():
    root = Path(__file__).resolve().parents[1]
    result = _analyze(root)
    assert result["dev"]["requirements"]["python"]["value"] == ">=3.11"
    assert result["features"]["python_requirement_violation"] == 0
