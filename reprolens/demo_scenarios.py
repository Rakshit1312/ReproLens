"""Built-in demo repositories (demo/fixtures) that show each kind of finding.

Each scenario carries the question the dashboard asks about it: a specific
question lets the validator check the AI answer against one recorded check.

A scenario is analysed like any other repository; ``demo:<id>`` is a short,
location-independent name for its folder.
"""
from __future__ import annotations

from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "demo" / "fixtures"

SCENARIOS = (
    {
        "id": "python-version-mismatch",
        "question": "Does the CI Python version satisfy requires-python?",
        "title": "Python version below requirement",
        "story": "pyproject.toml requires Python >=3.11, but CI installs Python 3.9.",
        "expected": "fail",
    },
    {
        "id": "node-engine-mismatch",
        "question": "Does the CI Node version satisfy the package.json engines requirement?",
        "title": "Node engine below requirement",
        "story": "package.json requires Node >=20 (.nvmrc 20), but CI sets up Node 16.",
        "expected": "fail",
    },
    {
        "id": "python-declaration-drift",
        "question": "Do the local and CI Python versions match?",
        "title": "Local and CI versions drift",
        "story": "Developers use Python 3.12 (.python-version), CI tests 3.10. Allowed, but different.",
        "expected": "warn",
    },
    {
        "id": "healthy-python",
        "question": "Does the CI Python version satisfy requires-python?",
        "title": "Healthy project",
        "story": "Local and CI both use Python 3.12, which satisfies >=3.10.",
        "expected": "pass",
    },
)

_IDS = {scenario["id"] for scenario in SCENARIOS}
PREFIX = "demo:"


def parse_demo_spec(spec: str) -> str | None:
    """The scenario id of a ``demo:<id>`` spec, or None."""
    text = str(spec).strip()
    if not text.lower().startswith(PREFIX):
        return None
    scenario = text[len(PREFIX):].strip()
    return scenario if scenario in _IDS else None


def is_demo_spec(spec: str) -> bool:
    return str(spec).strip().lower().startswith(PREFIX)


def scenario_path(scenario_id: str) -> Path:
    if scenario_id not in _IDS:
        raise KeyError(scenario_id)
    return FIXTURES / scenario_id


def _finding(report: dict) -> str:
    """One sentence on what the deterministic analysis found."""
    from .ci_summary import violations

    found = violations(report)
    if found:
        first = found[0]
        values = ", ".join(first.get("violating") or []) or "a CI value"
        return (
            f"{first['runtime'].capitalize()} requirement {first['requirement']} "
            f"is violated by CI {values}."
        )
    features = report["compatibility"]["features"]
    drift = [
        name.split("_")[0]
        for name, value in features.items()
        if name.endswith("_declaration_version_match") and value == 0
    ]
    if drift:
        return (
            f"Requirement satisfied, but the local and CI {', '.join(drift)} "
            "declarations differ."
        )
    return "No requirement violation and no runtime drift detected."


def scenario_summaries() -> list[dict]:
    """Every scenario analysed deterministically (no network, no LLM)."""
    from .orchestrator import analyze_repository

    rows = []
    for scenario in SCENARIOS:
        report = analyze_repository(
            PREFIX + scenario["id"], use_sourcegraph=False, use_llm=False
        )
        statuses = report["compatibility"].get("statuses") or {}
        rows.append({
            **scenario,
            "repository": PREFIX + scenario["id"],
            "gate_passed": report["gate"]["passed"],
            "violations": report["gate"]["violations"],
            "risk_score": report["prediction"]["risk_score"],
            "runtime_status": statuses.get("runtime", "unknown"),
            "finding": _finding(report),
        })
    return rows
