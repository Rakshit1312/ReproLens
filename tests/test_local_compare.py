"""Comparing with this computer: merged local fingerprint and runner OS."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens import local_compare, orchestrator  # noqa: E402

LOCAL = {
    "source": {"type": "local"},
    "platform": {
        "os": {"value": "Windows", "evidence": [{"source": "local:platform.system", "confidence": "high"}]},
        "architecture": {"value": "AMD64", "evidence": []},
    },
    "runtimes": {"python": {"value": "Python 3.12.4", "evidence": []}},
    "resources": {"cpu_cores": {"value": 8, "evidence": []}},
}


@pytest.mark.parametrize("label, expected", [
    ("ubuntu-22.04", "Linux"), ("ubuntu-latest", "Linux"), ("windows-2022", "Windows"),
    ("macos-14", "Darwin"), ("self-hosted", None), ("${{ matrix.os }}", None),
])
def test_runner_labels_name_an_os_only_for_hosted_runners(label, expected):
    assert local_compare.runner_os(label) == expected


def test_merge_keeps_repository_declarations_and_marks_local():
    dev = {
        "source": {"type": "repository"},
        "runtime_declarations": {"python": {"value": "3.12", "evidence": []}},
        "requirements": {"python": {"value": ">=3.11", "evidence": []}},
        "platform": {},
    }
    merged = local_compare.merge_local(dev, LOCAL)
    assert merged["source"]["type"] == "local"
    assert merged["runtime_declarations"] == dev["runtime_declarations"]
    assert merged["requirements"] == dev["requirements"]
    assert merged["platform"]["os"]["value"] == "Windows"
    assert merged["runtimes"]["python"]["value"] == "Python 3.12.4"
    assert dev["source"]["type"] == "repository"  # input not modified


def _ci(*runners):
    return {"platform": {"ci_runner": {"value": runners[0], "evidence": []}},
            "conflicts": [{"section": "platform", "field": "ci_runner",
                           "values": [{"value": r, "sources": []} for r in runners]}]
            if len(set(runners)) > 1 else []}


def test_ci_os_is_recorded_only_when_every_runner_agrees():
    assert local_compare.with_runner_os(_ci("ubuntu-22.04"))["platform"]["os"]["value"] == "Linux"
    assert local_compare.with_runner_os(_ci("ubuntu-22.04", "ubuntu-24.04"))["platform"]["os"]["value"] == "Linux"
    assert "os" not in local_compare.with_runner_os(_ci("ubuntu-22.04", "windows-2022"))["platform"]
    assert "os" not in local_compare.with_runner_os(_ci("self-hosted"))["platform"]


def test_analysis_compares_this_computer_with_ci(monkeypatch):
    class Fake:
        def to_dict(self):
            return LOCAL

    monkeypatch.setattr(local_compare, "fingerprint_local", lambda: Fake())
    report = orchestrator.analyze_repository(
        "demo:python-version-mismatch", use_sourcegraph=False, compare_local=True
    )
    assert report["development_source"] == "repository + this computer"
    assert report["compatibility"]["features"]["os_match"] == 0
    assert report["compatibility"]["statuses"]["os"] == "mismatch"
    # The deterministic gate is unchanged: it depends on the CI requirement only.
    assert report["gate"]["passed"] is False


def test_default_analysis_does_not_read_this_computer(monkeypatch):
    monkeypatch.setattr(local_compare, "fingerprint_local", lambda: pytest.fail("read local"))
    report = orchestrator.analyze_repository("demo:healthy-python", use_sourcegraph=False)
    assert report["development_source"] == "repository"
    assert report["compatibility"]["statuses"]["os"] == "unknown"


def test_models_payload_carries_experiment_b_without_local_paths():
    from reprolens.export_static import models_payload

    external = models_payload()["external_baseline"]
    assert external["train"]["rows"] + external["test"]["rows"] == 146110
    by_model = {row["model"]: row for row in external["results"]}
    assert by_model["Decision Tree"]["f1"] == 0.2571
    assert by_model["Random Forest"]["roc_auc"] == 0.8228
    assert by_model["Decision Tree"]["confusion_matrix"] == [[24643, 3247], [682, 680]]
    assert "source_file" not in external
    assert "Projects" not in str(external)
