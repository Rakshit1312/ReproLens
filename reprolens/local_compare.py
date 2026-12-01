"""Use this computer as the development environment (the local fingerprint).

The repository's declarations are kept; this machine adds what files cannot
say: its operating system, architecture, CPU count and the runtime versions
that actually run here. The merged fingerprint is marked ``local`` so that
the comparison (diff.py) and the evidence bundle treat its runtimes as
observed, exactly as for ``reprolens fingerprint --local``.

On the CI side, a GitHub-hosted runner label (ubuntu-*, windows-*, macos-*)
names its operating system. Only when every runner label maps to the same
system is a CI operating system recorded; otherwise it stays unknown.
"""
from __future__ import annotations

import copy
import re
from typing import Any

from .extractor import fingerprint_local

_LOCAL_SECTIONS = ("platform", "runtimes", "package_managers", "build_tools", "resources")

_RUNNER_OS = (
    (re.compile(r"^ubuntu-", re.I), "Linux"),
    (re.compile(r"^windows-", re.I), "Windows"),
    (re.compile(r"^macos-", re.I), "Darwin"),
)


def merge_local(dev: dict[str, Any], local: dict[str, Any] | None = None) -> dict[str, Any]:
    """The repository fingerprint plus this machine's observations."""
    local = local if local is not None else fingerprint_local().to_dict()
    merged = copy.deepcopy(dev)
    for section in _LOCAL_SECTIONS:
        target = merged.setdefault(section, {})
        for key, item in (local.get(section) or {}).items():
            target.setdefault(key, item)
    merged["source"] = {**(merged.get("source") or {}), "type": "local"}
    return merged


def _runner_labels(ci: dict[str, Any]) -> list[str]:
    from .diff import _section_values

    values, _conflicted = _section_values(ci, "platform", "ci_runner")
    labels: list[str] = []
    for value in values:
        items = value if isinstance(value, list) else [value]
        labels.extend(str(item).strip() for item in items)
    return labels


def runner_os(label: str) -> str | None:
    for pattern, system in _RUNNER_OS:
        if pattern.match(label):
            return system
    return None


def with_runner_os(ci: dict[str, Any]) -> dict[str, Any]:
    """The CI fingerprint with its operating system, when the runners name one."""
    labels = _runner_labels(ci)
    systems = {runner_os(label) for label in labels}
    if not labels or None in systems or len(systems) != 1:
        return ci
    system = systems.pop()
    result = copy.deepcopy(ci)
    platform = result.setdefault("platform", {})
    if "os" not in platform:
        platform["os"] = {
            "value": system,
            "evidence": [
                {"source": f"runs-on: {label} (GitHub-hosted runner)", "confidence": "medium"}
                for label in dict.fromkeys(labels)
            ],
        }
    return result
