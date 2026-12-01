"""Pipeline progress: each analysis stage as it runs, with a one-line summary.

``Steps`` reports a stage when it starts ("running") and when it ends ("done",
"failed" or "skipped") with its duration and a short, human-readable detail
of what it found. The API streams these records to the dashboard while the
analysis runs; the finished report keeps them in ``report["steps"]``.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

_RUNTIME_NAMES = {"python": "Python", "node": "Node", "java": "Java", "ruby": "Ruby"}


class _Step:
    def __init__(self) -> None:
        self.detail = ""


class Steps:
    def __init__(self, on_step: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._on_step = on_step
        self.records: list[dict[str, Any]] = []

    def _emit(self, record: dict[str, Any]) -> None:
        if self._on_step is not None:
            self._on_step(dict(record))

    @contextmanager
    def run(self, step_id: str, title: str) -> Iterator[_Step]:
        self._emit({"id": step_id, "title": title, "status": "running"})
        step = _Step()
        started = time.perf_counter()
        try:
            yield step
        except Exception as error:
            record = {
                "id": step_id,
                "title": title,
                "status": "failed",
                "ms": _elapsed(started),
                "detail": step.detail or _failure_text(error),
            }
            self.records.append(record)
            self._emit(record)
            raise
        record = {
            "id": step_id,
            "title": title,
            "status": "done",
            "ms": _elapsed(started),
            "detail": step.detail,
        }
        self.records.append(record)
        self._emit(record)

    def skip(self, step_id: str, title: str, reason: str) -> None:
        record = {"id": step_id, "title": title, "status": "skipped", "ms": 0, "detail": reason}
        self.records.append(record)
        self._emit(record)


def _elapsed(started: float) -> int:
    return int(round((time.perf_counter() - started) * 1000))


def _failure_text(error: Exception) -> str:
    # Only the error type: messages may carry provider responses.
    return f"Stopped: {type(error).__name__}"


def safe_llm_error(error: Exception) -> str:
    """A reason safe to show: never the raw provider response or a key."""
    from .services.llm_service import LLMConfigurationError, LLMTimeoutError

    if isinstance(error, LLMConfigurationError):
        return "LLM configuration is incomplete (provider, model or API key)."
    if isinstance(error, LLMTimeoutError):
        return "The LLM provider did not answer in time."
    detail = getattr(error, "safe_detail", "")
    return "The LLM provider is unavailable or returned an invalid response." + (
        f" Reason: {detail}" if detail else ""
    )


def _value(section: dict | None, key: str) -> Any:
    item = (section or {}).get(key)
    return item.get("value") if isinstance(item, dict) else None


def _version(value: Any) -> str:
    """A declared version; a GitHub Actions expression is chosen per matrix job."""
    text = str(value)
    return "from a build matrix (not expanded)" if "${{" in text else text


def _join(parts: list[str], empty: str) -> str:
    parts = [part for part in parts if part]
    return " · ".join(parts) if parts else empty


def describe_source(requested: str, path: Path) -> str:
    from .demo_scenarios import parse_demo_spec
    from .remote_repo import parse_github_url

    demo = parse_demo_spec(requested)
    if demo:
        return f"Built-in demo repository demo/fixtures/{demo}"
    github = parse_github_url(requested)
    if github:
        return f"Shallow clone of github.com/{github[0]}/{github[1]}"
    return f"Local folder {path.name or path}"


def describe_fingerprint(dev: dict[str, Any]) -> str:
    parts = []
    for runtime, label in _RUNTIME_NAMES.items():
        requirement = _value(dev.get("requirements"), runtime)
        if requirement:
            parts.append(f"requires {label} {requirement}")
        declared = _value(dev.get("runtime_declarations"), runtime)
        if declared:
            parts.append(f"{label} {_version(declared)} pinned")
    count = _value(dev.get("dependencies"), "dependency_count")
    if count is not None:
        parts.append(f"{count} dependencies")
    image = _value(dev.get("platform"), "docker_base_image")
    if image:
        parts.append(f"Docker {image}")
    return _join(parts, "No runtime, dependency or platform declaration found")


def describe_ci(ci: dict[str, Any], workflow_files: list[str]) -> str:
    if not workflow_files:
        return "No GitHub Actions workflow found: nothing on the CI side"
    parts = [f"{len(workflow_files)} workflow file{'s' if len(workflow_files) != 1 else ''}"]
    for runtime, label in _RUNTIME_NAMES.items():
        declared = _value(ci.get("runtime_declarations"), runtime)
        if declared:
            parts.append(f"{label} {_version(declared)}")
    runner = _value(ci.get("platform"), "ci_runner")
    if runner:
        parts.append(f"runner {runner}")
    return _join(parts, "")


def describe_local(dev: dict[str, Any]) -> str:
    parts = [str(_value(dev.get("platform"), "os") or "")]
    for runtime, label in _RUNTIME_NAMES.items():
        observed = _value(dev.get("runtimes"), runtime)
        if observed:
            parts.append(str(observed) if str(observed).lower().startswith(runtime) else f"{label} {observed}")
    return _join(parts, "Nothing observed on this computer")


def describe_compatibility(compatibility: dict[str, Any]) -> str:
    statuses = list((compatibility.get("statuses") or {}).values())
    counts = {name: statuses.count(name) for name in ("mismatch", "compatible", "unknown")}
    summary = f"{counts['mismatch']} mismatch, {counts['compatible']} compatible, {counts['unknown']} unknown"
    violated = [
        key.split("_")[0].capitalize()
        for key, value in (compatibility.get("features") or {}).items()
        if key.endswith("_requirement_violation") and value == 1
    ]
    if violated:
        summary += f" · {', '.join(violated)} requirement violated"
    return summary


def describe_prediction(prediction: dict[str, Any]) -> str:
    model = str(prediction.get("model") or "model").replace("_", " ")
    score = prediction.get("risk_score")
    threshold = prediction.get("threshold")
    if score is None:
        return model
    return f"{model}: risk score {score:.2f} (threshold {threshold})"


def describe_contexts(contexts: list[dict[str, Any]], status: str) -> str:
    names = []
    for context in contexts:
        name = Path(str(context.get("path") or context.get("source") or "")).name
        if name and name not in names:
            names.append(name)
    listed = ", ".join(names[:3]) + (" …" if len(names) > 3 else "")
    return f"{len(contexts)} contexts ({status})" + (f": {listed}" if listed else "")


def describe_llm(metadata: dict[str, Any] | None, validation: dict[str, Any] | None) -> str:
    model = (metadata or {}).get("model") or "LLM"
    if validation is None:
        return str(model)
    verdict = "every claim accepted by the validator" if validation.get("valid") else "a claim rejected; verified results appended"
    return f"{model} · {verdict}"


def describe_sourcegraph(status: str, results: list[dict[str, Any]], query: str) -> str:
    if status == "success_with_results":
        return f"{len(results)} public results for {query}"
    if status == "success_empty":
        return "No public results this time (sourcegraph.com limits bursts of anonymous searches)"
    return "Sourcegraph could not be reached; the rest of the analysis is unaffected"


def describe_gate(report: dict[str, Any]) -> str:
    if not report.get("ci_workflow_files"):
        return "No CI workflow, so there is nothing to check"
    gate = report.get("gate") or {}
    if gate.get("passed"):
        return "PASS: no requirement violation"
    first = (gate.get("violations") or [{}])[0]
    values = ", ".join(first.get("violating") or [])
    return f"FAIL: {str(first.get('runtime', '')).capitalize()} {first.get('requirement', '')} violated by CI {values}".strip()
