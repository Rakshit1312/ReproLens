"""CI integration: job summary, pull-request comment and deterministic gate.

Usage (in GitHub Actions):

    python -m reprolens.ci_summary reprolens-report.json \
        --llm-report reprolens-report-llm.json \
        --sourcegraph sourcegraph-evidence.json \
        --markdown reprolens-summary.md --gate

The gate fails the job only on a *deterministic* finding: a CI runtime
declaration that violates the project's own requirement (for example
requires-python >=3.11 with setup-python 3.9). The prototype ML risk score is
reported but never blocks CI.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .services.evidence_bundle import build_evidence_bundle

MARKER = "<!-- reprolens-ci-summary -->"
_ICONS = {"passed": "✅ passed", "failed": "❌ failed", "unknown": "❔ unknown"}


def _load(path: str | None) -> dict | None:
    if not path or not Path(path).is_file():
        return None
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def violations(report: dict) -> list[dict[str, Any]]:
    """Deterministic requirement violations with the violating CI values."""
    bundle = build_evidence_bundle(
        report.get("compatibility"), [],
        report.get("development_fingerprint"), report.get("ci_fingerprint"),
    )
    found = []
    for check in bundle["checks"]:
        if check["feature"].endswith("_requirement_violation") and check["outcome"] == "failed":
            requirement = next(
                (f for f in bundle["facts"]
                 if f["id"] in (check.get("inputs") or []) and f["section"] == "requirements"),
                None,
            )
            found.append({
                "runtime": check["feature"].split("_", 1)[0],
                "requirement": (requirement or {}).get("value"),
                "requirement_source": ", ".join((requirement or {}).get("sources") or []),
                "violating": [
                    f"{e['ci_value']} ({', '.join(e.get('sources') or [])})"
                    for e in check.get("per_ci_value") or [] if e.get("result") == "violates"
                ],
            })
    return found


def _fact_rows(report: dict) -> list[str]:
    bundle = build_evidence_bundle(
        report.get("compatibility"), [],
        report.get("development_fingerprint"), report.get("ci_fingerprint"),
    )
    rows = []
    for fact in bundle["facts"]:
        if fact["section"] not in ("requirements", "runtime_declarations", "platform", "runtimes"):
            continue
        if "value" in fact:
            value = f"`{fact['value']}`"
        elif isinstance(fact.get("declared_values"), list):
            value = "conflict: " + ", ".join(f"`{e.get('value')}`" for e in fact["declared_values"])
        else:
            value = "conflict (values not recorded)"
        sources = ", ".join(fact.get("sources") or []) or "—"
        rows.append(f"| {fact['fingerprint']} | {fact['section']} | {fact['field']} | {value} "
                    f"| {sources} |")
    return rows


def _check_rows(report: dict) -> list[str]:
    bundle = build_evidence_bundle(
        report.get("compatibility"), [],
        report.get("development_fingerprint"), report.get("ci_fingerprint"),
    )
    return [
        f"| `{c['feature']}` | {_ICONS.get(c['outcome'], c['outcome'])} | "
        f"{(c.get('meaning') or '').replace('|', '/')} |"
        for c in bundle["checks"]
    ]


def build_markdown(report: dict, llm_report: dict | None = None,
                   sourcegraph: list[dict] | None = None,
                   llm_error: str | None = None) -> str:
    prediction = report.get("prediction") or {}
    score = prediction.get("risk_score")
    label = "HIGHER RISK" if prediction.get("prediction") == 1 else "LOWER RISK"
    sha = os.getenv("GITHUB_SHA", "")[:7]
    event = os.getenv("GITHUB_EVENT_NAME", "local")
    lines = [
        MARKER,
        "## 🔍 ReproLens pre-CI environment analysis",
        f"Commit `{sha or 'local'}` · trigger `{event}`",
        "",
    ]
    found = violations(report)
    if found:
        lines.append("### ❌ Deterministic gate: requirement violation")
        for item in found:
            lines.append(
                f"- **{item['runtime']}**: CI declares {', '.join(item['violating'])}, which "
                f"violates the project requirement `{item['requirement']}` "
                f"({item['requirement_source']})."
            )
    else:
        lines.append("### ✅ Deterministic gate: no requirement violations")
    lines += [
        "",
        f"**Prototype risk signal:** {label} (score `{score}`, threshold "
        f"`{prediction.get('threshold', 0.5)}`). Trained on a 20-example controlled "
        "benchmark; not a calibrated probability and never blocks CI.",
        "",
        "<details><summary>Environment evidence (fingerprints with provenance)</summary>",
        "",
        "| Fingerprint | Section | Field | Value | Source |",
        "|---|---|---|---|---|",
        *_fact_rows(report),
        "",
        "</details>",
        "",
        "<details><summary>Compatibility checks</summary>",
        "",
        "| Check | Outcome | Meaning |",
        "|---|---|---|",
        *_check_rows(report),
        "",
        "</details>",
        "",
    ]
    if llm_report and llm_report.get("explanation"):
        validation = llm_report.get("llm_validation") or {}
        metadata = llm_report.get("llm_metadata") or {}
        status = ("✅ accepted by the claims validator" if validation.get("valid")
                  else "⚠️ model output rejected; deterministic fallback shown")
        lines += [
            f"### 🤖 AI explanation ({metadata.get('provider', '?')} · "
            f"`{metadata.get('model', '?')}`)",
            f"Validation: {status}",
            "",
            "<details><summary>Show explanation</summary>",
            "",
            "```text",
            llm_report["explanation"].split("ReproLens generated an explanation")[0].strip(),
            "```",
            "",
            "</details>",
            "",
        ]
    else:
        reason = (llm_error or "").strip().splitlines()
        reason_text = f" Reason: `{reason[-1][:300]}`" if reason else ""
        lines += ["### 🤖 AI explanation", "Not generated in this run (LLM step skipped or "
                  "unavailable); the deterministic results above are complete." + reason_text,
                  ""]
    if sourcegraph:
        lines.append("### 🔎 Sourcegraph code search")
        for evidence in sourcegraph:
            lines.append(f"- Query `{evidence.get('query')}` on {evidence.get('endpoint')} → "
                         f"{evidence.get('result_count', 0)} result(s), status "
                         f"`{evidence.get('status')}`")
            for item in (evidence.get("results") or [])[:3]:
                link = item.get("url") or ""
                name = f"{item.get('repository')}/{item.get('path')}"
                lines.append(f"  - [{name}]({link})" if link else f"  - {name}")
        lines.append("")
    lines.append("_Generated by ReproLens in GitHub Actions._")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reprolens.ci_summary")
    parser.add_argument("report")
    parser.add_argument("--llm-report")
    parser.add_argument("--sourcegraph", action="append", default=[])
    parser.add_argument("--llm-error", help="File with the LLM step's error output")
    parser.add_argument("--llm-probe", help="File with LLM endpoint probe results")
    parser.add_argument("--markdown", help="Write the summary Markdown here")
    parser.add_argument("--gate", action="store_true",
                        help="Exit 1 on a deterministic requirement violation")
    args = parser.parse_args(argv)

    report = _load(args.report)
    if report is None:
        print(f"reprolens: cannot read report {args.report}", file=sys.stderr)
        return 2
    evidence = [e for e in (_load(path) for path in args.sourcegraph) if e]
    llm_error = None
    if args.llm_error and Path(args.llm_error).is_file():
        llm_error = Path(args.llm_error).read_text(encoding="utf-8", errors="replace")
    markdown = build_markdown(report, _load(args.llm_report), evidence, llm_error)
    if args.llm_probe and Path(args.llm_probe).is_file():
        probe = Path(args.llm_probe).read_text(encoding="utf-8", errors="replace").strip()
        if probe:
            markdown = markdown.replace(
                "_Generated by ReproLens in GitHub Actions._",
                "<details><summary>LLM endpoint probe</summary>\n\n```text\n"
                + probe[:1500] + "\n```\n\n</details>\n\n_Generated by ReproLens in GitHub Actions._",
            )
    if args.markdown:
        Path(args.markdown).write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    found = violations(report)
    for item in found:
        print(f"::error title=ReproLens requirement violation::{item['runtime']}: CI declares "
              f"{', '.join(item['violating'])}, which violates {item['requirement']} "
              f"({item['requirement_source']})")
    return 1 if (args.gate and found) else 0


if __name__ == "__main__":
    raise SystemExit(main())
