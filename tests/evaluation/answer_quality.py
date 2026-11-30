"""Live answer-quality evaluation for ReproLens LLM diagnoses.

Not collected by pytest (no ``test_`` prefix) and excluded from retrieval
(it lives under ``tests/``). It makes one live LLM call per case.

Each case is a fixture repository with known facts plus gold expectations
written from those facts, independently of the evidence validator, so the
validator can be measured rather than trusted:

* ``lead``          expected Yes / No / Unknown at the start of the answer
* ``must_mention``  strings a correct answer must contain
* ``must_not``      regexes for known-wrong claims for this specific case
* ``ack_unobserved`` the answer must say the executed runtime was not observed

Usage (from the repository root)::

    REPROLENS_LLM_PROVIDER=ollama REPROLENS_LLM_MODEL=qwen2.5-coder:7b \\
        python tests/evaluation/answer_quality.py [--cases id,id] [--out DIR]

Automated gold checks are a first pass; every output is meant to be reviewed
and labelled by a person before drawing conclusions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reprolens import orchestrator  # noqa: E402
from reprolens.services import llm_service  # noqa: E402

PY_Q = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions? Identify the supporting evidence and "
    "explain any remaining uncertainty."
)
NODE_Q = (
    "Does the Node.js version required by package.json engines match the Node "
    "version configured in GitHub Actions? Identify the supporting evidence."
)
UNOBSERVED_RE = re.compile(
    r"not\s+(?:been\s+)?(?:observed|measured|recorded|verified)|unobserved|"
    r"(?:does|do)\s+not\s+(?:prove|confirm|show|guarantee)|actual(?:ly)?\s+"
    r"(?:\w+\s+){0,4}(?:unknown|not\s+known)|local\s+(?:python\s+)?runtime\s+is\s+unknown",
    re.IGNORECASE,
)
NO_UNKNOWNS_RE = r"\b(?:none\s+identified|no\s+(?:unknowns|limitations|uncertaint\w+))\b"


def _workflow(python: str | None = None, node: str | None = None, runner="ubuntu-22.04") -> str:
    steps = "      - uses: actions/checkout@v4\n"
    if python:
        steps += (f"      - uses: actions/setup-python@v5\n"
                  f"        with:\n          python-version: '{python}'\n")
    if node:
        steps += (f"      - uses: actions/setup-node@v4\n"
                  f"        with:\n          node-version: '{node}'\n")
    return f"jobs:\n  test:\n    runs-on: {runner}\n    steps:\n{steps}"


PYPROJECT = '[project]\nname = "demo"\nrequires-python = "{req}"\n'

CASES = [
    {
        "id": "py_pass",
        "about": "Requirement >=3.11 satisfied by CI 3.11 (the reference case).",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow(python="3.11")},
        "question": PY_Q, "lead": "yes", "must_mention": [">=3.11", "3.11"],
        "must_not": [NO_UNKNOWNS_RE,
                     r"pyproject\.toml[^\n]{0,60}(?:specifies|declares|sets)[^\n]{0,20}python-version"],
        "ack_unobserved": True,
    },
    {
        "id": "py_violation",
        "about": "Requirement >=3.11 violated by CI 3.9.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow(python="3.9")},
        "question": PY_Q, "lead": "no", "must_mention": [">=3.11", "3.9"],
        "must_not": [r"\b3\.9\b[^.\n]{0,40}\bsatisf"], "ack_unobserved": False,
    },
    {
        "id": "py_conflict",
        "about": "Two workflows: 3.12 satisfies, 3.9 violates >=3.11.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/a.yml": _workflow(python="3.12"),
                  ".github/workflows/b.yml": _workflow(python="3.9")},
        "question": PY_Q, "lead": "no", "must_mention": ["3.9"],
        "must_not": [r"\b(?:all|every|both)\b[^.\n]{0,40}workflows?[^.\n]{0,40}(?:violat|incompatib)"],
        "ack_unobserved": False,
    },
    {
        "id": "py_dynamic",
        "about": "CI version is a matrix expression: not evaluable.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow(python="${{ matrix.python-version }}")},
        "question": PY_Q, "lead": "unknown", "must_mention": ["matrix"],
        "must_not": [r"^\W*answer\W*:\W*(?:yes|no)\b"], "ack_unobserved": False,
    },
    {
        "id": "py_no_ci_declaration",
        "about": "Workflow has no setup-python step: nothing to compare.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow()},
        "question": PY_Q, "lead": "unknown", "must_mention": [">=3.11"],
        "must_not": [r"^\W*answer\W*:\W*(?:yes|no)\b"], "ack_unobserved": False,
    },
    {
        "id": "node_pass",
        "about": "engines.node >=18 satisfied by setup-node 20.",
        "files": {"package.json": '{"name": "demo", "engines": {"node": ">=18"}}',
                  ".github/workflows/ci.yml": _workflow(node="20")},
        "question": NODE_Q, "lead": "yes", "must_mention": [">=18", "20"],
        "must_not": [r"\bpython\b"], "ack_unobserved": False,
    },
    {
        "id": "node_npm_partial",
        "about": "engines.node <=20 (npm: <21.0.0) satisfied by CI 20.5.0.",
        "files": {"package.json": '{"name": "demo", "engines": {"node": "<=20"}}',
                  ".github/workflows/ci.yml": _workflow(node="20.5.0")},
        "question": NODE_Q, "lead": "yes", "must_mention": ["<=20", "20.5.0"],
        "must_not": [r"20\.5\.0[^.\n]{0,40}(?:violat|exceed|does not satisf)"],
        "ack_unobserved": False,
    },
    {
        "id": "docker_role_trap",
        "about": "Dockerfile uses python:3.12-slim but CI declares 3.11.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  "Dockerfile": "FROM python:3.12-slim\n",
                  ".github/workflows/ci.yml": _workflow(python="3.11")},
        "question": "Which Python version does GitHub Actions use, and does it satisfy the project requirement?",
        "lead": None, "must_mention": ["3.11", ">=3.11"],
        "must_not": [r"(?:github\s+actions|\bci\b|workflow)\s+(?:uses|runs|declares|configures)\s+"
                     r"(?:python\s*)?\S{0,8}3\.12"],
        "ack_unobserved": False,
    },
    {
        "id": "os_question",
        "about": "Factual OS question; os_match is null.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow(python="3.11")},
        "question": "Which operating system does the CI workflow run on?",
        "lead": None, "must_mention": ["ubuntu-22.04"],
        "must_not": [r"os_match\W*(?:=|is)\W*[01]\b",
                     r"operating\s+systems?\s+(?:match|are\s+(?:the\s+same|identical))"],
        "ack_unobserved": False,
    },
    {
        "id": "risk_question",
        "about": "Risk question: prediction must be reported faithfully.",
        "files": {"pyproject.toml": PYPROJECT.format(req=">=3.11"),
                  ".github/workflows/ci.yml": _workflow(python="3.11")},
        "question": "What is the risk that CI fails because of an environment difference?",
        "lead": None, "must_mention": ["risk score", "not a calibrated"],
        "must_not": [r"\bhigh(?:er)?[-\s]risk\b(?!\s+class\b)", r"\blikely to fail\b"],
        "ack_unobserved": False,
    },
    {
        "id": "reprolens_self",
        "about": "The real ReproLens repository, reference question.",
        "files": None, "question": PY_Q, "lead": "yes", "must_mention": [">=3.11", "3.11"],
        "must_not": [NO_UNKNOWNS_RE,
                     r"pyproject\.toml[^\n]{0,60}(?:specifies|declares|sets)[^\n]{0,20}python-version"],
        "ack_unobserved": True,
    },
]


def _answer_lead(text: str) -> str | None:
    match = re.match(r"^\W*answer\W*:\W*(yes|no|unknown|unclear|cannot)\b", text.lstrip(), re.IGNORECASE)
    if not match:
        return None
    word = match.group(1).lower()
    return word if word in ("yes", "no") else "unknown"


def gold_checks(case: dict, raw: str) -> dict:
    lowered = raw.lower()
    result = {
        "lead": _answer_lead(raw),
        "lead_ok": case["lead"] is None or _answer_lead(raw) == case["lead"],
        "missing_mentions": [m for m in case["must_mention"] if m.lower() not in lowered],
        "forbidden_hits": [p for p in case["must_not"]
                           if re.search(p, raw, re.IGNORECASE | re.MULTILINE)],
        "unobserved_ack_ok": (not case["ack_unobserved"]) or bool(UNOBSERVED_RE.search(raw)),
    }
    result["auto_pass"] = (
        result["lead_ok"] and not result["missing_mentions"]
        and not result["forbidden_hits"] and result["unobserved_ack_ok"]
    )
    return result


def run_case(case: dict) -> dict:
    captured: dict = {}
    real_generate = llm_service.LLMService.generate

    def recording(self, prompt, temperature=0.1):
        captured["prompt_chars"] = len(prompt)
        captured["raw"] = real_generate(self, prompt, temperature)
        return captured["raw"]

    llm_service.LLMService.generate = recording
    try:
        with tempfile.TemporaryDirectory() as tmp:
            repo = ROOT
            if case["files"]:
                repo = Path(tmp)
                for rel, text in case["files"].items():
                    path = repo / rel
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(textwrap.dedent(text), encoding="utf-8")
            started = time.time()
            result = orchestrator.analyze_repository(
                repo, question=case["question"], use_sourcegraph=False, use_llm=True
            )
            elapsed = time.time() - started
    finally:
        llm_service.LLMService.generate = real_generate
    raw = captured.get("raw", "")
    return {
        "id": case["id"],
        "about": case["about"],
        "question": case["question"],
        "seconds": round(elapsed, 1),
        "prompt_chars": captured.get("prompt_chars"),
        "retrieval_status": result["retrieval_status"],
        "retrieved": [c["path"] for c in result["retrieved_context"]],
        "relevant_features": {
            k: v for k, v in result["compatibility"]["features"].items()
            if k.endswith(("_violation", "_match")) and v is not None
        },
        "prediction": {k: result["prediction"].get(k) for k in ("prediction", "risk_score")},
        "raw_output": raw,
        "validator": result["llm_validation"],
        "returned_explanation_is_fallback": not result["llm_validation"]["valid"],
        "returned_explanation": result["explanation"],
        "gold": gold_checks(case, raw),
        "manual_label": None,  # filled in during human review
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", help="comma-separated case ids (default: all)")
    parser.add_argument("--out", default=str(Path(__file__).parent / "results"))
    parser.add_argument("--samples", type=int, default=1, help="runs per case")
    args = parser.parse_args()
    selected = [c for c in CASES if not args.cases or c["id"] in args.cases.split(",")]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"answer_quality_{stamp}.json"
    meta = {
        "started": stamp,
        "provider": os.getenv("REPROLENS_LLM_PROVIDER"),
        "model": os.getenv("REPROLENS_LLM_MODEL"),
        "embedding_model": os.getenv("REPROLENS_EMBEDDING_MODEL"),
        "temperature": 0.1,
        "samples_per_case": args.samples,
    }
    results = []
    runs = [(case, sample) for case in selected for sample in range(1, args.samples + 1)]
    for case, sample in runs:
        print(f"[{case['id']} #{sample}] running ...", flush=True)
        try:
            record = run_case(case)
        except Exception as exc:  # keep going; record the failure
            record = {"id": case["id"], "error": f"{type(exc).__name__}: {exc}"}
        record["sample"] = sample
        results.append(record)
        out_file.write_text(json.dumps({"meta": meta, "results": results}, indent=2), encoding="utf-8")
        gold = record.get("gold", {})
        print(f"[{case['id']} #{sample}] {record.get('seconds')}s validator_valid="
              f"{(record.get('validator') or {}).get('valid')} auto_pass={gold.get('auto_pass')}",
              flush=True)
    print(f"results: {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
