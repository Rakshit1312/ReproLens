"""Export a static dashboard snapshot for continuous deployment (GitHub Pages).

    python -m reprolens.export_static frontend/public/data [--llm]

Writes, from a real analysis of the checked-out repository:

    analysis.json      deterministic ReproLens analysis (no LLM)
    analysis-llm.json  the same with a validated LLM explanation (only with --llm,
                       and only if the configured provider answered)
    models.json        controlled-benchmark model comparison (same as GET /models)
    meta.json          commit, run and generation time of this snapshot

The dashboard built with VITE_STATIC_DATA=true reads these files instead of
calling the API, so each deployment shows the analysis of the deployed commit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .model_comparison import compare_models
from .orchestrator import analyze_repository
from .predictor import run_experiment

DEFAULT_QUESTION = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions?"
)
# Named questions for automation (`reprolens analyze --question-preset NAME`),
# so workflow files need not contain question text that retrieval would match.
QUESTION_PRESETS = {"requirement": DEFAULT_QUESTION}


def models_payload() -> dict[str, Any]:
    """Controlled-benchmark model comparison (shared with the API's /models)."""
    experiment = run_experiment()
    return {
        "dataset_size": experiment["dataset_size"],
        "training_examples": experiment["training_examples"],
        "test_examples": experiment["test_examples"],
        "random_state": experiment["random_state"],
        "evaluation_type": "controlled_holdout",
        "warning": (
            "Results are preliminary because the benchmark "
            "contains only 20 controlled examples."
        ),
        "models": experiment["results"],
        "cross_validation": compare_models(),
        "external_baseline": external_baseline(),
        "repeated_runs": repeated_runs(),
    }


REPEATED_RUNS = (
    Path(__file__).resolve().parents[1]
    / "docs" / "research" / "repeated_runs" / "results.json"
)


def repeated_runs() -> dict[str, Any] | None:
    """Repeated runs (mean ± SD) and the ablation, from their results file.

    Produced by docs/research/repeated_runs/repeated_runs_ablation.py; these
    are the primary results reported in the paper. None when absent.
    """
    try:
        data = json.loads(REPEATED_RUNS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    a = data.get("experiment_a") or {}
    b = data.get("experiment_b") or {}
    strip = lambda block: {  # noqa: E731 - keep mean and sd, drop per-run lists
        name: {metric: {"mean": v["mean"], "sd": v["sd"]} for metric, v in metrics.items()}
        for name, metrics in (block or {}).items()
    }
    return {
        "experiment_a": {"protocol": a.get("protocol"), "seeds": a.get("seeds"), "models": strip(a.get("models"))},
        "ablation": {model: strip(variants) for model, variants in (a.get("ablation") or {}).items()},
        "experiment_b": {"seeds": b.get("seeds"), "models": strip(b.get("models"))} if b else None,
    }


EXTERNAL_BASELINE = (
    Path(__file__).resolve().parents[1]
    / "docs" / "research" / "gadfpd_baseline" / "gadfpd_baseline_results.json"
)
_EXTERNAL_KEYS = (
    "experiment", "source_sha256", "random_seed", "temporal_cutoff", "feature_names",
    "train", "test", "repo_leakage", "results", "limitations",
)


def external_baseline() -> dict[str, Any] | None:
    """Experiment B (GADFPD general CI outcome baseline), from its saved results.

    Read-only: the experiment needs the 185 MB dataset, so the dashboard shows
    the recorded results. Local file paths are not passed on. None when the
    results file is absent (for example inside the Docker image).
    """
    try:
        data = json.loads(EXTERNAL_BASELINE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {key: data[key] for key in _EXTERNAL_KEYS if key in data}


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def export(out_dir: Path, repo: Path, llm: bool, question: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": os.getenv("REPROLENS_COMMIT") or os.getenv("GITHUB_SHA"),
        "ref": os.getenv("GITHUB_REF_NAME"),
        "run_url": (
            f"{os.getenv('GITHUB_SERVER_URL')}/{os.getenv('GITHUB_REPOSITORY')}"
            f"/actions/runs/{os.getenv('GITHUB_RUN_ID')}"
            if os.getenv("GITHUB_RUN_ID") else None
        ),
        "question": question,
        "llm_snapshot": False,
    }
    _write(out_dir / "analysis.json", analyze_repository(repo, use_sourcegraph=False))
    _write(out_dir / "models.json", models_payload())
    from .demo_scenarios import scenario_summaries

    _write(out_dir / "scenarios.json", {"scenarios": scenario_summaries()})
    if llm:
        try:
            result = analyze_repository(repo, question=question, use_sourcegraph=False,
                                        use_llm=True)
            _write(out_dir / "analysis-llm.json", result)
            meta["llm_snapshot"] = True
            meta["llm_valid"] = (result.get("llm_validation") or {}).get("valid")
        except Exception as error:  # the deployment must not depend on the LLM
            meta["llm_error"] = f"{type(error).__name__}: {error}"[:300]
    _write(out_dir / "meta.json", meta)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m reprolens.export_static")
    parser.add_argument("out_dir")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--llm", action="store_true",
                        help="Also export a snapshot with a validated LLM explanation")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    args = parser.parse_args(argv)
    meta = export(Path(args.out_dir), Path(args.repo), args.llm, args.question)
    print(json.dumps(meta, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
