from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .diff import compare
from .extractor import (
    fingerprint_ci,
    fingerprint_local,
    fingerprint_repository,
)
from .orchestrator import (
    RepositoryNotFoundError,
    analyze_repository,
    resolve_repository,
)
from .services.llm_service import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
)


def _value(section: dict, key: str):
    item = section.get(key)
    return item.get("value") if item else None


def print_analysis(result: dict) -> None:
    """Print a concise human-readable ReproLens analysis."""

    print()
    print("=" * 60)
    print("                 ReproLens Pre-CI Analysis")
    print("=" * 60)

    print(f"\nRepository: {result['repository']}")

    compatibility = result["compatibility"]
    features = compatibility.get("features", {})
    candidates = compatibility.get(
        "compatibility", {}
    ).get("candidates", [])

    prediction = result.get("prediction", {})

    print("\n[1] ENVIRONMENT")
    print("-" * 60)

    dev = result["development_fingerprint"]
    ci = result["ci_fingerprint"]

    dev_python = _value(
        dev.get("runtime_declarations", {}),
        "python",
    ) or _value(dev.get("requirements", {}), "python")

    ci_python = _value(
        ci.get("runtime_declarations", {}),
        "python",
    ) or _value(ci.get("runtimes", {}), "python")

    ci_runner = _value(
        ci.get("platform", {}),
        "ci_runner",
    )

    print(
        f"Development Python declaration: "
        f"{dev_python or 'unknown'}"
    )
    print(
        f"CI Python configuration        : "
        f"{ci_python or 'unknown'}"
    )
    print(
        f"CI runner                      : "
        f"{ci_runner or 'unknown'}"
    )

    difference_count = features.get(
        "environment_difference_count",
        0,
    )

    print(
        f"Environment differences        : "
        f"{difference_count} across "
        f"{features.get('environment_comparison_count', 0)} known comparisons"
    )

    print("\n[2] COMPATIBILITY")
    print("-" * 60)

    if candidates:
        for candidate in candidates:
            print(
                f"- [{candidate['code']}] "
                f"{candidate['reason']} "
                f"({candidate['severity']})"
            )
    else:
        print(
            "No compatibility risk candidates "
            "detected from available metadata."
        )

    print("\n[3] PREDICTION")
    print("-" * 60)

    if prediction:
        risk = prediction.get(
            "risk_score",
            0,
        )

        label = (
            "HIGH RISK"
            if prediction.get("prediction") == 1
            else "LOW RISK"
        )

        print(f"Prediction : {label}")
        print(f"Risk score : {risk:.3f}")
        print(
            f"Threshold  : "
            f"{prediction.get('threshold', 0.5):.2f}"
        )

        print(
            "\nModel status: "
            f"{prediction.get('status', 'unknown')}"
        )

    print("\n[4] EVIDENCE")
    print("-" * 60)

    contexts = result.get(
        "retrieved_context",
        [],
    )

    print(
        f"Local repository evidence retrieved: "
        f"{len(contexts)} | "
        f"retrieval: {result.get('retrieval_status', 'unknown')}"
    )

    sourcegraph = result.get(
        "sourcegraph_results",
        []
    )

    print(
        f"Sourcegraph status: "
        f"{result.get('sourcegraph_status', 'unknown')} | "
        f"results: "
        f"{len(sourcegraph)}"
    )

    if contexts:
        print("\nTop retrieved context:")

        for context in contexts[:3]:
            print(
                f"- {context.get('source', 'unknown')}"
            )

    print("\n[5] RECOMMENDATION")
    print("-" * 60)

    if candidates:
        print(
            "Investigate the detected compatibility "
            "candidate(s) before CI execution."
        )
    elif prediction.get("prediction") == 1:
        print(
            "Review the repository and CI environment "
            "for potential incompatibilities."
        )
    else:
        print(
            "No immediate environment-induced risk "
            "was detected from available evidence."
        )

    explanation = result.get("explanation")
    if explanation:
        metadata = result.get("llm_metadata") or {}
        provider = metadata.get("provider", "configured provider")
        model = metadata.get("model", "configured model")
        print(f"\n[6] LLM EXPLANATION ({provider} / {model})")
        print("-" * 60)
        print(explanation)

    print("\n" + "=" * 60)
    print(
        "Note: prediction is currently a prototype "
        "benchmark-model signal."
    )
    print("=" * 60)
    print()


def _run_sourcegraph(args) -> int:
    """`reprolens sourcegraph`: an explicit, user-requested Sourcegraph search."""
    from datetime import datetime, timezone

    from .services.sourcegraph_service import SourcegraphService

    service = SourcegraphService(allow_anonymous=True)
    results = service.search(args.query, repo=args.repo, limit=args.limit)
    evidence = {
        "endpoint": service.endpoint,
        "query": args.query,
        "repo": args.repo or service.repository,
        "authenticated": bool(service.token),
        "status": service.status,
        "searched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "result_count": len(results),
        "results": [
            {
                "repository": r.repository,
                "path": r.path,
                "url": service.file_url(r.repository, r.path),
                "preview": r.preview[:300],
            }
            for r in results
        ],
    }
    if args.output:
        Path(args.output).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if args.json:
        print(json.dumps(evidence, indent=2))
    elif not args.output or results:
        print(f"Sourcegraph {service.endpoint} | status: {service.status} | "
              f"results: {len(results)}")
        for item in evidence["results"]:
            print(f"- {item['repository']}: {item['path']}")
            if item["url"]:
                print(f"  {item['url']}")
            first = item["preview"].strip().splitlines()[:1]
            if first:
                print(f"    {first[0][:160]}")
    return 0 if service.status.startswith("success") else 1


def main():
    parser = argparse.ArgumentParser(
        prog="reprolens",
        description=(
            "ReproLens environment analysis "
            "and pre-CI risk prediction"
        ),
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    p = sub.add_parser(
        "fingerprint",
        help="Extract a repository fingerprint",
    )

    p.add_argument(
        "path",
        nargs="?",
        default=".",
    )

    p.add_argument(
        "--local",
        action="store_true",
        help="Fingerprint the actual local machine",
    )

    p.add_argument(
        "--ci",
        action="store_true",
        help="Extract the CI-side GitHub Actions fingerprint",
    )

    p.add_argument(
        "--output",
        "-o",
    )

    a = sub.add_parser(
        "analyze",
        help="Run the ReproLens analysis pipeline",
    )

    a.add_argument(
        "path",
        nargs="?",
        default=".",
    )

    a.add_argument(
        "--question",
        "-q",
    )

    a.add_argument(
        "--question-preset",
        choices=["requirement"],
        help="Use a named question (requirement: does the CI Python version "
             "satisfy the pyproject requirement?)",
    )

    a.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    a.add_argument(
        "--no-sourcegraph",
        action="store_true",
    )

    a.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON output",
    )

    a.add_argument(
        "--llm",
        action="store_true",
        help="Include an explanation from the configured LLM provider",
    )

    a.add_argument(
        "--output",
        "-o",
        help="Write the machine-readable analysis report to a file",
    )

    c = sub.add_parser(
        "compare",
        help="Compare two fingerprint JSON files",
    )

    c.add_argument("development")
    c.add_argument("ci")
    c.add_argument("--output", "-o")

    s = sub.add_parser(
        "sourcegraph",
        help="Run a Sourcegraph code search (cross-repository)",
    )
    s.add_argument("query", help="Sourcegraph query, e.g. 'file:.github/workflows setup-python'")
    s.add_argument("--repo", help="Restrict to a repository (owner/name or a repo: regexp)")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--json", action="store_true", help="Print raw JSON output")
    s.add_argument("--output", "-o", help="Write the results as JSON evidence to a file")

    args = parser.parse_args()

    if args.command == "sourcegraph":
        raise SystemExit(_run_sourcegraph(args))

    if args.command == "analyze":

        question = args.question
        if args.question_preset:
            from .export_static import QUESTION_PRESETS

            question = QUESTION_PRESETS[args.question_preset]

        try:
            result = analyze_repository(
                args.path,
                question=question,
                top_k=args.top_k,
                use_sourcegraph=not args.no_sourcegraph,
                use_llm=args.llm,
            )
        except RepositoryNotFoundError as error:
            print(f"reprolens: {error}", file=sys.stderr)
            raise SystemExit(2) from None
        except LLMConfigurationError:
            print(
                "reprolens: LLM configuration error. Check "
                "REPROLENS_LLM_PROVIDER, REPROLENS_LLM_MODEL, and "
                "REPROLENS_LLM_API_KEY.",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        except LLMTimeoutError:
            print(
                "reprolens: LLM request timed out. Check provider availability "
                "and REPROLENS_LLM_TIMEOUT, then retry.",
                file=sys.stderr,
            )
            raise SystemExit(2) from None
        except LLMProviderError as error:
            print(
                "reprolens: LLM provider failed or is unavailable. Check the "
                "configured endpoint and model, then retry."
                + (f" Reason: {error.safe_detail}" if getattr(error, "safe_detail", None)
                   else ""),
                file=sys.stderr,
            )
            raise SystemExit(2) from None

        if args.json or args.output:
            text = json.dumps(result, indent=2)
            if args.output:
                Path(args.output).write_text(
                    text + "\n",
                    encoding="utf-8",
                )
            else:
                print(text)
        else:
            print_analysis(result)

        return

    if args.command == "fingerprint":

        if not args.local:
            try:
                resolve_repository(args.path)
            except RepositoryNotFoundError as error:
                print(f"reprolens: {error}", file=sys.stderr)
                raise SystemExit(2) from None

        fp = (
            fingerprint_local()
            if args.local
            else fingerprint_ci(args.path)
            if args.ci
            else fingerprint_repository(args.path)
        )

        result = fp.to_dict()

    else:

        result = compare(
            json.loads(
                Path(args.development).read_text()
            ),
            json.loads(
                Path(args.ci).read_text()
            ),
        )

    text = json.dumps(
        result,
        indent=2,
    )

    if getattr(args, "output", None):
        Path(args.output).write_text(
            text + "\n",
            encoding="utf-8",
        )
    else:
        print(text)


if __name__ == "__main__":
    main()