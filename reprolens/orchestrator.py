from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable

from .diff import analyze_compatibility
from .extractor import fingerprint_ci, fingerprint_repository
from .repo_prediction import predict_repository
from .services.evidence_validator import validate_explanation
from .services.llm_service import (
    DEFAULT_DIAGNOSIS_QUESTION,
    LLMConfigurationError,
    LLMProviderError,
    LLMService,
    LLMTimeoutError,
    grounded_prompt,
)
from .services.rag_service import build_repository_retriever
from .services.sourcegraph_service import SourcegraphService


class RepositoryNotFoundError(ValueError):
    """The repository path does not exist or is not a directory."""


class RepositoryCloneFailed(RepositoryNotFoundError):
    """A GitHub repository URL could not be cloned."""


def resolve_repository(repo: str | Path) -> Path:
    """The repository as an absolute directory path, or RepositoryNotFoundError.

    A missing path must never be analysed: with no files to read, every
    fingerprint is empty and the result would look like a genuine low-risk
    analysis.
    """
    from .demo_scenarios import SCENARIOS, is_demo_spec, parse_demo_spec, scenario_path
    from .remote_repo import RepositoryCloneError, clone_github_repository, parse_github_url

    if isinstance(repo, str) and is_demo_spec(repo):
        scenario = parse_demo_spec(repo)
        if scenario is None:
            names = ", ".join(s["id"] for s in SCENARIOS)
            raise RepositoryNotFoundError(f"Unknown demo scenario. Available: {names}.")
        return scenario_path(scenario).resolve()

    github = parse_github_url(str(repo)) if isinstance(repo, str) else None
    if github:
        try:
            return clone_github_repository(*github).resolve()
        except RepositoryCloneError as error:
            raise RepositoryCloneFailed(str(error)) from None
    path = Path(repo).resolve()
    if not path.is_dir():
        raise RepositoryNotFoundError(
            f"Repository path not found or not a directory: {path}"
        )
    return path


_LLM_CONTRACTS = ("prose", "claims")


def _llm_contract_mode() -> str:
    """REPROLENS_LLM_CONTRACT: 'prose' (default) or 'claims' (Phase 4)."""
    mode = (os.environ.get("REPROLENS_LLM_CONTRACT") or "prose").strip().lower()
    if mode not in _LLM_CONTRACTS:
        raise LLMConfigurationError(
            f"REPROLENS_LLM_CONTRACT must be one of {_LLM_CONTRACTS}, not {mode!r}."
        )
    return mode


def _env_flag(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() in ("1", "true", "yes", "on")


def analyze_repository(
    repo: str | Path,
    question: str | None = None,
    top_k: int = 5,
    use_sourcegraph: bool = True,
    use_llm: bool = False,
    sourcegraph_query: str | None = None,
    sourcegraph_anonymous: bool = False,
    compare_local: bool = False,
    on_step: Callable[[dict[str, Any]], None] | None = None,
    capture_llm_errors: bool = False,
) -> dict[str, Any]:
    """Analyse a local folder or a public GitHub repository URL.

    compare_local: use this computer as the development environment (its
    operating system and observed runtimes) in addition to the repository's
    declarations; see local_compare.

    on_step: called with each pipeline stage as it starts and ends (see
    progress.Steps); the same records are returned in report["steps"].

    capture_llm_errors: record an LLM failure in the report (llm_status
    "failed", llm_error) instead of raising, so the deterministic results are
    still returned.
    """
    from . import progress

    steps = progress.Steps(on_step)
    requested = str(repo)

    with steps.run("resolve", "Resolve repository") as step:
        repo = resolve_repository(repo)
        step.detail = progress.describe_source(requested, repo)

    with steps.run("dev_fingerprint", "Development fingerprint") as step:
        dev = fingerprint_repository(repo).to_dict()
        step.detail = progress.describe_fingerprint(dev)

    with steps.run("ci_fingerprint", "CI fingerprint") as step:
        ci = fingerprint_ci(repo).to_dict()
        step.detail = progress.describe_ci(ci, _workflow_files(repo))

    if compare_local:
        with steps.run("local", "This computer") as step:
            from .local_compare import merge_local, with_runner_os

            dev = merge_local(dev)
            ci = with_runner_os(ci)
            step.detail = progress.describe_local(dev)

    with steps.run("compare", "Compare and check compatibility") as step:
        compatibility = analyze_compatibility(dev, ci)
        step.detail = progress.describe_compatibility(compatibility)

    with steps.run("predict", "Risk prediction (prototype model)") as step:
        prediction = predict_repository(compatibility["features"])
        step.detail = progress.describe_prediction(prediction)

    with steps.run("retrieve", "Evidence retrieval (RAG)") as step:
        retriever = build_repository_retriever(repo)
        query = question or (
            "CI workflow runtime version requirements dependencies "
            "pyproject.toml package.json Dockerfile"
        )
        contexts = retriever.retrieve(query, k=top_k)
        step.detail = progress.describe_contexts(contexts, getattr(retriever, "status", "lexical"))

    explanation = None
    llm_metadata = None
    llm_validation = None
    llm_status = "disabled"
    llm_error = None
    if not use_llm:
        steps.skip("llm", "AI explanation and claim validation", "AI explanation not requested")
    else:
        try:
            with steps.run("llm", "AI explanation and claim validation") as step:
                explanation, llm_validation, llm_metadata = _explain(
                    question, compatibility, prediction, contexts, dev, ci, repo
                )
                llm_status = "generated"
                step.detail = progress.describe_llm(llm_metadata, llm_validation)
        except (LLMConfigurationError, LLMTimeoutError, LLMProviderError) as error:
            if not capture_llm_errors:
                raise
            llm_status = "failed"
            llm_error = progress.safe_llm_error(error)

    sourcegraph_results = []
    sourcegraph_status = "disabled"
    sourcegraph_query = sourcegraph_query or _default_sourcegraph_query(repo)
    if not use_sourcegraph:
        steps.skip("sourcegraph", "Sourcegraph public code search", "Sourcegraph not requested")
    else:
        with steps.run("sourcegraph", "Sourcegraph public code search") as step:
            try:
                remote = (
                    SourcegraphService(allow_anonymous=True)
                    if sourcegraph_anonymous
                    else SourcegraphService()
                )
                info = remote.search(
                    sourcegraph_query,
                    repo=None,
                    limit=top_k,
                )
                sourcegraph_results = [
                    {
                        "path": r.path,
                        "repository": r.repository,
                        "preview": r.preview,
                        "url": _safe_file_url(remote, r.repository, r.path),
                    }
                    for r in info
                ]
                sourcegraph_status = remote.status
            except Exception:
                sourcegraph_results = []
                sourcegraph_status = "failed"
            step.detail = progress.describe_sourcegraph(
                sourcegraph_status, sourcegraph_results, sourcegraph_query
            )

    from .ci_summary import violations
    from .remote_repo import github_web_url

    report: dict[str, Any] = {
        "repository": str(repo),
        "requested_repository": requested,
        "repository_url": github_web_url(repo),
        "question": question,
        "retrieval_query": query,
        "sourcegraph_query": sourcegraph_query if use_sourcegraph else None,
        "development_source": "repository + this computer" if compare_local else "repository",
        # GitHub Actions workflow files found; none means there is no CI side
        # to compare, so every check stays unknown.
        "ci_workflow_files": _workflow_files(repo),
        "development_fingerprint": dev,
        "ci_fingerprint": ci,
        "compatibility": compatibility,
        "prediction": prediction,
        "retrieved_context": contexts,
        "retrieval_status": getattr(retriever, "status", "lexical"),
        "sourcegraph_results": sourcegraph_results,
        "sourcegraph_status": sourcegraph_status,
        "llm_enabled": use_llm,
        "llm_status": llm_status,
        "llm_error": llm_error,
        "explanation": explanation,
        "llm_metadata": llm_metadata,
        "llm_validation": llm_validation,
        "llm_input": {
            "question": query,
            "risk": compatibility,
            "prediction": prediction,
            "context_count": len(contexts),
        },
        "note": (
            "Prediction is a prototype benchmark-model signal. "
            "Compatibility candidates are hypotheses until supported "
            "by evidence."
        ),
    }
    from .demo_scenarios import parse_demo_spec

    scenario = parse_demo_spec(requested)
    if scenario:
        # A built-in demo lives in this project's demo/fixtures folder: link to
        # that folder, not to the whole project.
        report["demo_scenario"] = scenario
        if report["repository_url"]:
            report["repository_url"] += f"/tree/main/demo/fixtures/{scenario}"

    with steps.run("gate", "CI gate (deterministic rule)") as step:
        found = violations(report)
        report["gate"] = {
            "passed": not found,
            "violations": found,
            "rule": (
                "Fails only on a deterministic requirement violation; the risk "
                "score and the AI explanation never decide pass or fail."
            ),
        }
        step.detail = progress.describe_gate(report)
    report["steps"] = steps.records
    return report


def _explain(question, compatibility, prediction, contexts, dev, ci, repo):
    """The AI explanation, its validation and model metadata."""
    contract_mode = _llm_contract_mode()
    llm = LLMService()
    metadata = {"provider": llm.provider, "model": llm.model}
    if contract_mode == "claims":
        # Phase 4 structured-claims contract: the model proposes claims,
        # ReproLens validates them and writes the explanation itself.
        from .services.claims_renderer import explain_with_claims

        claims_result = explain_with_claims(
            llm,
            question or DEFAULT_DIAGNOSIS_QUESTION,
            compatibility,
            prediction,
            contexts,
            dev,
            ci,
            json_mode=_env_flag("REPROLENS_LLM_JSON_MODE"),
        )
        validation = {"valid": claims_result.valid, "violations": claims_result.violations}
        return claims_result.explanation, validation, metadata

    # The retrieval query is a keyword string; without a user question the
    # model is asked for a general diagnosis instead.
    prompt = grounded_prompt(
        question or DEFAULT_DIAGNOSIS_QUESTION,
        compatibility,
        prediction,
        contexts,
        dev,
        ci,
    )
    raw_explanation = llm.generate(prompt)
    # Deterministic post-generation validation: cited paths and null-feature
    # contradictions are checked against the structured fingerprint.
    result = validate_explanation(
        raw_explanation,
        development_fingerprint=dev,
        ci_fingerprint=ci,
        compatibility=compatibility,
        contexts=contexts,
        repo_root=repo,
        question=question,
        prediction=prediction,
    )
    validation = {"valid": result.valid, "violations": result.violations}
    # The safe fallback distinguishes a rejected explanation from a validated one.
    return (raw_explanation if result.valid else result.safe_fallback), validation, metadata


def _workflow_files(repo: Path) -> list[str]:
    folder = repo / ".github" / "workflows"
    if not folder.is_dir():
        return []
    return sorted(
        f".github/workflows/{p.name}"
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in (".yml", ".yaml")
    )


def _default_sourcegraph_query(repo: Path) -> str:
    """A public code-search query about the runtime this repository declares."""
    if (repo / "pyproject.toml").is_file():
        return r"file:pyproject\.toml requires-python lang:toml"
    if (repo / "package.json").is_file():
        # lang:json keeps the search fast (a bare "engines node" took ~60 s).
        return r'file:package\.json "engines" lang:json'
    return r"file:^\.github/workflows/ runs-on lang:yaml"


def _safe_file_url(service: Any, repository: str | None, path: str) -> str:
    try:
        return service.file_url(repository, path)
    except Exception:
        return ""
