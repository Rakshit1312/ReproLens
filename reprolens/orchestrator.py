from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .diff import analyze_compatibility
from .extractor import fingerprint_ci, fingerprint_repository
from .repo_prediction import predict_repository
from .services.evidence_validator import validate_explanation
from .services.llm_service import (
    DEFAULT_DIAGNOSIS_QUESTION,
    LLMConfigurationError,
    LLMService,
    grounded_prompt,
)
from .services.rag_service import build_repository_retriever
from .services.sourcegraph_service import SourcegraphService


class RepositoryNotFoundError(ValueError):
    """The repository path does not exist or is not a directory."""


def resolve_repository(repo: str | Path) -> Path:
    """The repository as an absolute directory path, or RepositoryNotFoundError.

    A missing path must never be analysed: with no files to read, every
    fingerprint is empty and the result would look like a genuine low-risk
    analysis.
    """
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
) -> dict[str, Any]:
    repo = resolve_repository(repo)
    dev = fingerprint_repository(repo).to_dict()
    ci = fingerprint_ci(repo).to_dict()
    compatibility = analyze_compatibility(dev, ci)

    prediction = predict_repository(
        compatibility["features"]
    )

    retriever = build_repository_retriever(repo)
    query = question or (
        "CI workflow runtime version requirements dependencies "
        "pyproject.toml package.json Dockerfile"
    )
    contexts = retriever.retrieve(query, k=top_k)

    explanation = None
    llm_metadata = None
    llm_validation = None
    contract_mode = _llm_contract_mode() if use_llm else "prose"
    if use_llm and contract_mode == "claims":
        # Phase 4 structured-claims contract: the model proposes claims,
        # ReproLens validates them and writes the explanation itself.
        from .services.claims_renderer import explain_with_claims

        llm = LLMService()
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
        explanation = claims_result.explanation
        llm_validation = {
            "valid": claims_result.valid,
            "violations": claims_result.violations,
        }
        llm_metadata = {
            "provider": llm.provider,
            "model": llm.model,
        }
    elif use_llm:
        llm = LLMService()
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

        # Deterministic post-generation validation.
        # Checks cited paths and null-feature contradictions against the
        # structured fingerprint before returning the explanation to the caller.
        validation = validate_explanation(
            raw_explanation,
            development_fingerprint=dev,
            ci_fingerprint=ci,
            compatibility=compatibility,
            contexts=contexts,
            repo_root=repo,
            question=question,
            prediction=prediction,
        )
        llm_validation = {
            "valid": validation.valid,
            "violations": validation.violations,
        }
        if validation.valid:
            explanation = raw_explanation
        else:
            # Surface the safe fallback so callers can distinguish a validated
            # explanation from one that failed validation.
            explanation = validation.safe_fallback

        llm_metadata = {
            "provider": llm.provider,
            "model": llm.model,
        }

    sourcegraph_results = []
    sourcegraph_status = "disabled"
    if use_sourcegraph:
        try:
            remote = SourcegraphService()
            info = remote.search(
                query,
                repo=None,
                limit=top_k,
            )
            sourcegraph_results = [
                {
                    "path": r.path,
                    "repository": r.repository,
                    "preview": r.preview,
                }
                for r in info
            ]
            sourcegraph_status = remote.status
        except Exception:
            sourcegraph_results = []
            sourcegraph_status = "failed"

    return {
        "repository": str(repo),
        "development_fingerprint": dev,
        "ci_fingerprint": ci,
        "compatibility": compatibility,
        "prediction": prediction,
        "retrieved_context": contexts,
        "retrieval_status": getattr(retriever, "status", "lexical"),
        "sourcegraph_results": sourcegraph_results,
        "sourcegraph_status": sourcegraph_status,
        "llm_enabled": use_llm,
        "llm_status": "generated" if use_llm else "disabled",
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
