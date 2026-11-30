from __future__ import annotations

from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError as exc:
    raise RuntimeError(
        "Install the api extra: pip install -e '.[api]'"
    ) from exc

from reprolens.orchestrator import RepositoryNotFoundError, analyze_repository
from reprolens.export_static import models_payload
from reprolens.services.llm_service import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
)


app = FastAPI(
    title="ReproLens API",
    version="0.3.0",
)


class AnalyzeRequest(BaseModel):
    repository: str
    question: str | None = None
    top_k: int = 5
    sourcegraph: bool = True
    llm: bool = False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "reprolens-api",
    }


@app.post("/analyze")
def analyze(request: AnalyzeRequest):
    try:
        return analyze_repository(
            Path(request.repository),
            question=request.question,
            top_k=request.top_k,
            use_sourcegraph=request.sourcegraph,
            use_llm=request.llm,
        )
    except RepositoryNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from None
    except LLMConfigurationError:
        raise HTTPException(
            status_code=503,
            detail=(
                "LLM configuration is incomplete. Check the configured provider, "
                "model, and hosted API key."
            ),
        ) from None
    except LLMTimeoutError:
        raise HTTPException(
            status_code=504,
            detail="LLM provider request timed out. Retry or check provider availability.",
        ) from None
    except LLMProviderError:
        raise HTTPException(
            status_code=503,
            detail="LLM provider is unavailable or returned an invalid response.",
        ) from None


@app.get("/models")
def models():
    """
    Compare all ReproLens prediction approaches
    on the controlled benchmark.
    """

    return models_payload()