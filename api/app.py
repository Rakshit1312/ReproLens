from __future__ import annotations

from pathlib import Path

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
except ImportError as exc:
    raise RuntimeError(
        "Install the api extra: pip install -e '.[api]'"
    ) from exc

import json
import os
import queue
import threading

from reprolens.orchestrator import (
    RepositoryCloneFailed,
    RepositoryNotFoundError,
    analyze_repository,
)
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
    # A local folder or a public GitHub URL (https://github.com/OWNER/REPO).
    repository: str
    question: str | None = None
    top_k: int = 5
    # Opt-in: sends a code-search query to public sourcegraph.com.
    sourcegraph: bool = False
    sourcegraph_query: str | None = None
    llm: bool = False
    # Use the machine running the API as the development environment.
    local: bool = False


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
            request.repository.strip() or ".",
            question=(request.question or "").strip() or None,
            top_k=request.top_k,
            use_sourcegraph=request.sourcegraph,
            use_llm=request.llm,
            sourcegraph_query=(request.sourcegraph_query or "").strip() or None,
            sourcegraph_anonymous=True,
            compare_local=request.local,
        )
    except RepositoryCloneFailed as error:
        raise HTTPException(status_code=422, detail=str(error)) from None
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
    except LLMProviderError as error:
        # safe_detail holds only the status and the provider's own error
        # message, with the API key masked; never the raw response.
        reason = getattr(error, "safe_detail", "")
        raise HTTPException(
            status_code=503,
            detail="LLM provider is unavailable or returned an invalid response."
            + (f" Reason: {reason}" if reason else ""),
        ) from None


@app.post("/analyze/stream")
def analyze_stream(request: AnalyzeRequest):
    """The analysis as newline-delimited JSON: one line per pipeline step as it
    starts and ends, then the report ({"type": "result"}) or an error
    ({"type": "error", "status", "detail"}). An LLM failure does not stop the
    analysis: the report says llm_status "failed" with a safe llm_error."""
    events: queue.Queue = queue.Queue()

    def work():
        try:
            report = analyze_repository(
                request.repository.strip() or ".",
                question=(request.question or "").strip() or None,
                top_k=request.top_k,
                use_sourcegraph=request.sourcegraph,
                use_llm=request.llm,
                sourcegraph_query=(request.sourcegraph_query or "").strip() or None,
                sourcegraph_anonymous=True,
                compare_local=request.local,
                on_step=lambda record: events.put({"type": "step", **record}),
                capture_llm_errors=True,
            )
            events.put({"type": "result", "report": report})
        except RepositoryCloneFailed as error:
            events.put({"type": "error", "status": 422, "detail": str(error)})
        except RepositoryNotFoundError as error:
            events.put({"type": "error", "status": 404, "detail": str(error)})
        except Exception:
            events.put({"type": "error", "status": 500, "detail": "The analysis stopped unexpectedly."})
        finally:
            events.put(None)

    threading.Thread(target=work, daemon=True).start()

    def lines():
        while True:
            item = events.get()
            if item is None:
                return
            yield json.dumps(item, default=str) + "\n"

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/pipeline")
def pipeline():
    """ReproLens's own CI/CD runs and deployments, live from GitHub (cached)."""
    from reprolens.pipeline_status import pipeline_status
    from reprolens.remote_repo import github_web_url

    return pipeline_status(github_web_url(Path(__file__).resolve().parents[1]))


@app.get("/status")
def status():
    """Live configuration status for the dashboard. Never returns secrets."""
    from reprolens.services.llm_service import LLMService, api_key_shape
    from reprolens.services.sourcegraph_service import SourcegraphService

    llm: dict = {"configured": False}
    try:
        service = LLMService()
        llm = {
            "configured": bool(service.model)
            and (service.provider == "ollama" or bool(service.api_key)),
            "provider": service.provider,
            "model": service.model,
            "contract": (os.environ.get("REPROLENS_LLM_CONTRACT") or "prose").lower(),
            # Format check only ('google', 'other', ...); never the key itself.
            "key_format": api_key_shape(service.api_key),
        }
    except LLMConfigurationError:
        pass
    from reprolens.remote_repo import github_web_url

    sourcegraph = SourcegraphService(allow_anonymous=True)
    return {
        "status": "ok",
        "version": app.version,
        "working_directory": str(Path.cwd()),
        # ReproLens's own GitHub repository (its CI/CD runs and pull requests).
        "project_repository_url": github_web_url(Path(__file__).resolve().parents[1]),
        "llm": llm,
        "sourcegraph": {
            "endpoint": sourcegraph.endpoint,
            "token_configured": bool(sourcegraph.token),
            "anonymous_public_search": sourcegraph.is_public_instance,
        },
    }


@app.get("/scenarios")
def scenarios():
    """The built-in demo repositories, each analysed deterministically."""
    from reprolens.demo_scenarios import scenario_summaries

    return {"scenarios": scenario_summaries()}


@app.get("/models")
def models():
    """
    Compare all ReproLens prediction approaches
    on the controlled benchmark.
    """

    return models_payload()