import io
import json
import socket
import urllib.error
from pathlib import Path

from reprolens.orchestrator import analyze_repository
from reprolens.services.rag_service import build_repository_retriever


def _json_response(data):
    return io.BytesIO(json.dumps(data).encode("utf-8"))


def test_ollama_embeddings_rank_semantically_related_repository_chunk(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "network.md").write_text(
        "Transient connections recover after a retry.", encoding="utf-8"
    )
    (tmp_path / "runtime.md").write_text(
        "Pin the Python runtime version in CI.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setenv(
        "REPROLENS_EMBEDDING_BASE_URL", "http://embedding.local"
    )
    monkeypatch.delenv("REPROLENS_EMBEDDING_TIMEOUT", raising=False)
    calls = []

    def mock_urlopen(request, timeout):
        payload = json.loads(request.data)
        calls.append((request.full_url, payload, timeout))
        if payload["input"] == ["network unavailable"]:
            return _json_response({"embeddings": [[1.0, 0.0]]})
        return _json_response(
            {
                "embeddings": [
                    [1.0, 0.0]
                    if "Transient connections" in text
                    else [0.0, 1.0]
                    for text in payload["input"]
                ]
            }
        )

    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen", mock_urlopen
    )
    retriever = build_repository_retriever(tmp_path)
    results = retriever.retrieve("network unavailable", k=1)

    assert retriever.status == "semantic"
    assert results[0]["source"] == "network.md"
    assert results[0]["score"] == 1.0
    assert len(calls) == 2
    assert all(call[0] == "http://embedding.local/api/embed" for call in calls)
    assert all(call[1]["model"] == "test-embeddings" for call in calls)
    assert all(call[2] == 60 for call in calls)


def test_generated_report_and_irrelevant_directories_are_not_indexed(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "source.md").write_text(
        "Source evidence about runtime compatibility.", encoding="utf-8"
    )
    (tmp_path / "reprolens-report.json").write_text(
        "A generated prediction and previous explanation.", encoding="utf-8"
    )
    ignored_directories = [
        ".git",
        ".pytest_cache",
        "__pycache__",
        "node_modules",
        "build",
        "dist",
        ".venv",
        "venv",
        "env",
    ]
    for directory in ignored_directories:
        path = tmp_path / directory
        path.mkdir()
        (path / "generated.md").write_text(
            "Generated output must not become source evidence.", encoding="utf-8"
        )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setenv(
        "REPROLENS_EMBEDDING_BASE_URL", "http://embedding.local"
    )
    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen",
        lambda request, timeout: _json_response(
            {"embeddings": [[1.0, 0.0] for _ in json.loads(request.data)["input"]]}
        ),
    )

    retriever = build_repository_retriever(tmp_path)
    retrieved = retriever.retrieve("runtime compatibility", k=10)

    assert retriever.status == "semantic"
    assert {chunk.source for chunk in retriever.chunks} == {"source.md"}
    assert {item["source"] for item in retrieved} == {"source.md"}


def test_semantic_status_and_filtered_context_reach_full_orchestration(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "example"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    (tmp_path / "reprolens-report.json").write_text(
        "Prior model output is not repository evidence.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setenv(
        "REPROLENS_EMBEDDING_BASE_URL", "http://embedding.local"
    )
    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen",
        lambda request, timeout: _json_response(
            {"embeddings": [[1.0, 0.0] for _ in json.loads(request.data)["input"]]}
        ),
    )

    result = analyze_repository(
        tmp_path,
        question="Python runtime requires",
        use_sourcegraph=False,
    )

    assert result["retrieval_status"] == "semantic"
    assert result["retrieved_context"]
    assert all(
        context["source"] != "reprolens-report.json"
        for context in result["retrieved_context"]
    )


def test_embedding_failure_status_and_lexical_evidence_reach_orchestration(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "example"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")

    def unavailable(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 501, "provider details must not surface", {}, None
        )

    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen", unavailable
    )

    result = analyze_repository(
        tmp_path,
        question="Python runtime requires",
        use_sourcegraph=False,
    )

    assert result["retrieval_status"] == "lexical_fallback"
    assert result["retrieved_context"]
    assert result["retrieved_context"][0]["source"] == "pyproject.toml"
    assert "provider details" not in str(result)


def test_embedding_http_failure_falls_back_to_lexical_retrieval(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "runtime.md").write_text(
        "Pin the Python runtime version in CI.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")

    def unavailable(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url, 501, "not implemented", {}, None
        )

    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen", unavailable
    )
    retriever = build_repository_retriever(tmp_path)

    results = retriever.retrieve("Python runtime", k=1)

    assert retriever.status == "lexical_fallback"
    assert results[0]["source"] == "runtime.md"


def test_embedding_timeout_falls_back_to_lexical_retrieval(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "runtime.md").write_text(
        "Pin the Python runtime version in CI.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen",
        lambda request, timeout: (_ for _ in ()).throw(socket.timeout()),
    )

    retriever = build_repository_retriever(tmp_path)

    assert retriever.status == "lexical_fallback"
    assert retriever.retrieve("Python runtime", k=1)[0]["source"] == "runtime.md"


def test_query_embedding_failure_switches_to_lexical_fallback(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "runtime.md").write_text(
        "Pin the Python runtime version in CI.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    requests = 0

    def fail_query(request, timeout):
        nonlocal requests
        requests += 1
        if requests == 1:
            return _json_response({"embeddings": [[1.0, 0.0]]})
        raise urllib.error.URLError("private provider details")

    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen", fail_query
    )
    retriever = build_repository_retriever(tmp_path)

    results = retriever.retrieve("Python runtime", k=1)

    assert retriever.status == "lexical_fallback"
    assert results[0]["source"] == "runtime.md"


def test_malformed_embedding_response_uses_lexical_fallback(
    tmp_path: Path, monkeypatch
):
    (tmp_path / "runtime.md").write_text(
        "Pin the Python runtime version in CI.", encoding="utf-8"
    )
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
    monkeypatch.setattr(
        "reprolens.services.rag_service.urllib.request.urlopen",
        lambda request, timeout: _json_response({"embeddings": []}),
    )

    retriever = build_repository_retriever(tmp_path)

    assert retriever.status == "lexical_fallback"
    assert retriever.retrieve("Python runtime", k=1)[0]["source"] == "runtime.md"
