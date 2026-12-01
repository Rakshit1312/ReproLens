import urllib.error
import urllib.parse
from pathlib import Path

from reprolens.services.rag_service import build_repository_retriever
from reprolens.services.sourcegraph_service import SourcegraphService


def test_local_retriever_finds_environment_code(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)
    (tmp_path / "environment.py").write_text("NODE_VERSION = '20'\nCI_NODE = '18'\n", encoding="utf-8")
    r = build_repository_retriever(tmp_path)
    results = r.retrieve("Node CI environment version", k=3)
    assert results
    assert results[0]["source"] == "environment.py"


def test_targeted_environment_query_prefers_extraction_evidence(
    tmp_path: Path, monkeypatch
):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "EXTRACTION_SPEC.md").write_text(
        "CI workflow runtime version requirements dependencies "
        "pyproject.toml package.json Dockerfile",
        encoding="utf-8",
    )
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "App.jsx").write_text(
        "environment runtime dependency CI build configuration compatibility",
        encoding="utf-8",
    )

    retriever = build_repository_retriever(tmp_path)
    results = retriever.retrieve(
        "CI workflow runtime version requirements dependencies "
        "pyproject.toml package.json Dockerfile",
        k=2,
    )

    assert Path(results[0]["source"]) == Path("docs") / "EXTRACTION_SPEC.md"


class _MockSourcegraphResponse:
    def __init__(self, body: str):
        self.body = body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None

    def read(self):
        return self.body


def _configure_sourcegraph(monkeypatch):
    monkeypatch.setenv("SRC_ACCESS_TOKEN", "test-token")
    monkeypatch.setenv("SRC_REPOSITORY", "example/reprolens")


def test_sourcegraph_stream_success_is_authenticated_and_repository_scoped(monkeypatch):
    _configure_sourcegraph(monkeypatch)
    requests = []

    def mock_urlopen(request, timeout):
        requests.append((request, timeout))
        return _MockSourcegraphResponse(
            'event: matches\n'
            'data: [{"type":"content","path":"reprolens/orchestrator.py",'
            '"repository":"github.com/example/reprolens",'
            '"lineMatches":[{"line":"SourcegraphService"}]}]\n\n'
            'event: done\ndata: {}\n\n'
        )

    monkeypatch.setattr(
        "reprolens.services.sourcegraph_service.urllib.request.urlopen",
        mock_urlopen,
    )
    service = SourcegraphService(endpoint="https://sourcegraph.example")

    results = service.search("SourcegraphService", limit=2)

    request, timeout = requests[0]
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(request.full_url).query))
    assert query["q"] == "repo:example/reprolens SourcegraphService timeout:15s count:2"
    assert query["v"] == "V3"
    assert query["display"] == "2"
    assert request.get_header("Accept") == "text/event-stream"
    assert request.get_header("Authorization") == "token test-token"
    assert timeout == 25
    assert results[0].path == "reprolens/orchestrator.py"
    assert results[0].preview == "SourcegraphService"
    assert service.status == "success_with_results"


def test_sourcegraph_stream_empty_results_are_reported(monkeypatch):
    _configure_sourcegraph(monkeypatch)
    monkeypatch.setattr(
        "reprolens.services.sourcegraph_service.urllib.request.urlopen",
        lambda request, timeout: _MockSourcegraphResponse(
            "event: progress\ndata: {\"done\":true}\n\n"
            "event: done\ndata: {}\n\n"
        ),
    )
    service = SourcegraphService()

    assert service.search("no-match") == []
    assert service.status == "success_empty"


def test_sourcegraph_stream_authentication_failure_is_sanitized(monkeypatch):
    _configure_sourcegraph(monkeypatch)

    def reject_request(request, timeout):
        raise urllib.error.HTTPError(
            request.full_url,
            401,
            "authorization rejected: test-token",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr(
        "reprolens.services.sourcegraph_service.urllib.request.urlopen",
        reject_request,
    )
    service = SourcegraphService()

    assert service.search("query") == []
    assert service.status == "failed"
    assert "test-token" not in str(service.status)


def test_sourcegraph_stream_timeout_is_reported_without_exception_details(
    monkeypatch,
):
    _configure_sourcegraph(monkeypatch)
    monkeypatch.setattr(
        "reprolens.services.sourcegraph_service.urllib.request.urlopen",
        lambda request, timeout: (_ for _ in ()).throw(TimeoutError("secret")),
    )
    service = SourcegraphService()

    assert service.search("query") == []
    assert service.status == "failed"
    assert "secret" not in str(service.status)


def test_sourcegraph_stream_unavailable_api_is_reported(monkeypatch):
    _configure_sourcegraph(monkeypatch)
    monkeypatch.setattr(
        "reprolens.services.sourcegraph_service.urllib.request.urlopen",
        lambda request, timeout: (_ for _ in ()).throw(
            OSError("private endpoint details")
        ),
    )
    service = SourcegraphService()

    assert service.search("query") == []
    assert service.status == "unavailable"
    assert "private endpoint" not in str(service.status)


def test_sourcegraph_without_credentials_is_unavailable(monkeypatch):
    monkeypatch.delenv("SRC_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("SRC_REPOSITORY", raising=False)
    service = SourcegraphService()

    assert service.search("query") == []
    assert service.status == "unavailable"
