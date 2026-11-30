"""Phase 2 regression tests: retrieval filtering, ranking and provenance.

Semantic retrieval is exercised with a deterministic mocked embedding
endpoint; no live Ollama service is required.
"""
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reprolens.services.rag_service import (
    build_repository_retriever,
    classify_source,
)

REFERENCE_QUERY = (
    "Does the Python requirement declared in pyproject.toml match the Python "
    "version configured in GitHub Actions?"
)

WORKFLOW = """\
jobs:
  test:
    runs-on: ubuntu-22.04
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: '3.11'
"""

# Test code that repeats the query's vocabulary many times, mimicking the
# grounding tests that contaminated retrieval before filtering.
NOISY_TEST = (
    "# Python requirement declared pyproject.toml match Python version GitHub "
    "Actions configured workflow ci.yml os_match: 0\n"
) * 20


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _contaminated_repo(root: Path) -> None:
    _write(root, "pyproject.toml", '[project]\nname = "demo"\nrequires-python = ">=3.11"\n')
    _write(root, ".github/workflows/ci.yml", WORKFLOW)
    _write(root, "tests/test_grounding.py", NOISY_TEST)
    _write(root, "tests/fixtures/.github/workflows/ci.yml", WORKFLOW.replace("3.11", "3.9"))
    _write(root, "tests/conftest.py", NOISY_TEST)
    _write(root, "src/extractor_test.py", NOISY_TEST)
    _write(root, "frontend/src/runtime.test.js", "// " + NOISY_TEST)
    _write(root, "frontend/src/runtime.spec.ts", "// " + NOISY_TEST)
    _write(root, "src/__mocks__/compat.json", '{"os_match": 0, "python": "3.9"}')
    _write(root, "src/mock_compat.py", NOISY_TEST)
    _write(root, "src/app.py", "def main():\n    return 'python version check'\n")


def _paths(results) -> list[str]:
    return [r["path"] for r in results]


@pytest.fixture(autouse=True)
def _no_embeddings(monkeypatch):
    monkeypatch.delenv("REPROLENS_EMBEDDING_MODEL", raising=False)


# 1-2. Test directories and test-oriented file names are excluded ────────────


def test_test_directories_and_filenames_are_excluded_from_corpus(tmp_path):
    _contaminated_repo(tmp_path)
    indexed = {c.source.replace("\\", "/") for c in build_repository_retriever(tmp_path).chunks}
    assert indexed == {"pyproject.toml", ".github/workflows/ci.yml", "src/app.py"}


@pytest.mark.parametrize(
    "relative",
    [
        "tests/a.py", "test/a.py", "__tests__/a.js", "spec/a.py", "specs/a.js",
        "fixtures/a.json", "src/__fixtures__/a.json", "src/__mocks__/a.js",
        "pkg/testdata/a.yml", "src/test_a.py", "src/a_test.py", "src/a_test.go",
        "web/a.test.js", "web/a.test.tsx", "web/a.spec.ts", "conftest.py",
        "src/mock_client.py", "src/fixture_data.json",
    ],
)
def test_test_oriented_paths_are_filtered(tmp_path, relative):
    _write(tmp_path, relative, "python version")
    _write(tmp_path, "src/app.py", "python version")
    sources = {c.source.replace("\\", "/") for c in build_repository_retriever(tmp_path).chunks}
    assert relative not in sources
    assert "src/app.py" in sources


def test_include_tests_override_still_indexes_test_files(tmp_path):
    _contaminated_repo(tmp_path)
    retriever = build_repository_retriever(tmp_path, include_tests=True)
    sources = {c.source.replace("\\", "/") for c in retriever.chunks}
    assert "tests/test_grounding.py" in sources
    results = retriever.retrieve(REFERENCE_QUERY, k=20)
    by_path = {r["path"]: r for r in results}
    assert by_path["tests/test_grounding.py"]["source_type"] == "test"


# 3. Legitimate sources remain indexed ─────────────────────────────────────────


@pytest.mark.parametrize(
    "relative",
    [
        "examples/basic.py", "examples/ci.yml", "data/evaluation/questions.json",
        "docs/EXTRACTION_SPEC.md", "docs/testing.md", "README.md",
        "src/example_loader.py", "src/testing_utils.py", "src/attestation.py",
        "src/latest.py", "src/specification.py", "Dockerfile", ".python-version",
        ".nvmrc", ".node-version", "setup.cfg", "requirements.txt",
        "package.json", ".github/workflows/release.yaml",
    ],
)
def test_legitimate_sources_remain_indexed(tmp_path, relative):
    _write(tmp_path, relative, "python version 3.11\n")
    sources = {c.source.replace("\\", "/") for c in build_repository_retriever(tmp_path).chunks}
    assert relative in sources


def test_env_files_and_egg_info_are_not_indexed(tmp_path):
    _write(tmp_path, ".env", "SECRET=python")
    _write(tmp_path, "demo.egg-info/requires.txt", "python")
    _write(tmp_path, "src/app.py", "python")
    sources = {c.source.replace("\\", "/") for c in build_repository_retriever(tmp_path).chunks}
    assert sources == {"src/app.py"}


# 4 & 6. Lexical ranking prefers real configuration; fixtures do not leak ─────


def test_lexical_reference_query_ranks_configuration_first(tmp_path):
    _contaminated_repo(tmp_path)
    results = build_repository_retriever(tmp_path).retrieve(REFERENCE_QUERY, k=5)
    # Both authoritative sources lead; their relative order is query-dependent.
    assert set(_paths(results)[:2]) == {"pyproject.toml", ".github/workflows/ci.yml"}
    assert all(r["source_type"] != "test" for r in results)
    assert not any("fixtures" in p or "test" in Path(p).name for p in _paths(results))


def test_named_config_file_is_found_by_path_even_without_name_in_content(tmp_path):
    # The content never says "pyproject" or "toml"; only the path does.
    _write(tmp_path, "pyproject.toml", '[project]\nrequires-python = ">=3.11"\n')
    _write(tmp_path, "src/notes.py", "# requirement declared match configured\n" * 5)
    results = build_repository_retriever(tmp_path).retrieve("pyproject.toml requirement", k=2)
    assert results[0]["path"] == "pyproject.toml"


def test_real_repository_reference_query_retrieves_configuration():
    """End-to-end on this repository (coupled to its current config files)."""
    root = Path(__file__).resolve().parents[1]
    results = build_repository_retriever(root).retrieve(REFERENCE_QUERY, k=5)
    paths = _paths(results)
    # Both configuration sources the question is about must rank highly. Their
    # order is not significant: the CI workflow (which declares the CI Python
    # version) legitimately shares many terms with the question.
    assert "pyproject.toml" in paths[:3]
    assert any(p.startswith(".github/workflows/") for p in paths[:3])
    assert all(r["source_type"] != "test" for r in results)
    assert not any(p.startswith("tests/") for p in paths)


# 5. Semantic retrieval uses the same corpus and filtering ────────────────────


def _mock_embeddings(monkeypatch, calls):
    """Deterministic 3-d embeddings keyed on simple vocabulary."""

    def vector(text):
        lower = text.lower()
        return [
            float("pyproject" in lower or "requires-python" in lower),
            float("workflow" in lower or "setup-python" in lower),
            float("os_match" in lower) + 0.01,
        ]

    def urlopen(request, timeout):
        payload = json.loads(request.data)
        calls.append(payload["input"])
        return io.BytesIO(
            json.dumps({"embeddings": [vector(t) for t in payload["input"]]}).encode()
        )

    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "mock-embed")
    monkeypatch.setenv("REPROLENS_EMBEDDING_BASE_URL", "http://embed.local")
    monkeypatch.setattr("reprolens.services.rag_service.urllib.request.urlopen", urlopen)


def test_semantic_retrieval_uses_same_filtered_corpus(tmp_path, monkeypatch):
    _contaminated_repo(tmp_path)
    lexical_sources = {c.source for c in build_repository_retriever(tmp_path).chunks}

    calls = []
    _mock_embeddings(monkeypatch, calls)
    retriever = build_repository_retriever(tmp_path)

    assert retriever.status == "semantic"
    assert {c.source for c in retriever.chunks} == lexical_sources
    embedded = [text for batch in calls for text in batch]
    assert all(text.startswith("File: ") for text in embedded)
    assert not any("tests/" in text.splitlines()[0] for text in embedded)
    assert not any(".test." in text.splitlines()[0] for text in embedded)


def test_semantic_results_prefer_configuration_and_carry_provenance(tmp_path, monkeypatch):
    _contaminated_repo(tmp_path)
    _mock_embeddings(monkeypatch, [])
    results = build_repository_retriever(tmp_path).retrieve("pyproject requires-python", k=3)

    assert results[0]["path"] == "pyproject.toml"
    assert results[0]["retrieval_method"] == "semantic"
    assert results[0]["source_type"] == "configuration"
    assert all(r["source_type"] != "test" for r in results)


# 7. Retrieval without any authoritative configuration ────────────────────────


def test_retrieval_works_without_configuration_files(tmp_path):
    _write(tmp_path, "src/app.py", "def python_version():\n    return 'python 3.11'\n")
    _write(tmp_path, "README.md", "Explains which python version is supported.\n")
    results = build_repository_retriever(tmp_path).retrieve(REFERENCE_QUERY, k=5)
    assert {r["path"] for r in results} == {"src/app.py", "README.md"}
    assert {r["source_type"] for r in results} == {"source", "documentation"}


def test_empty_repository_returns_no_context(tmp_path):
    assert build_repository_retriever(tmp_path).retrieve(REFERENCE_QUERY, k=5) == []


# 8. Lexical fallback when Ollama is unavailable ──────────────────────────────


def test_lexical_fallback_when_embedding_service_unavailable(tmp_path, monkeypatch):
    _contaminated_repo(tmp_path)
    monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "mock-embed")

    def offline(request, timeout):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("reprolens.services.rag_service.urllib.request.urlopen", offline)
    retriever = build_repository_retriever(tmp_path)
    results = retriever.retrieve(REFERENCE_QUERY, k=3)

    assert retriever.status == "lexical_fallback"
    assert set(_paths(results)[:2]) == {"pyproject.toml", ".github/workflows/ci.yml"}
    assert {r["retrieval_method"] for r in results} == {"lexical_fallback"}


# Provenance metadata ─────────────────────────────────────────────────────────


def test_contexts_carry_provenance_metadata(tmp_path):
    _contaminated_repo(tmp_path)
    results = build_repository_retriever(tmp_path).retrieve(REFERENCE_QUERY, k=3)
    for result in results:
        assert set(result) >= {
            "source", "text", "score", "path", "source_type",
            "retrieval_method", "rank_score", "evidence_role",
        }
        assert "\\" not in result["path"]
        assert result["path"] == result["source"].replace("\\", "/")
        assert result["retrieval_method"] == "lexical"
        assert result["evidence_role"] == "retrieved_context"
    # Results are ordered by rank_score; score stays the unweighted relevance.
    ranks = [r["rank_score"] for r in results]
    assert ranks == sorted(ranks, reverse=True)
    assert results[0]["rank_score"] > results[0]["score"]  # config tier applied


@pytest.mark.parametrize(
    "source, expected",
    [
        ("pyproject.toml", "configuration"),
        ("frontend/package.json", "configuration"),
        ("Dockerfile", "configuration"),
        (".python-version", "configuration"),
        ("requirements.txt", "configuration"),
        (".github/workflows/ci.yml", "ci_workflow"),
        (".github\\workflows\\ci.yaml", "ci_workflow"),
        (".github/ISSUE_TEMPLATE/bug.md", "documentation"),
        ("docs/EXTRACTION_SPEC.md", "documentation"),
        ("README.md", "documentation"),
        ("tests/fixtures/.github/workflows/ci.yml", "test"),
        ("src/app.test.js", "test"),
        ("reprolens/extractor.py", "source"),
        ("examples/ci.yml", "source"),
    ],
)
def test_classify_source(source, expected):
    assert classify_source(source) == expected
