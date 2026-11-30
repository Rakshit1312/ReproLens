from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".nox",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        "env",
        "site-packages",
        "build",
        "dist",
        "out",
        "target",
        ".next",
        "coverage",
    }
)
IGNORED_FILES = frozenset({"reprolens-report.json"})

# Directories that contain test/fixture code and should be excluded from
# production retrieval by default.  Pass include_tests=True to
# build_repository_retriever() to override this in research/diagnostic modes.
TEST_DIRECTORIES = frozenset(
    {
        "tests",
        "test",
        "__tests__",
        "spec",
        "specs",
        "fixtures",
        "fixture",
        "mocks",
        "mock",
        "stubs",
        "stub",
        "fakes",
        "fake",
        "e2e",
        "__mocks__",
        "__fixtures__",
        "testdata",
    }
)

# Filename prefixes/suffixes that identify test or generated artefact files
# even when they live outside a recognised test directory.
_TEST_FILENAME_RE = re.compile(
    r"^(test_|conftest|fixture|mock_|stub_|fake_|generated_|\.#)",
    re.IGNORECASE,
)
# Test-runner naming conventions placed next to production code, e.g.
# ``extractor_test.py``, ``runtimeComparison.test.js``, ``App.spec.tsx``.
# Limited to code extensions so documents such as ``EXTRACTION_SPEC.md``
# are not mistaken for tests.
_TEST_SUFFIX_RE = re.compile(
    r"(?:_test|\.test|\.spec)\.(?:py|js|jsx|ts|tsx|mjs|cjs|go|rs|java|rb)$",
    re.IGNORECASE,
)

# Authoritative configuration files whose names carry no indexed extension.
# Indexed by exact name only (``.env`` and similar files are never indexed).
_INDEXED_FILENAMES = frozenset(
    {
        "Dockerfile",
        ".nvmrc",
        ".node-version",
        ".python-version",
        ".ruby-version",
        ".tool-versions",
        "setup.cfg",
        "Pipfile",
    }
)


def _is_test_path(relative_path: Path) -> bool:
    """True for files in test directories or with test-runner file names."""
    if any(part.lower() in TEST_DIRECTORIES for part in relative_path.parts[:-1]):
        return True
    name = relative_path.name
    return bool(_TEST_FILENAME_RE.match(name) or _TEST_SUFFIX_RE.search(name))


def _posix(source: str) -> str:
    """Repository-relative path with forward slashes on every platform."""
    return source.replace("\\", "/")

# ── Source-authority weights ──────────────────────────────────────────────────
# Applied as a multiplier to IDF/cosine scores before ranking so that
# authoritative configuration files surface above generic source code and
# documentation even when their token overlap is lower.

# Active project configuration files (highest priority)
_CONFIG_FILENAMES = frozenset(
    {
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "package.json",
        "package-lock.json",
        "composer.json",
        "Cargo.toml",
        "go.mod",
        "pom.xml",
        "build.gradle",
        "build.gradle.kts",
        "Makefile",
        "CMakeLists.txt",
        "Dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "compose.yaml",
        "compose.yml",
        ".nvmrc",
        ".node-version",
        ".python-version",
        ".ruby-version",
        ".tool-versions",
        "requirements.txt",
        "requirements-dev.txt",
        "Pipfile",
        "Pipfile.lock",
        "poetry.lock",
        "uv.lock",
    }
)

# GitHub Actions and other CI workflow directories
_CI_WORKFLOW_DIRS = frozenset({".github", ".gitlab", ".circleci", ".travis"})

# Lower-cased version for case-insensitive filename matching.
_CONFIG_FILENAMES_LOWER = frozenset(n.lower() for n in _CONFIG_FILENAMES)


def _authority_weight(source: str) -> float:
    """Return a multiplier (>= 1.0) based on source-file authority tier.

    Tier 1 (3.0): Active project-configuration files whose values directly
                  drive build behaviour.
    Tier 2 (2.5): CI workflow definitions.
    Tier 3 (1.5): Other configuration-extension files outside test directories.
    Tier 4 (1.0): Everything else (production source, documentation, etc.).

    Weights are intentionally modest to let token relevance still matter;
    they break ties and correct systematic under-ranking of terse config files.
    """
    p = Path(source)
    if p.name.lower() in _CONFIG_FILENAMES_LOWER:
        return 3.0
    parts = {part.lower() for part in p.parts}
    if parts & _CI_WORKFLOW_DIRS:
        return 2.5
    if p.suffix.lower() in {".toml", ".yml", ".yaml", ".cfg", ".ini", ".env"}:
        return 1.5
    if p.suffix.lower() in {".md", ".txt", ".rst", ".adoc"}:
        # Documentation files provide context but are not authoritative sources
        # for active environment configuration; apply a mild penalty so config
        # files surface above documentation with equivalent token overlap.
        return 0.6
    return 1.0


def classify_source(source: str) -> str:
    """Classify a retrieved source for provenance metadata.

    Returns one of ``configuration``, ``ci_workflow``, ``test``,
    ``documentation`` or ``source``. Classification is descriptive: retrieved
    context of any type is supporting material and never replaces the
    structured fingerprint evidence extracted by ReproLens.
    """
    p = Path(_posix(source))
    parts = [part.lower() for part in p.parts]
    if _is_test_path(p):
        return "test"
    if p.name.lower() in _CONFIG_FILENAMES_LOWER:
        return "configuration"
    if set(parts[:-1]) & _CI_WORKFLOW_DIRS and p.suffix.lower() in {".yml", ".yaml"}:
        return "ci_workflow"
    if p.suffix.lower() in {".md", ".rst", ".adoc", ".txt"} or "docs" in parts[:-1]:
        return "documentation"
    return "source"


@dataclass
class Chunk:
    chunk_id: str
    source: str
    text: str


def _context(chunk: Chunk, score: float, rank_score: float, method: str) -> dict[str, Any]:
    """Retrieved context with provenance metadata.

    ``source`` and ``score`` keep their existing meaning (OS-native relative
    path; unweighted relevance). ``rank_score`` is the authority-weighted value
    actually used for ordering.
    """
    return {
        "source": chunk.source,
        "text": chunk.text,
        "score": round(score, 4),
        "path": _posix(chunk.source),
        "source_type": classify_source(chunk.source),
        "retrieval_method": method,
        "rank_score": round(rank_score, 4),
        "evidence_role": "retrieved_context",
    }


class LocalRetriever:
    """Deterministic lexical retriever used as the offline baseline.

    It is deliberately simple: this is the retrieval baseline, not the final
    claim of semantic retrieval quality. A LangChain adapter can replace it
    when the course environment has LangChain/vector-store dependencies.
    """

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.status = "lexical"
        self.df: dict[str, int] = {}
        self.tokens: list[set[str]] = []
        for chunk in chunks:
            # The file path is part of a chunk's identity: questions name
            # files ("pyproject.toml", "GitHub workflows") whose contents do
            # not repeat their own names.
            toks = self._tokens(chunk.text) | self._tokens(chunk.source)
            self.tokens.append(toks)
            for t in toks:
                self.df[t] = self.df.get(t, 0) + 1

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[A-Za-z0-9]{2,}", text.lower()))

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        q = self._tokens(query)
        scored = []
        n = max(len(self.chunks), 1)
        for chunk, toks in zip(self.chunks, self.tokens):
            overlap = q & toks
            if not overlap:
                raw_score = 0.0
            else:
                raw_score = sum(math.log((n + 1) / max(self.df[t], 1)) for t in overlap) / max(len(q), 1)
            # Apply source-authority weight so config files surface above
            # equally-scoring source or documentation files.
            weighted = raw_score * _authority_weight(chunk.source)
            scored.append((weighted, raw_score, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        method = "lexical" if self.status == "lexical" else "lexical_fallback"
        return [_context(c, r, w, method) for w, r, c in scored[:k] if w > 0]


class _EmbeddingError(RuntimeError):
    pass


def _embedding_input(chunk: Chunk) -> str:
    """Text embedded for a chunk: its path header plus content.

    Mirrors the lexical index, which also tokenises the path.
    """
    return f"File: {_posix(chunk.source)}\n{chunk.text}"


class OllamaEmbeddingRetriever(LocalRetriever):
    """In-memory cosine-similarity retriever backed by Ollama embeddings."""

    _BATCH_SIZE = 32

    def __init__(
        self,
        chunks: list[Chunk],
        model: str,
        base_url: str,
        timeout: float,
    ):
        super().__init__(chunks)
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.status = "lexical_fallback"
        self.vectors: list[list[float]] = []

        try:
            for start in range(0, len(chunks), self._BATCH_SIZE):
                batch = chunks[start : start + self._BATCH_SIZE]
                batch_vectors = self._embed([_embedding_input(chunk) for chunk in batch])
                if self.vectors and len(batch_vectors[0]) != len(self.vectors[0]):
                    raise _EmbeddingError("inconsistent dimensions")
                self.vectors.extend(batch_vectors)
        except _EmbeddingError:
            self.vectors = []
            return

        self.status = "semantic"

    def _embed(self, texts: list[str]) -> list[list[float]]:
        try:
            request = urllib.request.Request(
                f"{self.base_url}/api/embed",
                data=json.dumps({"model": self.model, "input": texts}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError:
            raise _EmbeddingError("HTTP error") from None
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError):
            raise _EmbeddingError("provider unavailable") from None
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise _EmbeddingError("malformed response") from None
        except ValueError:
            raise _EmbeddingError("invalid endpoint") from None

        embeddings = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise _EmbeddingError("invalid response")

        vectors: list[list[float]] = []
        dimension = 0
        for embedding in embeddings:
            if not isinstance(embedding, list) or not embedding:
                raise _EmbeddingError("invalid response")
            if dimension and len(embedding) != dimension:
                raise _EmbeddingError("invalid response")
            dimension = len(embedding)
            if any(
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                for value in embedding
            ):
                raise _EmbeddingError("invalid response")
            vectors.append([float(value) for value in embedding])
        return vectors

    @staticmethod
    def _cosine(left: list[float], right: list[float]) -> float:
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if not left_norm or not right_norm:
            return 0.0
        return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)

    def retrieve(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if not self.chunks:
            return []
        if self.status != "semantic" or k <= 0 or not query.strip():
            return super().retrieve(query, k)
        try:
            query_vector = self._embed([query])[0]
        except _EmbeddingError:
            self.status = "lexical_fallback"
            return super().retrieve(query, k)

        if len(query_vector) != len(self.vectors[0]):
            self.status = "lexical_fallback"
            return super().retrieve(query, k)
        scored = [
            (self._cosine(query_vector, vector) * _authority_weight(chunk.source),
             self._cosine(query_vector, vector),
             chunk)
            for chunk, vector in zip(self.chunks, self.vectors)
        ]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            _context(chunk, raw, weighted, "semantic")
            for weighted, raw, chunk in scored[:k]
        ]


def build_repository_retriever(repo: str | Path, max_file_bytes: int = 200_000, include_tests: bool = False) -> LocalRetriever:
    """Build a retriever over the repository's source files.

    Parameters
    ----------
    repo:
        Root of the repository to index.
    max_file_bytes:
        Files larger than this limit are skipped (default 200 KB).
    include_tests:
        When True, test and fixture directories/files are included in the
        index.  The default (False) excludes them so that test fixtures and
        hardcoded example values cannot contaminate production diagnostic
        retrieval.  Pass True in research or diagnostic override modes.
    """
    root = Path(repo)
    chunks: list[Chunk] = []
    extensions = {".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".go", ".rs", ".md", ".json", ".toml", ".yml", ".yaml", ".xml", ".gradle", ".txt"}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions and path.name not in _INDEXED_FILENAMES:
            continue
        relative_path = path.relative_to(root)
        if path.name.lower() in IGNORED_FILES:
            continue
        # Always-excluded build/cache/vendor directories, including generated
        # packaging metadata (``*.egg-info``).
        if any(
            part.lower() in IGNORED_DIRECTORIES or part.lower().endswith(".egg-info")
            for part in relative_path.parts[:-1]
        ):
            continue
        # Test/fixture directories and test-runner file names — excluded by
        # default, overridable. Applies to the single chunk list shared by the
        # lexical and semantic retrievers.
        if not include_tests and _is_test_path(relative_path):
            continue
        try:
            if path.stat().st_size > max_file_bytes:
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        lines = text.splitlines()
        # Small deterministic chunks: 80 lines with 10-line overlap.
        for start in range(0, len(lines), 70):
            block = "\n".join(lines[start:start + 80]).strip()
            if not block:
                continue
            cid = hashlib.sha1(f"{relative_path}:{start}".encode()).hexdigest()[:12]
            chunks.append(Chunk(cid, str(relative_path), block))
    model = os.getenv("REPROLENS_EMBEDDING_MODEL")
    if not model:
        return LocalRetriever(chunks)

    base_url = (
        os.getenv("REPROLENS_EMBEDDING_BASE_URL")
        or os.getenv("OLLAMA_URL", "http://localhost:11434")
    )
    try:
        timeout = float(os.getenv("REPROLENS_EMBEDDING_TIMEOUT", "60"))
    except ValueError:
        retriever = LocalRetriever(chunks)
        retriever.status = "lexical_fallback"
        return retriever
    if not math.isfinite(timeout) or timeout <= 0:
        retriever = LocalRetriever(chunks)
        retriever.status = "lexical_fallback"
        return retriever

    return OllamaEmbeddingRetriever(chunks, model, base_url, timeout)


def langchain_status() -> dict[str, Any]:
    try:
        import langchain  # type: ignore
        return {"available": True, "version": getattr(langchain, "__version__", "unknown")}
    except ImportError:
        return {"available": False, "version": None}
