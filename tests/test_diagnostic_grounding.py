"""
Regression tests for diagnostic grounding improvements.

Covers all eight scenarios from the investigation:
  1. Test files do not dominate normal configuration retrieval.
  2. Fixture paths cannot become active fingerprint citations.
  3. null compatibility features cannot be reported as 0.
  4. Runtime observations, declarations and requirements stay distinct.
  5. Computed version-requirement results are explicitly surfaced.
  6. Unsupported citations and contradictory feature claims are rejected.
  7. A specific compatibility question receives a direct answer preamble.
  8. Existing lexical fallback and semantic retrieval continue to work.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from reprolens.services.rag_service import (
    TEST_DIRECTORIES,
    _TEST_FILENAME_RE,
    _authority_weight,
    build_repository_retriever,
)
from reprolens.services.llm_service import grounded_prompt
from reprolens.services.evidence_validator import (
    ValidationResult,
    validate_explanation,
)
import json as _json_mod


def _authoritative(prompt: str) -> dict:
    """Parse the authoritative-evidence JSON block out of a prompt."""
    header = "A. AUTHORITATIVE STRUCTURED EVIDENCE (JSON):\n"
    start = prompt.index(header) + len(header)
    end = prompt.index("\n\nB. RETRIEVED REPOSITORY CONTEXT")
    return _json_mod.loads(prompt[start:end])


def _checks(prompt: str) -> dict:
    return {c["feature"]: c for c in _authoritative(prompt)["compatibility_checks"]}


ANSWER_FIRST = "Answer: answer the QUESTION itself directly"
NO_PREDICTION = "Do not mention the prediction class or risk score"



# ── Shared fixtures ───────────────────────────────────────────────────────────

def _make_repo_with_test_and_config(tmp_path: Path) -> Path:
    """Create a minimal repo that has a pyproject.toml and a tests/ directory."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "example"\nrequires-python = ">=3.11"\n',
        encoding="utf-8",
    )
    wf = tmp_path / ".github" / "workflows"
    wf.mkdir(parents=True)
    (wf / "reprolens.yml").write_text(
        "jobs:\n  build:\n    runs-on: ubuntu-22.04\n    steps:\n"
        "      - uses: actions/setup-python@v5\n"
        "        with:\n          python-version: '3.11'\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    # This fixture embeds os_match = 0 and a ci.yml path — the exact fixture
    # that caused the observed failures in the live diagnostic test.
    (tests_dir / "test_llm_service.py").write_text(
        '"""os_match 0 ci_runner python version requirements pyproject ci"""\n'
        'CI_FP = {"source": ".github/workflows/ci.yml:setup-python",\n'
        '         "value": "3.11"}\n'
        'FEAT = {"os_match": 0, "python_version_match": None}\n' * 10,
        encoding="utf-8",
    )
    return tmp_path


def _stub_compatibility(*, os_match=None, req_violation=0) -> dict:
    return {
        "features": {
            "os_match": os_match,
            "python_requirement_violation": req_violation,
            "python_declaration_version_match": 1,
            "environment_comparison_count": 2,
            "environment_difference_count": 0,
        },
        "statuses": {
            "runtime": "compatible",
            "dependencies": "unknown",
            "os": "unknown",
            "configuration": "unknown",
            "resources": "unknown",
        },
        "compatibility": {"candidates": [], "candidate_count": 0, "note": ""},
    }


def _stub_prediction() -> dict:
    return {
        "prediction": 0,
        "risk_score": 0.2,
        "threshold": 0.5,
        "model": "logistic_regression",
        "status": "prototype_benchmark_model",
        "features": {},
        "unknown_input_features": [],
        "unknown_input_projection": "legacy_v1_defaults",
        "warning": "Not calibrated.",
    }


def _dev_fp(requires_python: str = ">=3.11") -> dict:
    return {
        "schema_version": "1.1",
        "source": {"type": "repository"},
        "runtimes": {},
        "runtime_declarations": {},
        "requirements": {
            "python": {
                "value": requires_python,
                "evidence": [
                    {
                        "source": "pyproject.toml:project.requires-python",
                        "confidence": "high",
                    }
                ],
            }
        },
        "platform": {},
        "package_managers": {},
        "build_tools": {},
    }


def _ci_fp(python_version: str = "3.11") -> dict:
    return {
        "schema_version": "1.1",
        "source": {"type": "ci"},
        "runtimes": {},
        "runtime_declarations": {
            "python": {
                "value": python_version,
                "evidence": [
                    {
                        "source": ".github/workflows/reprolens.yml:setup-python",
                        "confidence": "high",
                    }
                ],
            }
        },
        "requirements": {},
        "platform": {},
        "package_managers": {},
        "build_tools": {},
    }


# ── Scenario 1: test files do not dominate retrieval ─────────────────────────

class TestTestFilesExcludedFromRetrieval:

    def test_tests_directory_excluded_by_default(self, tmp_path):
        repo = _make_repo_with_test_and_config(tmp_path)
        retriever = build_repository_retriever(repo)
        results = retriever.retrieve(
            "python version requirements pyproject ci os_match", k=10
        )
        sources = [r["source"] for r in results]
        for s in sources:
            assert "tests" not in Path(s).parts, (
                f"Test file appeared in retrieval results: {s}"
            )

    def test_pyproject_toml_retrieved_when_test_files_excluded(self, tmp_path):
        repo = _make_repo_with_test_and_config(tmp_path)
        retriever = build_repository_retriever(repo)
        results = retriever.retrieve(
            "python version requirements pyproject", k=5
        )
        sources = [r["source"] for r in results]
        assert any("pyproject.toml" in s for s in sources), (
            f"pyproject.toml not retrieved; got: {sources}"
        )

    def test_include_tests_flag_re_enables_test_files(self, tmp_path):
        repo = _make_repo_with_test_and_config(tmp_path)
        retriever = build_repository_retriever(repo, include_tests=True)
        results = retriever.retrieve(
            "python version requirements pyproject ci os_match", k=10
        )
        sources = [r["source"] for r in results]
        assert any("tests" in Path(s).parts for s in sources), (
            "include_tests=True should re-enable test files"
        )

    def test_test_filename_prefix_excluded_outside_tests_dir(self, tmp_path):
        # test_foo.py sitting in src/ should still be excluded by filename pattern.
        src = tmp_path / "src"
        src.mkdir()
        (src / "test_extractor.py").write_text(
            "python version requirements pyproject ci " * 20,
            encoding="utf-8",
        )
        (tmp_path / "extractor.py").write_text(
            "python version requirements pyproject ci",
            encoding="utf-8",
        )
        retriever = build_repository_retriever(tmp_path)
        results = retriever.retrieve("python version requirements pyproject ci", k=5)
        sources = [r["source"] for r in results]
        assert all("test_extractor" not in s for s in sources), (
            f"test_extractor.py appeared despite filename pattern exclusion: {sources}"
        )

    def test_test_directories_frozenset_contains_expected_names(self):
        for name in ("tests", "test", "__tests__", "fixtures", "mocks"):
            assert name in TEST_DIRECTORIES

    def test_filename_pattern_matches_test_prefixes(self):
        assert _TEST_FILENAME_RE.match("test_foo.py")
        assert _TEST_FILENAME_RE.match("conftest.py")
        assert _TEST_FILENAME_RE.match("fixture_data.json")
        assert not _TEST_FILENAME_RE.match("extractor.py")
        assert not _TEST_FILENAME_RE.match("pyproject.toml")


# ── Scenario 2: fixture paths cannot become fingerprint citations ─────────────

class TestFixturePathsDoNotPolluteLLMPrompt:

    def test_prompt_does_not_contain_fixture_ci_yml_path(self, tmp_path):
        """The hardcoded fixture path .github/workflows/ci.yml must not appear
        in the prompt unless it is a real file in the repository."""
        repo = _make_repo_with_test_and_config(tmp_path)
        retriever = build_repository_retriever(repo)  # tests/ excluded
        contexts = retriever.retrieve("python version requirements ci", k=5)

        prompt = grounded_prompt(
            "Does pyproject.toml match CI Python?",
            _stub_compatibility(),
            _stub_prediction(),
            contexts,
            _dev_fp(),
            _ci_fp(),
        )

        # ci.yml is a fixture path; the real file is reprolens.yml.
        assert ".github/workflows/ci.yml" not in prompt, (
            "Fixture path ci.yml must not appear in the prompt"
        )

    def test_real_workflow_path_appears_in_fingerprint_evidence_block(self):
        """The active fingerprint path reprolens.yml must appear in the prompt."""
        prompt = grounded_prompt(
            "Does pyproject.toml match CI Python?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "reprolens.yml" in prompt or "setup-python" in prompt


# ── Scenario 3: null features must not be reported as 0 ──────────────────────

class TestNullFeatureContradictions:

    def test_null_os_match_encoded_as_null_in_prompt(self):
        compat = _stub_compatibility(os_match=None)
        prompt = grounded_prompt(
            "Is the OS compatible?",
            compat,
            _stub_prediction(),
            [],
        )
        evidence = _authoritative(prompt)
        os_check = _checks(prompt)["os_match"]
        # Null serialises as null with an explicit unknown outcome ...
        assert os_check["value"] is None
        assert os_check["outcome"] == "unknown"
        # ... and is excluded from the known checks.
        assert "os_match" not in evidence["known_version_and_requirement_checks"]

    def test_validator_rejects_null_os_match_claimed_as_zero(self, tmp_path):
        result = validate_explanation(
            "The analysis shows os_match = 0 indicating a platform mismatch.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(os_match=None),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid
        assert any("os_match" in v for v in result.violations)

    def test_validator_accepts_grounded_explanation_without_os_claim(self, tmp_path):
        result = validate_explanation(
            "The requirement is met. The CI Python declaration is 3.11.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(os_match=None),
            contexts=[],
            repo_root=tmp_path,
        )
        assert result.valid, f"Unexpected violations: {result.violations}"

    def test_validator_accepts_non_null_feature_with_matching_claim(self, tmp_path):
        compat = _stub_compatibility(os_match=0)
        result = validate_explanation(
            "The os_match is 0 — OS environments differ.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=compat,
            contexts=[],
            repo_root=tmp_path,
        )
        # os_match = 0 in structured data, claim says 0: no contradiction.
        assert result.valid, f"Unexpected violations: {result.violations}"


# ── Scenario 4: runtimes vs declarations vs requirements stay distinct ─────────

class TestFingerprintSectionSemantics:

    def test_fingerprint_section_semantics_present_in_prompt(self):
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "fingerprint_section_semantics" in prompt

    def test_runtimes_section_described_as_observed_only(self):
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "Observed runtime values measured on the local machine only" in prompt

    def test_requirements_section_described_as_constraints(self):
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "project version constraints" in prompt.lower() or \
               "version constraints" in prompt.lower()

    def test_runtime_declarations_described_as_declared_not_measured(self):
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "runtime_declarations" in prompt
        # The semantics annotation must distinguish declaration from measurement.
        assert "intentions, not measurements" in prompt

    def test_dev_runtimes_section_is_empty_in_prompt(self):
        """For repository/CI fingerprints no runtime is observed."""
        prompt = grounded_prompt(
            "Does pyproject.toml match CI?",
            _stub_compatibility(),
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        evidence = _authoritative(prompt)
        assert evidence["observed_runtimes_recorded"] is False
        assert not [
            f for f in evidence["citable_fingerprint_evidence"]
            if f["section"] == "runtimes"
        ]
        assert "When observed_runtimes_recorded is false" in prompt

# ── Scenario 5: computed version-requirement results surfaced ─────────────────

class TestComputedRequirementSurfaced:

    def test_requirement_violation_zero_in_known_checks(self):
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "Does pyproject.toml match CI Python?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert '"python_requirement_violation": 0' in prompt

    def test_direct_answer_evidence_block_present_for_compat_question(self):
        """Phase 3: the relevant check is supplied with an explicit outcome."""
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "Does the Python requirement declared in pyproject.toml match CI?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        check = _checks(prompt)["python_requirement_violation"]
        assert check["outcome"] == "passed"
        assert ANSWER_FIRST in prompt

    def test_direct_answer_evidence_block_absent_for_non_compat_question(self):
        compat = _stub_compatibility()
        prompt = grounded_prompt(
            "What is the git branch?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert "DIRECT ANSWER EVIDENCE" not in prompt

    def test_requirement_met_label_in_direct_answer_block(self):
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        check = _checks(prompt)["python_requirement_violation"]
        assert check["outcome"] == "passed"
        assert "satisfies the project requirement" in check["meaning"]

    def test_requirement_violated_label_in_direct_answer_block(self):
        compat = _stub_compatibility(req_violation=1)
        compat["features"]["python_requirement_violation"] = 1
        prompt = grounded_prompt(
            "Does the Python requirement match CI?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp("3.9"),
        )
        check = _checks(prompt)["python_requirement_violation"]
        assert check["outcome"] == "failed"
        assert check["meaning"].startswith("At least one recorded CI python declaration")

# ── Scenario 6: unsupported citations and contradictory claims rejected ────────

class TestValidatorRejectsUnsupportedClaims:

    def test_hallucinated_path_flagged(self, tmp_path):
        result = validate_explanation(
            "The file .github/workflows/ci.yml:setup-python shows Python 3.11.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid
        assert any("ci.yml" in v for v in result.violations)

    def test_valid_fingerprint_path_not_flagged(self, tmp_path):
        result = validate_explanation(
            "The file .github/workflows/reprolens.yml:setup-python shows Python 3.11.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(),
            contexts=[],
            repo_root=tmp_path,
        )
        # reprolens.yml:setup-python IS in the ci fingerprint evidence.
        assert result.valid, f"Unexpected violations: {result.violations}"

    def test_path_in_retrieved_context_not_flagged(self, tmp_path):
        (tmp_path / "README.md").write_text("Python 3.11 info", encoding="utf-8")
        contexts = [{"source": "README.md", "text": "Python 3.11 info", "score": 0.5}]
        result = validate_explanation(
            "According to README.md, the project targets Python 3.11.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(),
            contexts=contexts,
            repo_root=tmp_path,
        )
        assert result.valid, f"Unexpected violations: {result.violations}"

    def test_safe_fallback_contains_structured_status(self, tmp_path):
        result = validate_explanation(
            "os_match is 0 and the file .github/workflows/ci.yml proves mismatch.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(os_match=None, req_violation=0),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid
        assert "runtime" in result.safe_fallback.lower()
        assert "0" in result.safe_fallback  # req_violation=0 shown in fallback

    def test_empty_explanation_is_invalid(self, tmp_path):
        result = validate_explanation(
            "   ",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid

    def test_null_feature_one_flagged_too(self, tmp_path):
        """Claiming os_match = 1 is equally wrong when the feature is null."""
        result = validate_explanation(
            "The os_match is 1, so both environments use the same OS.",
            development_fingerprint=_dev_fp(),
            ci_fingerprint=_ci_fp(),
            compatibility=_stub_compatibility(os_match=None),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid
        assert any("os_match" in v for v in result.violations)


# ── Scenario 7: compatibility question receives direct answer preamble ─────────

class TestQuestionAwareExplanation:

    def test_compatibility_question_triggers_direct_answer_section(self):
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "Does the Python requirement declared in pyproject.toml match CI?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert ANSWER_FIRST in prompt
        assert NO_PREDICTION in prompt
        assert _checks(prompt)["python_requirement_violation"]["outcome"] == "passed"

    def test_non_compatibility_question_uses_verdict_first_format(self):
        """Phase 3: no question is forced into a prediction-verdict-first format."""
        compat = _stub_compatibility()
        prompt = grounded_prompt(
            "List all runtime declarations.",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert ANSWER_FIRST in prompt
        assert "Begin with this exact verdict sentence" not in prompt
        assert NO_PREDICTION in prompt

    def test_version_keyword_triggers_direct_answer(self):
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "What Python version does CI use?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert ANSWER_FIRST in prompt
        facts = _authoritative(prompt)["citable_fingerprint_evidence"]
        assert any(
            f["section"] == "runtime_declarations" and f["field"] == "python"
            for f in facts
        )

    def test_match_keyword_triggers_direct_answer(self):
        compat = _stub_compatibility(req_violation=0)
        prompt = grounded_prompt(
            "Do the runtime declarations match?",
            compat,
            _stub_prediction(),
            [],
            _dev_fp(),
            _ci_fp(),
        )
        assert ANSWER_FIRST in prompt

# ── Scenario 8: lexical fallback and semantic retrieval continue to work ───────

class TestRetrievalBackwardsCompatibility:

    def test_lexical_retrieval_still_works(self, tmp_path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        retriever = build_repository_retriever(tmp_path)
        assert retriever.status == "lexical"
        results = retriever.retrieve("python requires", k=3)
        assert results
        assert results[0]["source"] == "pyproject.toml"

    def test_lexical_retriever_returns_weighted_scores(self, tmp_path):
        """Config files must score higher than equally token-rich source files."""
        (tmp_path / "pyproject.toml").write_text(
            "[project]\nrequires-python = \">=3.11\"\n",
            encoding="utf-8",
        )
        (tmp_path / "extractor.py").write_text(
            "# python requires version\n" * 5,
            encoding="utf-8",
        )
        retriever = build_repository_retriever(tmp_path)
        results = retriever.retrieve("python requires version", k=5)
        sources = [r["source"] for r in results]
        # pyproject.toml must rank first because of authority weight 3.0.
        assert sources[0] == "pyproject.toml", (
            f"Expected pyproject.toml first; got {sources}"
        )

    def test_authority_weight_config_file(self):
        assert _authority_weight("pyproject.toml") == 3.0
        assert _authority_weight("requirements.txt") == 3.0
        assert _authority_weight("Dockerfile") == 3.0

    def test_authority_weight_ci_workflow(self):
        assert _authority_weight(".github/workflows/reprolens.yml") == 2.5

    def test_authority_weight_other_yaml(self):
        w = _authority_weight("some/path/config.yml")
        assert w == 1.5

    def test_authority_weight_python_source(self):
        assert _authority_weight("reprolens/extractor.py") == 1.0

    def test_semantic_retrieval_fallback_on_embedding_error(
        self, tmp_path, monkeypatch
    ):
        """OllamaEmbeddingRetriever must fall back to lexical when embedding fails."""
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embed")
        monkeypatch.setattr(
            "reprolens.services.rag_service.urllib.request.urlopen",
            lambda req, timeout: (_ for _ in ()).throw(
                __import__("urllib.error", fromlist=["URLError"]).URLError("offline")
            ),
        )
        retriever = build_repository_retriever(tmp_path)
        assert retriever.status == "lexical_fallback"
        results = retriever.retrieve("python requires", k=3)
        assert results  # lexical fallback still returns results

    def test_semantic_retrieval_applies_authority_weight(
        self, tmp_path, monkeypatch
    ):
        """Semantic retriever must multiply cosine score by authority weight."""
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        (tmp_path / "extractor.py").write_text(
            "# python requires version toolchain\n" * 5,
            encoding="utf-8",
        )
        monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embed")
        monkeypatch.setenv("REPROLENS_EMBEDDING_BASE_URL", "http://embed.local")
        monkeypatch.delenv("REPROLENS_EMBEDDING_TIMEOUT", raising=False)

        # Return identical embeddings for all texts so raw cosine = 1.0
        # for every chunk.  Authority weighting must then determine order.
        def _always_same(request, timeout):
            payload = json.loads(request.data)
            n = len(payload["input"])
            return io.BytesIO(
                json.dumps({"embeddings": [[1.0, 0.0]] * n}).encode()
            )

        monkeypatch.setattr(
            "reprolens.services.rag_service.urllib.request.urlopen",
            _always_same,
        )
        retriever = build_repository_retriever(tmp_path)
        assert retriever.status == "semantic"
        results = retriever.retrieve("python requires version", k=5)
        # With equal cosine similarity, authority weight (3.0 for pyproject.toml
        # vs 1.0 for extractor.py) must put pyproject.toml first.
        assert results[0]["source"] == "pyproject.toml", (
            f"Authority weighting failed in semantic retriever: {[r['source'] for r in results]}"
        )

    def test_existing_rag_embedding_test_still_passes(self, tmp_path, monkeypatch):
        """The original test_ollama_embeddings_rank test scenario still works."""
        (tmp_path / "network.md").write_text(
            "Transient connections recover after a retry.", encoding="utf-8"
        )
        (tmp_path / "runtime.md").write_text(
            "Pin the Python runtime version in CI.", encoding="utf-8"
        )
        monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-embeddings")
        monkeypatch.setenv("REPROLENS_EMBEDDING_BASE_URL", "http://embedding.local")
        monkeypatch.delenv("REPROLENS_EMBEDDING_TIMEOUT", raising=False)

        calls = []

        def mock_urlopen(request, timeout):
            payload = json.loads(request.data)
            calls.append(payload)
            if payload["input"] == ["network unavailable"]:
                return io.BytesIO(json.dumps({"embeddings": [[1.0, 0.0]]}).encode())
            return io.BytesIO(json.dumps({
                "embeddings": [
                    [1.0, 0.0] if "Transient connections" in text else [0.0, 1.0]
                    for text in payload["input"]
                ]
            }).encode())

        monkeypatch.setattr(
            "reprolens.services.rag_service.urllib.request.urlopen",
            mock_urlopen,
        )
        retriever = build_repository_retriever(tmp_path)
        results = retriever.retrieve("network unavailable", k=1)
        assert retriever.status == "semantic"
        assert results[0]["source"] == "network.md"


# ── Integration: orchestrator does not expose llm_validation=None when disabled ──

class TestOrchestratorLLMValidationField:

    def test_llm_validation_is_none_when_llm_disabled(self, tmp_path, monkeypatch):
        from reprolens import orchestrator
        from types import SimpleNamespace

        monkeypatch.setattr(orchestrator, "fingerprint_repository",
            lambda r: SimpleNamespace(to_dict=lambda: {"source": {"type": "repository"},
                "runtimes": {}, "runtime_declarations": {}, "requirements": {},
                "platform": {}, "package_managers": {}, "build_tools": {}}))
        monkeypatch.setattr(orchestrator, "fingerprint_ci",
            lambda r: SimpleNamespace(to_dict=lambda: {"source": {"type": "ci"},
                "runtimes": {}, "runtime_declarations": {}, "requirements": {},
                "platform": {}, "package_managers": {}, "build_tools": {}}))
        monkeypatch.setattr(orchestrator, "analyze_compatibility",
            lambda d, c: _stub_compatibility())
        monkeypatch.setattr(orchestrator, "predict_repository",
            lambda f: _stub_prediction())
        monkeypatch.setattr(orchestrator, "build_repository_retriever",
            lambda r: SimpleNamespace(
                status="lexical",
                retrieve=lambda q, k: [],
            ))

        result = orchestrator.analyze_repository(tmp_path, use_sourcegraph=False, use_llm=False)
        assert result["llm_validation"] is None
        assert result["llm_enabled"] is False

    def test_llm_validation_valid_flag_present_when_llm_enabled(
        self, tmp_path, monkeypatch
    ):
        from reprolens import orchestrator

        monkeypatch.setattr(orchestrator, "fingerprint_repository",
            lambda r: SimpleNamespace(to_dict=lambda: _dev_fp()))
        monkeypatch.setattr(orchestrator, "fingerprint_ci",
            lambda r: SimpleNamespace(to_dict=lambda: _ci_fp()))
        monkeypatch.setattr(orchestrator, "analyze_compatibility",
            lambda d, c: _stub_compatibility())
        monkeypatch.setattr(orchestrator, "predict_repository",
            lambda f: _stub_prediction())
        monkeypatch.setattr(orchestrator, "build_repository_retriever",
            lambda r: SimpleNamespace(
                status="lexical",
                retrieve=lambda q, k: [],
            ))

        class _MockLLM:
            provider = "openai-compatible"
            model = "mock"
            def generate(self, prompt):
                return "The requirement is met per pyproject.toml:project.requires-python."

        monkeypatch.setattr(orchestrator, "LLMService", _MockLLM)

        result = orchestrator.analyze_repository(
            tmp_path, use_sourcegraph=False, use_llm=True
        )
        assert result["llm_validation"] is not None
        assert "valid" in result["llm_validation"]
        assert isinstance(result["llm_validation"]["violations"], list)
