"""
Regression tests for the diagnostic grounding improvements.

Covers the eight scenarios from the investigation:

1. Test files do not dominate normal configuration retrieval.
2. Fixture paths cannot become active fingerprint citations.
3. null compatibility features cannot be reported as 0.
4. Runtime observations, runtime declarations and requirements are distinct.
5. Computed version-requirement results are explicitly surfaced.
6. Unsupported citations and contradictory feature claims are rejected.
7. A specific compatibility question receives a direct answer.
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
    build_repository_retriever,
    _authority_weight,
    _TEST_FILENAME_RE,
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

def _make_compat(features: dict, statuses: dict | None = None) -> dict:
    return {
        "features": features,
        "statuses": statuses or {
            "runtime": "unknown",
            "dependencies": "unknown",
            "os": "unknown",
            "configuration": "unknown",
            "resources": "unknown",
        },
        "compatibility": {"candidates": []},
    }


def _make_prediction(pred: int = 0, score: float = 0.2) -> dict:
    return {
        "prediction": pred,
        "risk_score": score,
        "threshold": 0.5,
        "model": "logistic_regression",
        "status": "prototype_benchmark_model",
        "warning": "Not calibrated.",
    }


_DEV_FP = {
    "source": {"type": "repository"},
    "runtimes": {},
    "runtime_declarations": {},
    "requirements": {
        "python": {
            "value": ">=3.11",
            "evidence": [
                {"source": "pyproject.toml:project.requires-python", "confidence": "high"}
            ],
        }
    },
    "platform": {},
    "package_managers": {},
    "build_tools": {},
}

_CI_FP = {
    "source": {"type": "ci"},
    "runtimes": {},
    "runtime_declarations": {
        "python": {
            "value": "3.11",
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

class TestTestFileExclusion:
    def test_test_directory_excluded_by_default(self, tmp_path: Path):
        """Files inside a 'tests/' directory must not appear in results."""
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        # Flood the test file with query tokens so it would win without exclusion.
        (tests_dir / "test_versions.py").write_text(
            "# python version requirements pyproject ci\n" * 30,
            encoding="utf-8",
        )

        retriever = build_repository_retriever(tmp_path)
        results = retriever.retrieve("python version requirements pyproject ci", k=5)

        sources = [r["source"] for r in results]
        assert all(
            "tests" not in Path(s).parts for s in sources
        ), f"Test file appeared in retrieval results: {sources}"
        assert any(
            "pyproject.toml" in s for s in sources
        ), f"pyproject.toml missing from results: {sources}"

    def test_test_file_included_when_override_set(self, tmp_path: Path):
        """include_tests=True must re-admit test files."""
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_versions.py").write_text(
            "python version", encoding="utf-8"
        )

        retriever = build_repository_retriever(tmp_path, include_tests=True)
        sources = [c.source for c in retriever.chunks]
        assert any(
            "tests" in Path(s).parts for s in sources
        ), "include_tests=True should admit test files"

    def test_test_filename_prefix_excluded_outside_tests_dir(self, tmp_path: Path):
        """test_foo.py in src/ must be excluded by filename pattern."""
        src = tmp_path / "src"
        src.mkdir()
        (src / "test_something.py").write_text("python version", encoding="utf-8")
        (src / "production.py").write_text("python version", encoding="utf-8")

        retriever = build_repository_retriever(tmp_path)
        sources = [c.source for c in retriever.chunks]
        assert all(
            "test_something" not in s for s in sources
        ), f"test_something.py should be excluded: {sources}"
        assert any(
            "production" in s for s in sources
        ), "production.py should be included"

    def test_conftest_excluded(self, tmp_path: Path):
        (tmp_path / "conftest.py").write_text("import pytest\n", encoding="utf-8")
        retriever = build_repository_retriever(tmp_path)
        sources = [c.source for c in retriever.chunks]
        assert all("conftest" not in s for s in sources)

    def test_known_test_directories_in_frozenset(self):
        for name in ("tests", "test", "__tests__", "spec", "fixtures"):
            assert name in TEST_DIRECTORIES, f"{name!r} missing from TEST_DIRECTORIES"

    def test_test_filename_regex_matches_expected_patterns(self):
        should_match = [
            "test_foo.py",
            "conftest.py",
            "fixture_data.json",
            "mock_server.py",
            "stub_service.py",
            "fake_client.py",
            "generated_schema.py",
        ]
        for name in should_match:
            assert _TEST_FILENAME_RE.match(name), f"{name!r} should match test pattern"

    def test_test_filename_regex_does_not_match_production(self):
        should_not_match = [
            "extractor.py",
            "models.py",
            "pyproject.toml",
            "requirements.txt",
            "setup.cfg",
        ]
        for name in should_not_match:
            assert not _TEST_FILENAME_RE.match(name), f"{name!r} should not match test pattern"


# ── Scenario 2: fixture paths cannot become fingerprint citations ─────────────

class TestFixturePathCitation:
    def test_fixture_path_absent_from_valid_sources(self, tmp_path: Path):
        """A path only in a test fixture must fail validation when cited."""
        # ci.yml does not exist in this tmp repo; .github/workflows/reprolens.yml does.
        wf = tmp_path / ".github" / "workflows"
        wf.mkdir(parents=True)
        (wf / "reprolens.yml").write_text(
            "jobs:\n  build:\n    steps:\n"
            "      - uses: actions/setup-python@v5\n"
            "        with:\n          python-version: '3.11'\n",
            encoding="utf-8",
        )
        # Explanation cites the fixture path, not the real one.
        explanation = (
            "The CI workflow .github/workflows/ci.yml:setup-python declares Python 3.11."
        )
        result = validate_explanation(
            explanation,
            development_fingerprint=_DEV_FP,
            ci_fingerprint=_CI_FP,
            compatibility=_make_compat({"os_match": None}),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid, "Fixture path should fail validation"
        assert any("ci.yml" in v for v in result.violations)

    def test_real_fingerprint_path_passes_validation(self, tmp_path: Path):
        """A path that is actually in the fingerprint evidence must pass."""
        explanation = (
            "The CI workflow .github/workflows/reprolens.yml:setup-python "
            "declares Python 3.11. "
            "The requirement pyproject.toml:project.requires-python is >=3.11."
        )
        result = validate_explanation(
            explanation,
            development_fingerprint=_DEV_FP,
            ci_fingerprint=_CI_FP,
            compatibility=_make_compat({"python_requirement_violation": 0}),
            contexts=[],
            repo_root=tmp_path,
        )
        assert result.valid, f"Real fingerprint paths should pass: {result.violations}"

    def test_path_in_retrieved_context_passes_validation(self, tmp_path: Path):
        """A path only in retrieved context (not fingerprint) also passes."""
        (tmp_path / "README.md").write_text("Python 3.11 required.", encoding="utf-8")
        contexts = [
            {"source": "README.md", "text": "Python 3.11 required.", "score": 0.5}
        ]
        explanation = "README.md mentions Python 3.11."
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({}),
            contexts=contexts,
            repo_root=tmp_path,
        )
        assert result.valid, f"Retrieved-context path should pass: {result.violations}"


# ── Scenario 3: null features cannot be reported as 0 ────────────────────────

class TestNullFeatureContradiction:
    def test_null_os_match_claimed_as_zero_fails(self):
        explanation = "The os_match = 0 indicates platforms differ."
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({"os_match": None}),
            contexts=[],
        )
        assert not result.valid
        assert any("os_match" in v for v in result.violations)

    def test_null_os_match_claimed_as_one_fails(self):
        explanation = "Since os_match is 1, platforms are identical."
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({"os_match": None}),
            contexts=[],
        )
        assert not result.valid

    def test_actual_zero_os_match_does_not_flag(self):
        """When os_match really is 0, the validator must not flag it."""
        explanation = "The os_match = 0 shows a platform difference."
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({"os_match": 0}),
            contexts=[],
        )
        assert result.valid, f"Actual os_match=0 should not be a violation: {result.violations}"

    def test_null_feature_not_mentioned_does_not_flag(self):
        explanation = "No platform data was available."
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({"os_match": None}),
            contexts=[],
        )
        assert result.valid

    def test_safe_fallback_contains_structured_facts(self):
        explanation = "os_match is 0."
        compat = _make_compat(
            {"os_match": None, "python_requirement_violation": 0},
            statuses={"runtime": "compatible", "os": "unknown",
                      "dependencies": "unknown", "configuration": "unknown",
                      "resources": "unknown"},
        )
        result = validate_explanation(
            explanation,
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=compat,
            contexts=[],
        )
        assert not result.valid
        assert "python_requirement_violation" in result.safe_fallback
        assert "runtime" in result.safe_fallback


# ── Scenario 4: runtimes, declarations, requirements are distinct ─────────────

class TestFingerprintSectionSemantics:
    def test_prompt_contains_fingerprint_section_semantics(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Does pyproject.toml match CI?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert "fingerprint_section_semantics" in prompt
        assert "runtimes" in prompt
        assert "runtime_declarations" in prompt
        assert "requirements" in prompt

    def test_prompt_explains_runtimes_are_observed_only(self):
        compat = _make_compat({})
        prompt = grounded_prompt(
            "What is the Python version?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        # The semantics description must distinguish observed from declared.
        assert "Observed runtime values measured on the local machine only" in prompt

    def test_prompt_separates_requirements_from_declarations(self):
        compat = _make_compat({})
        prompt = grounded_prompt(
            "Check version",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert "constraints" in prompt.lower() or "version constraints" in prompt.lower()

    def test_requirements_value_in_prompt_uses_correct_section(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Python requirement check",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert ">=3.11" in prompt
        assert "pyproject.toml:project.requires-python" in prompt
        assert ".github/workflows/reprolens.yml:setup-python" in prompt

    def test_non_llm_analysis_preserves_all_fingerprint_sections(
        self, monkeypatch, tmp_path: Path
    ):
        """Orchestrator must pass dev and ci fingerprints with separate sections."""
        from reprolens import orchestrator

        monkeypatch.setattr(
            orchestrator, "fingerprint_repository",
            lambda repo: SimpleNamespace(to_dict=lambda: _DEV_FP)
        )
        monkeypatch.setattr(
            orchestrator, "fingerprint_ci",
            lambda repo: SimpleNamespace(to_dict=lambda: _CI_FP)
        )
        monkeypatch.setattr(
            orchestrator, "analyze_compatibility",
            lambda dev, ci: _make_compat({"python_requirement_violation": 0})
        )
        monkeypatch.setattr(
            orchestrator, "predict_repository",
            lambda features: _make_prediction()
        )

        result = orchestrator.analyze_repository(
            tmp_path, use_sourcegraph=False, use_llm=False
        )
        dev = result["development_fingerprint"]
        ci = result["ci_fingerprint"]
        assert "requirements" in dev
        assert "runtime_declarations" in ci
        assert dev["requirements"]["python"]["value"] == ">=3.11"
        assert ci["runtime_declarations"]["python"]["value"] == "3.11"


# ── Scenario 5: computed version-requirement results are surfaced ─────────────

class TestKnownChecksInPrompt:
    def test_requirement_violation_zero_in_direct_answer_evidence(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Does the Python requirement match the CI version?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        evidence = _authoritative(prompt)
        assert evidence["known_version_and_requirement_checks"] == {
            "python_requirement_violation": 0
        }
        assert _checks(prompt)["python_requirement_violation"]["outcome"] == "passed"

    def test_requirement_violation_one_surfaces_violated_label(self):
        compat = _make_compat({"python_requirement_violation": 1})
        prompt = grounded_prompt(
            "Does the Python requirement match?",
            compat,
            _make_prediction(pred=1, score=0.8),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert _checks(prompt)["python_requirement_violation"]["outcome"] == "failed"

    def test_non_compat_question_does_not_insert_direct_answer_preamble(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "What is the overall risk of this repository?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        # Non-compatibility question: no DIRECT ANSWER EVIDENCE block.
        assert "DIRECT ANSWER EVIDENCE" not in prompt
        # Verdict sentence must still be there.
        assert "prototype prediction class" in prompt

    def test_null_checks_absent_from_known_version_checks(self):
        compat = _make_compat({
            "os_match": None,
            "python_requirement_violation": 0,
        })
        prompt = grounded_prompt(
            "Check compatibility",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        known = _authoritative(prompt)["known_version_and_requirement_checks"]
        assert "os_match" not in known
        assert known == {"python_requirement_violation": 0}

# ── Scenario 6: unsupported citations / contradictory claims are rejected ─────

class TestValidationRejection:
    def test_empty_explanation_fails(self):
        result = validate_explanation(
            "",
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({}),
            contexts=[],
        )
        assert not result.valid
        assert result.safe_fallback

    def test_whitespace_explanation_fails(self):
        result = validate_explanation(
            "   \n  ",
            development_fingerprint={},
            ci_fingerprint={},
            compatibility=_make_compat({}),
            contexts=[],
        )
        assert not result.valid

    def test_contradictory_null_and_invented_path_both_reported(self, tmp_path: Path):
        explanation = (
            "os_match = 0 and the workflow .github/workflows/ci.yml declares Python."
        )
        result = validate_explanation(
            explanation,
            development_fingerprint=_DEV_FP,
            ci_fingerprint=_CI_FP,
            compatibility=_make_compat({"os_match": None}),
            contexts=[],
            repo_root=tmp_path,
        )
        assert not result.valid
        assert len(result.violations) >= 2

    def test_valid_explanation_returns_valid_true(self):
        explanation = (
            "The prototype prediction class is 0 (lower-risk class). "
            "python_requirement_violation is 0 (requirement is met). "
            "No os data is available."
        )
        result = validate_explanation(
            explanation,
            development_fingerprint=_DEV_FP,
            ci_fingerprint=_CI_FP,
            compatibility=_make_compat({"python_requirement_violation": 0, "os_match": None}),
            contexts=[],
        )
        assert result.valid, f"Should be valid but got: {result.violations}"

    def test_orchestrator_uses_safe_fallback_on_invalid_explanation(
        self, monkeypatch, tmp_path: Path
    ):
        """When the validator rejects an explanation, the orchestrator must
        return the safe fallback, not the invalid raw text."""
        from reprolens import orchestrator

        invalid_text = "os_match = 0 and ci.yml was checked."

        monkeypatch.setattr(
            orchestrator, "fingerprint_repository",
            lambda repo: SimpleNamespace(to_dict=lambda: _DEV_FP)
        )
        monkeypatch.setattr(
            orchestrator, "fingerprint_ci",
            lambda repo: SimpleNamespace(to_dict=lambda: _CI_FP)
        )
        monkeypatch.setattr(
            orchestrator, "analyze_compatibility",
            lambda dev, ci: _make_compat({"os_match": None})
        )
        monkeypatch.setattr(
            orchestrator, "predict_repository",
            lambda features: _make_prediction()
        )

        class _MockLLM:
            provider = "test"
            model = "test-model"
            def generate(self, prompt):
                return invalid_text

        monkeypatch.setattr(orchestrator, "LLMService", lambda: _MockLLM())

        result = orchestrator.analyze_repository(
            tmp_path, use_sourcegraph=False, use_llm=True
        )
        assert result["llm_validation"]["valid"] is False
        assert result["explanation"] != invalid_text
        assert result["explanation"]  # safe fallback is non-empty


# ── Scenario 7: compatibility question gets a direct answer ───────────────────

class TestQuestionAwareResponse:
    def test_compat_question_triggers_direct_answer_section(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Does the Python requirement declared in pyproject.toml "
            "match the Python version configured in GitHub Actions?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert ANSWER_FIRST in prompt
        assert NO_PREDICTION in prompt

    def test_direct_answer_section_comes_before_analysis_summary(self):
        """The response format puts the direct answer before every other section."""
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Does the declared Python version satisfy the requirement?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        fmt = prompt[prompt.index("RESPONSE FORMAT"):]
        positions = [
            fmt.index(section)
            for section in (
                "Answer:", "Evidence:", "How it was determined:",
                "Unknowns and limitations:", "Verification steps:",
            )
        ]
        assert positions == sorted(positions)

    def test_opening_instruction_references_direct_answer_for_compat_question(self):
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Is the Python requirement satisfied?",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert "answer the question itself directly" in prompt.lower()

    def test_non_compat_question_keeps_verdict_first_format(self):
        """Phase 3: the verdict is no longer forced first for any question."""
        compat = _make_compat({"python_requirement_violation": 0})
        prompt = grounded_prompt(
            "Summarise the analysis.",
            compat,
            _make_prediction(),
            [],
            _DEV_FP,
            _CI_FP,
        )
        assert "Begin with this exact verdict sentence" not in prompt
        assert ANSWER_FIRST in prompt

# ── Scenario 8: lexical fallback and semantic retrieval continue to work ──────

class TestRetrievalContinuity:
    def test_lexical_retriever_still_returns_results(self, tmp_path: Path):
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        retriever = build_repository_retriever(tmp_path)
        assert retriever.status == "lexical"
        results = retriever.retrieve("python requirements", k=3)
        assert results
        assert results[0]["source"] == "pyproject.toml"

    def test_config_file_outranks_equally_tokenised_md(self, tmp_path: Path):
        """pyproject.toml must rank above a docs .md with the same tokens."""
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        (tmp_path / "README.md").write_text(
            "requires-python python requirements version", encoding="utf-8"
        )
        retriever = build_repository_retriever(tmp_path)
        results = retriever.retrieve("requires-python python requirements version", k=5)
        sources = [r["source"] for r in results]
        assert sources.index("pyproject.toml") < sources.index("README.md"), (
            f"pyproject.toml should rank above README.md but got: {sources}"
        )

    def test_authority_weight_tiers(self):
        assert _authority_weight("pyproject.toml") == 3.0
        assert _authority_weight("requirements.txt") == 3.0
        assert _authority_weight(".github/workflows/ci.yml") == 2.5
        assert _authority_weight(".github/workflows/reprolens.yml") == 2.5
        assert _authority_weight("reprolens/extractor.toml") >= 1.5
        assert _authority_weight("reprolens/extractor.py") == 1.0
        assert _authority_weight("reprolens/models.py") == 1.0

    def test_semantic_retriever_fallback_on_bad_embedding(
        self, tmp_path: Path, monkeypatch
    ):
        """OllamaEmbeddingRetriever must fall back to lexical on embed failure."""
        import urllib.error

        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )
        monkeypatch.setenv("REPROLENS_EMBEDDING_MODEL", "test-model")
        monkeypatch.setenv("REPROLENS_EMBEDDING_BASE_URL", "http://test.local")

        def _fail(request, timeout):
            raise urllib.error.URLError("unavailable")

        monkeypatch.setattr(
            "reprolens.services.rag_service.urllib.request.urlopen", _fail
        )
        retriever = build_repository_retriever(tmp_path)
        assert retriever.status == "lexical_fallback"
        results = retriever.retrieve("python requirements", k=3)
        assert results  # lexical fallback still returns results

    def test_retrieved_context_excludes_test_files_in_orchestrator(
        self, monkeypatch, tmp_path: Path
    ):
        """End-to-end: orchestrator-level retrieval must exclude test files."""
        from reprolens import orchestrator

        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        (tests_dir / "test_versions.py").write_text(
            "python version requirements ci workflow " * 20, encoding="utf-8"
        )
        (tmp_path / "pyproject.toml").write_text(
            '[project]\nrequires-python = ">=3.11"\n', encoding="utf-8"
        )

        monkeypatch.setattr(
            orchestrator, "fingerprint_repository",
            lambda repo: SimpleNamespace(to_dict=lambda: _DEV_FP)
        )
        monkeypatch.setattr(
            orchestrator, "fingerprint_ci",
            lambda repo: SimpleNamespace(to_dict=lambda: _CI_FP)
        )
        monkeypatch.setattr(
            orchestrator, "analyze_compatibility",
            lambda dev, ci: _make_compat({})
        )
        monkeypatch.setattr(
            orchestrator, "predict_repository",
            lambda features: _make_prediction()
        )

        result = orchestrator.analyze_repository(
            tmp_path, use_sourcegraph=False, use_llm=False
        )
        for ctx in result["retrieved_context"]:
            assert "tests" not in Path(ctx["source"]).parts, (
                f"Test file appeared in retrieved context: {ctx['source']}"
            )
