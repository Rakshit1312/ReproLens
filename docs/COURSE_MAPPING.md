# ReproLens: mapping to CSE 4011 (Intelligent Developer Tools and AI DevOps Workflows)

Status key: **Implemented**: in the code and demonstrable. **Partial**: present with a stated limitation. **Not used**: deliberately not part of the project.

## Course topics

| Course topic | Status | Where | How to demonstrate |
|---|---|---|---|
| Scope and trends of AIDevOps | Implemented | `README.md`, `docs/ARCHITECTURE.md`, report | Problem: environment-induced CI failures predicted and explained before CI runs. |
| Prompt engineering (completion, refactoring) | Implemented | `reprolens/services/llm_service.py` (`grounded_prompt`: evidence hierarchy, citation IDs, role rules, untrusted retrieved text); `reprolens/services/claims_prompt.py` (strict JSON schema) | Show both prompts, and how prompt and validator iterations reduced unsupported claims. |
| Evaluating code models | Partial | `tests/evaluation/answer_quality.py`; baseline run of `qwen2.5-coder:7b` (Ollama) on 11 labelled questions; CI uses `openai/gpt-4.1-mini` (GitHub Models) | Compare the local code model's output with the CI model's, both checked by the same validator. No Code Llama / StarCoder2 comparison was run. |
| Sourcegraph setup and semantic code navigation | Implemented | `compose.yaml` profile `sourcegraph`, `sourcegraph/extsvc.json`, `docs/SOURCEGRAPH.md` | Self-hosted Sourcegraph at `localhost:7080` indexing this repository: search, symbols, go-to-definition, find references. |
| LLM tools for code understanding across repositories | Implemented | `reprolens analyze <repo> --llm -q "…"`; `reprolens sourcegraph` (public cross-repository search) | Ask a question about any repository; search how public projects declare the same requirement. |
| RAG architectures and their accuracy implications | Implemented | `reprolens/services/rag_service.py` (lexical + Ollama embeddings), `evidence_bundle.py`, `evidence_validator.py`, `claims_*.py`; tests in `tests/test_retrieval_quality.py`, `test_phase4b_adversarial.py` | Grounding failures found and fixed: false certainty, wrong roles, prompt injection through retrieved text. 816 adversarial fixtures, no wrong answer accepted. |
| Code Q&A bot (LangChain / LlamaIndex) | Partial | ReproLens is a repository Q&A bot (question → retrieval → LLM → validated answer). LangChain 1.4 is installed (`pip install -e .[rag]`); the retriever is custom. | Q&A via CLI, API and dashboard. The custom retriever was chosen so retrieved evidence keeps IDs the validator can check. |
| AI-based testing tools (CodiumAI, Codeium) | Not used | — | AI-assisted test design was used instead: adversarial test suites written with an AI coding assistant (`tests/test_phase4b_adversarial.py`, `tests/phase4b_fixtures.py`); about 2,100 automated tests in total. |
| GitHub Actions with AI-enhanced CI/CD | Implemented | `.github/workflows/reprolens.yml`, `pages.yml`, `docker-publish.yml`, `reprolens/ci_summary.py`, `docs/CI_CD.md` | Live: push or open a PR → AI explanation, Sourcegraph evidence, PR comment, gate. Merge to `main` → GHCR image + GitHub Pages dashboard. |
| End-to-end DevOps workflows (Sweep.dev and others) | Partial | Workflows above; AI coding agents (Gemini CLI with `GEMINI.md`, Claude Code) used for development and review | Sweep.dev was not used; the end-to-end pipeline above is the automation deliverable. |
| RAG integrated into DevOps toolchains | Implemented | `reprolens` CI job and `pages.yml` run retrieval + LLM explanation on every push/deploy | Run summary and PR comment show the validated explanation and its validation status. |
| AI ethics, limitations, interpretability | Implemented | Validator, claims contract, uncalibrated-risk disclaimer, provenance on every fact, unknowns never hidden, excerpts never rendered; report §VII | Show a rejected model answer replaced by the evidence-only fallback. |
| Gemini CLI, V0.dev, Cursor, Sourcegraph | Partial | Gemini CLI (`GEMINI.md` context file), Sourcegraph (above). V0.dev and Cursor were not used. | — |

## End-term evaluation criteria (A3)

| Criterion | Evidence |
|---|---|
| Integration of retrieval and automation pipelines (15%) | Retrieval + validated LLM explanation inside CI and CD; static deployment of the analysed commit |
| Several tools working together (10%) | GitHub Actions · GitHub Models · Sourcegraph (public + self-hosted) · Ollama · Docker / GHCR · GitHub Pages · FastAPI · React |
| Custom prompt design, code search and evaluation (5%) | Grounded and claims prompts; Sourcegraph queries; 11-case live LLM evaluation with human labels; 816-fixture adversarial evaluation |
| Functional completeness and innovation (5%) | Working CLI, API, dashboard and CI/CD; claims contract (the model proposes, ReproLens validates and writes) |
| Presentation, team contribution, usability (5%) | Dashboard (live or static), PR comments, run summaries, documentation |
