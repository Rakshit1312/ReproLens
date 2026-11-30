# ReproLens — Gemini CLI Operational Context

## Project identity

- **Project:** ReproLens
- **Repository:** https://github.com/Rakshit1312/ReproLens
- **Local path:** `E:\Projects\ReproLens`
- **Branch recorded at this update:** `feature/llm-devops-integration` (historical context only)

ReproLens is an AI-assisted DevOps research project investigating environment compatibility and CI reliability. It includes environment analysis, a prototype risk-scoring model, grounded LLM explanations, reporting, a FastAPI API, and a React/Vite dashboard.

At the beginning of every new implementation session, check `git status --short --branch` and verify the current branch and worktree. The branch and commit recorded here are not guaranteed to remain current.

## Verified baseline after Phase 1

The Phase 0 audit and Phase 1 implementation reported:

- Python tests: **55 passed**.
- Frontend tests: **9 passed**.
- Frontend production build: **passed**.
- Frontend lint: **passed** after fixes in `frontend/src/App.jsx`.
- Phase 1 changed `frontend/src/App.jsx` and `.github/workflows/reprolens.yml` to add frontend lint, test, and build checks to the existing workflow alongside Python validation and ReproLens artifacts.
- The updated workflow had **not** been verified by a hosted run at the end of Phase 1.
- A Sourcegraph service adapter exists; live availability and searches remain unverified.
- Local repository retrieval is lexical token-overlap/IDF. Genuine embedding/vector retrieval is not verified.
- The LLM service supports OpenAI-compatible APIs and Ollama.
- The Phase 0 audit found no Dockerfile, Compose configuration, deployment workflow, working Sweep.dev integration, or automated test-generation service.

These are historical audit findings, not guarantees about the current checkout. Verify task-relevant files and commands before relying on them. Do not repeat the full audit unless significant repository changes justify it.

## Course requirements

The course is Intelligent Developer Tools and AI DevOps Workflows (CSE 4011). Demonstrate a coordinated, working AI-augmented software-engineering workflow, including:

- Sourcegraph semantic code search and navigation.
- Prompt engineering and AI-assisted refactoring.
- LLM-based code understanding.
- RAG-based repository retrieval and code Q&A.
- LangChain or LlamaIndex where appropriate.
- ChromaDB or FAISS only if justified by the retrieval architecture.
- AI-assisted test generation and defect detection.
- GitHub Actions CI/CD automation.
- Sweep.dev or an approved, documented alternative if unavailable.
- Docker-based reproducible builds and execution.
- A real staging deployment and post-deployment validation.
- Evaluation, documentation, limitations, and demonstrable evidence.

Do not merely install tools or list them in documentation. Verify operation and record meaningful evidence. Avoid introducing redundant frameworks to satisfy a checklist superficially.

## Current implementation priority

**Sourcegraph verification and evidence-based refactoring.**

1. Verify Git state and preserve all existing changes.
2. Inspect `reprolens/services/sourcegraph_service.py` and its integration in `reprolens/orchestrator.py`.
3. Check Sourcegraph CLI availability and required configuration without revealing credentials.
4. If available, execute real semantic searches and record actual queries, findings, and relevant paths.
5. If unavailable, report the exact blocker; never fabricate successful searches.
6. Identify one justified refactoring opportunity from repository evidence.
7. Present the proposed refactor, affected files, rationale, and regression-test plan.
8. Wait for approval before modifying code.

Do not start the refactor merely because an opportunity was identified. After this milestone, prioritize retrieval evaluation and genuine RAG integration, AI-assisted testing, Docker, then CD/staging deployment. Reassess only when actual blockers or evidence warrant it.

## Git and change safety

- Preserve uncommitted work; inspect `git status` before editing.
- Never use reset, clean, force-push, or destructive commands to resolve ordinary problems.
- Do not commit, push, merge, or deploy without explicit approval.
- Keep changes small, focused, and testable; avoid unrelated modules.
- Do not claim remote workflow or deployment success without its actual result.
- Keep credentials and tokens out of source files, logs, and reports.

## Verification standards

For each implementation milestone:

1. State the objective and scope.
2. Inspect only relevant files.
3. Make the smallest justified change after approval.
4. Run targeted tests and relevant checks.
5. Run the full regression suite when appropriate.
6. Inspect the final diff.
7. Report modified files, commands, actual results, limitations, and remaining verification.
8. Stop and await review before beginning another major milestone.

Keep local validation distinct from hosted CI, and CI distinct from CD. Keep model claims proportional to the available labelled data and evaluation results.

## Gemini CLI efficiency

- Read this file at the start of each session.
- Reuse previous audit findings and test results.
- Do not repeat a full repository audit without a concrete reason.
- Inspect targeted file ranges or symbols instead of repeatedly printing large files.
- Bundle closely related edits into one bounded task and run related checks together.
- Investigate specific failures rather than restarting from scratch.
- Avoid exploring future phases while completing the current milestone.
- Ask for approval before expanding scope or introducing major dependencies.
- Keep final responses concise but sufficient for the student to understand and defend the changes.
