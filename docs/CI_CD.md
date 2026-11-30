# ReproLens CI/CD pipeline

```
 push / pull request
        │
        ▼
┌────────────────────── ReproLens Pre-CI Analysis (reprolens.yml) ──────────────────────┐
│  test ─────────── pytest · frontend lint · node tests · production build             │
│  reprolens ────── fingerprint → deterministic analysis → AI explanation (GitHub Models,│
│                   validated claims) → Sourcegraph search → job summary → PR comment →  │
│                   GATE (fails on a requirement violation) → evidence artifact          │
│  docker ───────── image build · --help smoke test · analyze inside the container       │
└───────────────────────────────────────────────┬────────────────────────────────────────┘
                                                │ success on main
                     ┌──────────────────────────┴──────────────────────────┐
                     ▼                                                     ▼
     Publish Docker image to GHCR                        Deploy dashboard to GitHub Pages
     (docker-publish.yml)                                (pages.yml)
     ghcr.io/rakshit1312/reprolens:latest, :sha-…        analyse deployed commit → static snapshot
                                                         (+ validated AI explanation) → React build
                                                         → https://rakshit1312.github.io/ReproLens/
```

## What makes the CI AI-enhanced

| Step | Tool | Output |
|---|---|---|
| Environment fingerprints and compatibility checks | ReproLens (deterministic) | `ci-fingerprint.json`, `reprolens-report.json` |
| AI explanation | GitHub Models `openai/gpt-4.1-mini` via `GITHUB_TOKEN` (`models: read`), structured-claims contract | `reprolens-report-llm.json`, shown in the summary and PR comment with its validation status |
| Cross-repository code search | Sourcegraph Streaming Search API (sourcegraph.com) | `sourcegraph-evidence-*.json` with links |
| Feedback | `$GITHUB_STEP_SUMMARY`, `actions/github-script` PR comment (one comment, updated on each push) | Run summary page and PR conversation |
| Gate | `python -m reprolens.ci_summary --gate` | The job fails only on a deterministic requirement violation |

The ML risk score is shown but never blocks CI: it comes from a 20-example
prototype benchmark. The AI explanation never decides pass or fail either: the
model proposes claims, ReproLens validates them, and a rejected answer is
replaced by an evidence-only fallback.

## Live demonstration: a breaking change caught before CI runs it

```bash
git checkout -b demo/python-39
# change python-version: '3.11' to '3.9' in .github/workflows/reprolens.yml
git commit -am "demo: run CI on Python 3.9"
git push -u origin demo/python-39
# open a pull request on GitHub
```

Expected:
1. The `reprolens` job posts a PR comment: **❌ Deterministic gate: requirement violation**, stating that CI declares `3.9` while `pyproject.toml` requires `>=3.11`.
2. The `reprolens` check fails, with an annotation on the run.
3. Reverting to `3.11` and pushing again updates the same comment to ✅, and the check passes.

Then merge a harmless change to `main` and watch CD:
`Publish Docker image to GHCR` and `Deploy dashboard to GitHub Pages` start
automatically, and the dashboard's "CI snapshot · commit …" badge shows the new
commit.

## LLM provider for the AI step

The default is GitHub Models through the built-in token. In this repository
GitHub Models answered every request, including a plain documented `curl` call,
with `200 text/plain "OK"` instead of a completion (verified in CI on
2026-11-30). The AI step therefore falls back, and the PR comment states the
exact reason. Any OpenAI-compatible provider can be used instead, with no code
change. For example, Google Gemini (free key from https://aistudio.google.com):

| Kind | Name | Value |
|---|---|---|
| Secret | `REPROLENS_LLM_API_KEY` | the Gemini API key |
| Variable | `REPROLENS_LLM_BASE_URL` | `https://generativelanguage.googleapis.com/v1beta/openai` |
| Variable | `REPROLENS_LLM_MODEL` | `gemini-3.5-flash-lite` (used in this repository's CI; `gemini-3.8-flash` was often overloaded with HTTP 503, and `gemini-2.5-flash` is closed to new users) |

Transient provider overload (HTTP 429/500/502/503/504) is retried up to three
times with 5 s, 15 s and 30 s waits, honouring a short `Retry-After`; set
`REPROLENS_LLM_RETRIES` to change the count. Other errors fail at once.

Whatever the provider, the model's answer is checked by the claims validator,
and a rejected answer is replaced by the evidence-only fallback.

## One-time repository settings

- **GitHub Pages:** Settings → Pages → Build and deployment → Source: **GitHub Actions**.
- **GHCR package visibility** (optional): make `reprolens` public under the account's packages.
- **Optional overrides:** repository variables `REPROLENS_LLM_PROVIDER`, `REPROLENS_LLM_BASE_URL`, `REPROLENS_LLM_MODEL`; secret `REPROLENS_LLM_API_KEY`.

## Local equivalents

```bash
python -m reprolens.cli analyze . --no-sourcegraph --json -o reprolens-report.json
python -m reprolens.ci_summary reprolens-report.json --markdown reprolens-summary.md --gate
python -m reprolens.export_static frontend/public/data
VITE_STATIC_DATA=true npm --prefix frontend run build
```
