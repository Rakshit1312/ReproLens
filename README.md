# ReproLens

ReproLens is an experimental AI-assisted DevOps system for predicting environment-induced CI failures before CI execution.

**Live pipeline:** every push and pull request runs CI (tests, lint, build, a
ReproLens self-analysis with an AI explanation and Sourcegraph code search, a
PR comment and a deterministic gate); every successful run on `main`
deploys the dashboard to GitHub Pages and publishes the Docker image to GHCR.
See [docs/CI_CD.md](docs/CI_CD.md) and [docs/COURSE_MAPPING.md](docs/COURSE_MAPPING.md).

## Currently implemented

- Repository, CI and local-machine environment fingerprinting with provenance
  (GitHub Actions, `pyproject.toml`, `package.json`, `.nvmrc`, Maven/Gradle,
  Dockerfile, devcontainer)
- Compatibility checks: PEP 440 (Python) and npm semver (Node) requirement
  evaluation per CI value, declaration and platform comparison, explicit unknowns
- Prototype ML risk score (controlled 20-example benchmark; not calibrated)
- Repository retrieval (lexical, optional Ollama embeddings) for RAG
- Grounded LLM explanations (OpenAI-compatible APIs, GitHub Models, Ollama) with
  deterministic validation and an evidence-only fallback; an optional
  structured-claims contract (`REPROLENS_LLM_CONTRACT=claims`)
- Sourcegraph code search: public cross-repository search on sourcegraph.com and
  a self-hosted instance indexing this repository ([docs/SOURCEGRAPH.md](docs/SOURCEGRAPH.md))
- CLI, FastAPI service, React dashboard (live API or static CI snapshot)
- GitHub Actions CI/CD, Docker image, GHCR publishing, GitHub Pages deployment

## Run

```bash
python -m reprolens.cli fingerprint /path/to/repo
python -m reprolens.cli fingerprint /path/to/repo --ci
python -m reprolens.cli fingerprint --local
python -m reprolens.cli compare dev.json ci.json
python -m reprolens.cli analyze . --no-sourcegraph
python -m reprolens.cli analyze https://github.com/pallets/flask --no-sourcegraph
```

A public GitHub URL is cloned shallowly into a local cache
(`REPROLENS_REPO_CACHE`, default: the system temp folder) and analysed like a
local folder.

Or after installing:

```bash
pip install -e .
reprolens fingerprint .
```

## Interactive dashboard

```powershell
pip install -e ".[api]"
powershell -ExecutionPolicy Bypass -File scripts\start-api.ps1   # asks for an optional LLM key
npm ci --prefix frontend
npm --prefix frontend run dev                                    # http://localhost:5173
```

At the top of every page, enter a local folder or a GitHub URL, an optional
question, and choose Sourcegraph public code search and the AI explanation,
then press **Analyze** (or Ctrl+K). The analysis can be shared as a link, for
example `http://localhost:5173/?repo=https://github.com/pallets/flask&sg=1#ci`.

| Page | Shows |
|---|---|
| Overview | Risk score, mismatch signals, evidence count, CI gate result |
| Analysis | Development vs CI comparison, validated AI explanation |
| Evidence | Retrieved repository files; Sourcegraph results with links |
| CI Runs | The deterministic gate (pass/fail with the violation), runtime declarations, links to GitHub Actions |
| Models, Prediction | Benchmark model comparison and the prototype prediction |
| Retrieval | The query actually used and the retriever |
| Developer Tools | Live API, LLM, Sourcegraph and Git status from `GET /status` |

The API: `POST /analyze` (`repository`, `question`, `sourcegraph`, `llm`),
`GET /status`, `GET /models`, `GET /health`. The GitHub Pages deployment is a
read-only snapshot of the deployed commit.

## Optional LLM explanation

Repository analysis does not call an LLM unless explicitly enabled. The default
local retriever is lexical. An optional Ollama embedding retriever can provide
vector-based similarity when an embedding model is configured. The explanation
receives repository snippets plus structured compatibility and
prototype-prediction data. Treat it as an evidence-limited explanation: it
does not imply a mismatch caused a failure, and the controlled-benchmark
prediction is not a calibrated real-world probability. Historical incidents
and postmortems are not indexed.

Use the configured provider from the CLI:

```bash
reprolens analyze . --llm
reprolens analyze . --llm --json --output reprolens-report.json
```

Or send `"llm": true` in a `POST /analyze` request. The API defaults to
`llm: false`.

Configuration uses environment variables:

| Variable | Purpose |
| --- | --- |
| `REPROLENS_LLM_PROVIDER` | `openai-compatible` (default) or `ollama` |
| `REPROLENS_LLM_BASE_URL` | Hosted API base URL; defaults to `https://api.openai.com/v1`. For Ollama, defaults to `OLLAMA_URL`. |
| `REPROLENS_LLM_MODEL` | Model name; required for hosted providers |
| `REPROLENS_LLM_API_KEY` | Hosted provider credential; never needed by Ollama |
| `REPROLENS_LLM_TIMEOUT` | Request timeout in seconds (default `30` for hosted providers; `600` for Ollama to accommodate measured local inference latency) |
| `OLLAMA_URL` | Ollama endpoint when `REPROLENS_LLM_BASE_URL` is unset (default `http://localhost:11434`) |
| `OLLAMA_MODEL` | Ollama model when `REPROLENS_LLM_MODEL` is unset (default `codellama:7b-instruct`) |

### Optional semantic repository retrieval

Set `REPROLENS_EMBEDDING_MODEL` to enable in-memory cosine-similarity retrieval
through Ollama's `/api/embed` endpoint. The configured model must support
embeddings; for example, install an Ollama embedding model such as
`nomic-embed-text` before selecting it:

```bash
ollama pull nomic-embed-text
# Set REPROLENS_EMBEDDING_MODEL=nomic-embed-text in your shell.
reprolens analyze . --llm --json
```

If embedding setup or a request fails,
ReproLens continues with lexical retrieval and reports
`retrieval_status: "lexical_fallback"` in the analysis result. Without an
embedding model configured, `retrieval_status` is `"lexical"`.

| Variable | Purpose |
| --- | --- |
| `REPROLENS_EMBEDDING_MODEL` | Ollama model used to embed repository chunks and queries |
| `REPROLENS_EMBEDDING_BASE_URL` | Ollama endpoint for embeddings; defaults to `OLLAMA_URL` |
| `REPROLENS_EMBEDDING_TIMEOUT` | Per-request timeout in seconds (default `60`) |

This uses the Python standard library and requires no vector-database package;
vectors are held in memory for the duration of the analysis.

## Docker

The CLI image contains ReproLens and its benchmark data only. Ollama remains an
external service on the host; model weights and credentials are not included
in the image. On Windows with Docker Desktop, containers should address host
Ollama as `http://host.docker.internal:11434`. Compose uses this URL by
default. Make sure Ollama is running on the host and has both configured
models available:

```powershell
ollama pull qwen2.5-coder:7b
ollama pull nomic-embed-text
docker compose build
docker compose run --rm reprolens
```

The Compose command runs `reprolens analyze /workspace --llm
--json`; JSON is printed to the terminal, and the repository mount is
read-only. Confirm `retrieval_status` is `semantic` and inspect the returned
`retrieved_context` and explanation. Embedding or LLM failures are reported by
ReproLens rather than being presented as a successful semantic/LLM result.

To target another Ollama host, set
`REPROLENS_LLM_BASE_URL` and `REPROLENS_EMBEDDING_BASE_URL` in the shell before
running Compose (for example, use a reachable host LAN address if
`host.docker.internal` is unavailable). `REPROLENS_LLM_PROVIDER`,
`REPROLENS_LLM_MODEL`, `REPROLENS_EMBEDDING_MODEL`, and their timeout settings
can also be overridden. For a hosted provider, set its provider/base URL/model
and supply `REPROLENS_LLM_API_KEY` through the process environment; never put
credentials in the Dockerfile, Compose file, or image. If Ollama only accepts
loopback connections, configure it to accept connections from Docker and
restrict host firewall access to trusted clients.

### Grounded explanations and validation

Every LLM answer is checked before it is shown. In the default `prose`
contract, a deterministic validator compares the model's text with the
structured evidence (cited IDs and paths, check outcomes, roles, values,
certainty claims, the risk score) and replaces a rejected answer with an
evidence-only fallback. With `REPROLENS_LLM_CONTRACT=claims` the model returns
typed JSON claims that ReproLens validates claim by claim; ReproLens then writes
the explanation itself, so no model text reaches the user. Unknowns are always
disclosed from the evidence, never chosen by the model, and retrieved excerpts
are never rendered. `REPROLENS_LLM_JSON_MODE=1` asks the provider for JSON
output. An offline adversarial evaluation (816 fixtures, including the
historical failure cases) accepted no wrong answer; a live multi-sample
evaluation of the claims contract is pending.

### GitHub Models in CI

The workflows use [GitHub Models](https://docs.github.com/en/github-models)
through the built-in `GITHUB_TOKEN` (`models: read`), so no API key is needed:
`REPROLENS_LLM_BASE_URL=https://models.github.ai/inference`,
`REPROLENS_LLM_MODEL=openai/gpt-4.1-mini`. Repository variables
`REPROLENS_LLM_PROVIDER`, `REPROLENS_LLM_BASE_URL`, `REPROLENS_LLM_MODEL` and the
secret `REPROLENS_LLM_API_KEY` override these defaults. Fork pull requests run
without the LLM step.

## CI/CD pipeline

### Continuous integration

The `ReproLens Pre-CI Analysis` workflow (`.github/workflows/reprolens.yml`) runs on every push and pull request:

**`test` job:** Python tests (`pytest`), frontend lint, unit tests (`node --test`) and production build.

**`reprolens` job** (in parallel with `test`):
- Extracts the CI fingerprint and runs the deterministic analysis (`reprolens-report.json`).
- Generates an AI explanation with GitHub Models under the validated claims contract (`reprolens-report-llm.json`; `continue-on-error`, skipped for fork PRs).
- Runs Sourcegraph code searches on public code (`sourcegraph-evidence-*.json`).
- Writes a job summary and, on pull requests, posts or updates a single ReproLens comment.
- **Gate:** fails the job on a deterministic requirement violation, such as CI declaring Python 3.9 while `pyproject.toml` requires `>=3.11`. The prototype ML score is reported but never blocks CI.
- Uploads all evidence as the `reprolens-analysis` artifact.

**`docker` job** (after both): builds the image and smoke-tests `--help` and a real `analyze` run inside the container.

No paid API keys, Sourcegraph tokens or Ollama are required. Details: [docs/CI_CD.md](docs/CI_CD.md).

### Continuous deployment — GitHub Pages dashboard

`.github/workflows/pages.yml` runs after CI succeeds on `main`: it analyses the
deployed commit, exports a static snapshot (`python -m reprolens.export_static`,
including a validated AI explanation) and deploys the dashboard to
`https://rakshit1312.github.io/ReproLens/`. One-time setup: **Settings → Pages →
Build and deployment → Source: GitHub Actions**.

### Continuous delivery — GHCR publishing

The `Publish Docker image to GHCR` workflow (`.github/workflows/docker-publish.yml`) publishes the Docker image to the GitHub Container Registry. It is triggered by `workflow_run` on completion of `ReproLens Pre-CI Analysis` restricted to the `main` branch, and it runs only when that workflow's conclusion is `success`. This means the image is never published if any step in `reprolens` or `docker` fails.

The workflow uses `GITHUB_TOKEN` with `packages: write`. No additional secrets are required.

Published image: `ghcr.io/rakshit1312/reprolens`

Tags produced on each successful publish:
- `latest` — always points to the most recent successful main-branch build.
- `sha-<7char>` — the short commit SHA of the triggering commit, for pinned references.

**GHCR package visibility**: New packages created on personal GitHub accounts default to private. After the first successful publish, set the package visibility to public at `https://github.com/users/Rakshit1312/packages/container/reprolens/settings` if public access is required. This is a one-time manual step in GitHub's web UI and cannot be set through the workflow itself.

Pull the published image:

```bash
docker pull ghcr.io/rakshit1312/reprolens:latest
docker run --rm ghcr.io/rakshit1312/reprolens:latest --help
```

## Sourcegraph code search

```bash
# Public cross-repository search on sourcegraph.com (no token needed)
reprolens sourcegraph "file:pyproject\.toml requires-python lang:toml" --limit 5
reprolens sourcegraph "file:^\.github/workflows/ actions/setup-python python-version"

# Self-hosted Sourcegraph indexing this repository (semantic search + navigation)
docker compose --profile sourcegraph up -d sourcegraph   # http://localhost:7080
```

`reprolens analyze` queries Sourcegraph when `SRC_ACCESS_TOKEN` is set (with
`SRC_ENDPOINT` and `SRC_REPOSITORY`), or anonymously on sourcegraph.com when
`REPROLENS_SOURCEGRAPH_ANONYMOUS=1`. Analysis still works with
`--no-sourcegraph` or when Sourcegraph is unavailable; the response reports the
search status separately. Setup and query examples: [docs/SOURCEGRAPH.md](docs/SOURCEGRAPH.md).

## Research principle

A detected environment difference is **not** automatically a failure. ReproLens separates:

1. observed/declarative environment facts,
2. compatibility features,
3. predicted failure risk,
4. historical evidence and explanation.

Unknown information is preserved as unknown rather than guessed.

## Controlled experiment dataset

ReproLens uses controlled perturbation experiments for high-confidence labels. The required causal transition is:

`same source + baseline environment PASS -> one environment change -> perturbed environment FAIL`

Such a case receives evidence level 3. Cases without that transition are not promoted to positive causal labels. Unknown or insufficiently supported cases remain `U`.

Use `reprolens.experiments` to create experiment cases, run commands, classify outcomes, and persist JSONL records.
