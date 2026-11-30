# Sourcegraph in ReproLens

ReproLens uses Sourcegraph in three ways.

## 1. Self-hosted Sourcegraph indexing this repository (setup + semantic navigation)

```bash
docker compose --profile sourcegraph up -d sourcegraph
# first start takes 1-3 minutes; then open http://localhost:7080
```

1. On the first visit, create the site-admin account.
2. The repository `github.com/Rakshit1312/ReproLens` is added automatically from
   [`sourcegraph/extsvc.json`](../sourcegraph/extsvc.json) (Generic Git host
   connection; public repository, no token).
3. Search and navigate, for example:
   - `repo:ReproLens SourcegraphService`: where the adapter is defined and used
   - `repo:ReproLens type:symbol build_contract`: symbol search
   - `repo:ReproLens file:\.github/workflows/ models: read`: CI permissions
   - Open `reprolens/orchestrator.py` and use **Go to definition** / **Find
     references** on `analyze_repository`. Search-based code navigation works
     without extra indexing.
4. For CLI/API use against this instance, create an access token (user menu →
   Settings → Access tokens) and set it in `.env` (git-ignored):
   ```
   SRC_ENDPOINT=http://localhost:7080
   SRC_ACCESS_TOKEN=<token>
   SRC_REPOSITORY=github.com/Rakshit1312/ReproLens
   ```
   Then `reprolens sourcegraph "build_contract"` and `reprolens analyze .`
   search this instance.

## 2. Public cross-repository search (sourcegraph.com, no token)

```bash
reprolens sourcegraph "file:pyproject\.toml requires-python lang:toml" --limit 5
reprolens sourcegraph "file:^\.github/workflows/ actions/setup-python python-version"
reprolens sourcegraph "repo:^github\.com/actions/setup-python$ python-version"
reprolens sourcegraph "file:pyproject\.toml requires-python" --json -o evidence.json
```

These queries show how other public projects declare Python requirements and CI
runtimes, which is useful context when ReproLens flags a mismatch. The client
sends an explicit `User-Agent` (sourcegraph.com rejects the default Python one).

## 3. In CI

The `reprolens` job runs two public searches on every push and pull request,
saves `sourcegraph-evidence-*.json` as artifacts, and lists the top results with
links in the job summary and PR comment.

## Query formulation notes

| Need | Query |
|---|---|
| Restrict to files | `file:pyproject\.toml`, `file:^\.github/workflows/` |
| Restrict to a repository | `repo:^github\.com/owner/name$` |
| Language | `lang:toml`, `lang:yaml`, `lang:python` |
| Symbols | `type:symbol name` |
| Exact phrase | `"requires-python = \">=3.11\""` |
| Regular expression | `patterntype:regexp python-version:\s*['"]3\.9` |
