# GADFPD Dataset Audit

**Dataset:** GitHub Actions CI/CD Failure Prediction Dataset (GADFPD)  
**DOI:** 10.17632/mggwn7rj9f.1  
**Published:** 2026-06-30  
**Author:** Joshua Faruna  
**Licence:** CC BY 4.0 — https://creativecommons.org/licenses/by/4.0/  
**Mendeley URL:** https://data.mendeley.com/datasets/mggwn7rj9f/1  

**Audit date:** 2026-11-24  
**Auditor:** ReproLens read-only inspection (no model code, benchmark, or application code modified)  
**Local path:** `data/external/gadfpd/final_research_dataset_MASTER.csv`  

---

## 1. File Integrity

| Property | Value |
|---|---|
| Filename | `final_research_dataset_MASTER.csv` |
| File size | 194,638,363 bytes (185.62 MB) |
| SHA-256 | `b6a89418e39e6144f4ac71496256474c7bc27651e099557fe074d7798da1e73e` |
| Encoding | UTF-8 (no BOM) |
| Total rows (excl. header) | **303,079** |
| Duplicate rows (by run_id + repo + commit_sha + event) | **0** |
| Columns | **38** |

The file size exactly matches the Mendeley API `Content-Length` (194,638,363 bytes). The SHA-256 above can be used to verify re-downloads.

---

## 2. Column Inventory

All 38 columns, inferred data types, and missingness over 303,079 rows.

| # | Column | Type | Missing | Missing % | Notes |
|---|---|---|---|---|---|
| 1 | `run_id` | string | 0 | 0.0% | GitHub workflow run ID |
| 2 | `repo` | string | 0 | 0.0% | `owner/repo` format |
| 3 | `repo_name` | string | 280,493 | **92.6%** | Repository name without owner; mostly absent |
| 4 | `commit_sha` | string | 0 | 0.0% | Full 40-char SHA |
| 5 | `conclusion` | categorical | 91,047 | **30.0%** | **Target variable** — see §3 |
| 6 | `status` | categorical | 22,613 | 7.5% | Post-execution; leakage risk |
| 7 | `duration` | float (seconds) | 5 | 0.0% | Post-execution; leakage risk |
| 8 | `created_at` | datetime (UTC) | 91,030 | 30.0% | Workflow creation timestamp |
| 9 | `run_started_at` | datetime (UTC) | 91,030 | 30.0% | Actual execution start |
| 10 | `updated_at` | datetime (UTC) | 113,616 | **37.5%** | Post-execution completion time |
| 11 | `event` | categorical | 113,616 | **37.5%** | Trigger event type |
| 12 | `head_branch` | string | 91,031 | 30.0% | Branch that triggered the run |
| 13 | `run_number` | float | 91,030 | 30.0% | Sequential run counter per workflow |
| 14 | `author_name` | string | 113,616 | **37.5%** | Commit author display name |
| 15 | `author_email` | string | 113,616 | **37.5%** | Commit author email |
| 16 | `committer_name` | string | 113,616 | **37.5%** | Committer display name |
| 17 | `committer_email` | string | 113,616 | **37.5%** | Committer email |
| 18 | `authored_date` | datetime (UTC) | 113,616 | **37.5%** | When the commit was authored |
| 19 | `committed_date` | datetime (UTC) | 113,616 | **37.5%** | When the commit was recorded |
| 20 | `message` | string | 113,616 | **37.5%** | Full commit message |
| 21 | `msg_len` | integer | 0 | 0.0% | Character count of `message` |
| 22 | `is_merge` | boolean | 113,616 | **37.5%** | Whether commit has >1 parent |
| 23 | `num_parents` | float | 113,616 | **37.5%** | Number of commit parents |
| 24 | `additions` | integer | 0 | 0.0% | Lines added in commit |
| 25 | `deletions` | integer | 0 | 0.0% | Lines deleted in commit |
| 26 | `total_churn` | float | 113,616 | **37.5%** | additions + deletions |
| 27 | `files_modified` | integer | 0 | 0.0% | Files changed in commit |
| 28 | `timestamp_raw` | datetime (UTC) | 0 | 0.0% | Raw commit timestamp |
| 29 | `commit_date` | datetime (UTC) | 212,049 | **70.0%** | Alternate commit date field |
| 30 | `author` | string | 189,463 | **62.5%** | Author email (duplicate of `author_email`) |
| 31 | `workflow_id` | float | 113,616 | **37.5%** | GitHub workflow definition ID |
| 32 | `node_id` | string | 113,616 | **37.5%** | GitHub GraphQL node ID |
| 33 | `head_sha` | string | 113,616 | **37.5%** | SHA at workflow trigger (may differ from `commit_sha`) |
| 34 | `run_attempt` | float | 113,616 | **37.5%** | Retry count |
| 35 | `actor_login` | string | 113,616 | **37.5%** | GitHub login who triggered the run |
| 36 | `triggering_actor_login` | string | 113,616 | **37.5%** | Triggering actor (may differ on re-runs) |
| 37 | `time_since_last_commit` | float (seconds) | 113,616 | **37.5%** | Seconds since the previous commit to the same repo |
| 38 | `timestamp` | datetime (UTC) | 212,049 | **70.0%** | Alternate timestamp field |

**Key observation:** exactly 113,616 rows are missing `event`, `actor_login`, `node_id`, and all GitHub Actions-specific fields simultaneously. This is the TravisTorrent legacy partition (see §4). The remaining 189,463 rows are live GitHub Actions records with complete metadata.

---

## 3. Target Variable and Complete Class Distribution

The target variable is `conclusion` (38 columns, column 5).

### Raw distribution (303,079 rows)

| Conclusion value | Count | % of total |
|---|---|---|
| `success` | 137,168 | 45.26% |
| *(empty — legacy rows)* | 91,047 | 30.04% |
| `skipped` | 38,041 | 12.55% |
| `passed` | 17,522 | 5.78% |
| `failure` | 8,671 | 2.86% |
| `cancelled` | 5,260 | 1.74% |
| `failed` | 3,702 | 1.22% |
| `errored` | 1,253 | 0.41% |
| `startup_failure` | 271 | 0.09% |
| `canceled` | 109 | 0.04% |
| `action_required` | 35 | 0.01% |

### Normalised groups (after consolidating synonyms)

| Group | Labels included | Count | % of total | % of labelled rows |
|---|---|---|---|---|
| **Failure** | `failure`, `failed`, `errored`, `startup_failure` | **13,897** | **4.59%** | **6.56%** |
| **Success** | `success`, `passed` | 154,690 | 51.04% | 73.03% |
| Skipped | `skipped` | 38,041 | 12.55% | 17.96% |
| Cancelled | `cancelled`, `canceled` | 5,369 | 1.77% | 2.53% |
| **Legacy (no label)** | *(empty)* | 91,047 | 30.04% | — |
| action_required | `action_required` | 35 | 0.01% | 0.02% |

**Labelled rows** (conclusion not empty): 212,032 of 303,079 (70.0%).  
**Failure rate among labelled rows**: 6.56% — severe class imbalance requiring oversampling or class-weight adjustment for binary classification.

---

## 4. Missingness and Duplicate Counts

**Duplicate rows:** 0 (by composite key `run_id` + `repo` + `commit_sha` + `event`).

**Two structurally distinct sub-populations are present:**

| Sub-population | Rows | Characteristics |
|---|---|---|
| **Live GitHub Actions** | ~189,463 | `event` populated; `conclusion` present; full GHA metadata |
| **TravisTorrent legacy** | ~113,616 | `event` empty; `conclusion` empty; `author_*`, `node_id`, `actor_login`, `run_attempt`, etc. all absent; duration values up to 422 days |

The 113,616-row threshold is consistent across 20 columns with identical missing counts, confirming a single-origin legacy batch. These rows originate from the TravisTorrent dataset (Travis CI, 2016–2017) normalised to match GHA schema. They **cannot be used** for GitHub Actions failure prediction tasks.

**Notable missingness in the live GHA partition:**

| Column | Missing in full dataset | Interpretation |
|---|---|---|
| `repo_name` | 280,493 (92.6%) | Not populated in GHA API response; `repo` is the reliable identifier |
| `commit_date`, `timestamp` | ~212,049 (70.0%) | Populated only in TravisTorrent rows; absent in GHA rows |
| `author` | 189,463 (62.5%) | Duplicate of `author_email`; consistently absent in GHA rows |
| `total_churn`, `time_since_last_commit`, `is_merge`, etc. | 113,616 (37.5%) | Absent in TravisTorrent rows only; present in all GHA rows |

Columns with 0 missing values: `run_id`, `repo`, `commit_sha`, `msg_len`, `additions`, `deletions`, `files_modified`, `timestamp_raw`.

---

## 5. Repository and CI-Platform Distribution

### Top 20 repositories by run count

| Repo | Runs | % |
|---|---|---|
| scikit-learn/scikit-learn | 24,095 | 7.95% |
| duckdb/duckdb | 23,422 | 7.73% |
| facebook/react | 20,281 | 6.69% |
| flutter/flutter | 18,390 | 6.07% |
| numpy/numpy | 15,778 | 5.21% |
| docker/cli | 14,882 | 4.91% |
| tensorflow/tensorflow | 12,921 | 4.26% |
| curl/curl | 12,670 | 4.18% |
| helm/helm | 11,839 | 3.91% |
| microsoft/vscode | 11,316 | 3.73% |
| strapi/strapi | 11,051 | 3.65% |
| elastic/elasticsearch | 10,884 | 3.59% |
| home-assistant/core | 9,998 | 3.30% |
| rust-lang/rust | 8,730 | 2.88% |
| cli/cli | 8,315 | 2.74% |
| systemd/systemd | 8,043 | 2.65% |
| prometheus/prometheus | 7,594 | 2.51% |
| hashicorp/terraform | 7,381 | 2.44% |
| actions/runner | 6,719 | 2.22% |
| python/cpython | 6,695 | 2.21% |

**Unique repos:** 654 total. The top 20 account for 72% of all rows — the dataset is heavily concentrated on a small set of large, high-profile open-source projects.

### CI platform

No CI-platform column exists. All live rows originate from GitHub Actions (inferred from `event`, `node_id`, `workflow_id` fields). The 113,616 TravisTorrent rows are from Travis CI (2016–2017) and lack platform identification beyond the missing-field pattern.

### Event type distribution (GHA rows only, after removing empty-event legacy rows)

| Event | Count | % of GHA rows |
|---|---|---|
| `push` | 46,722 | 24.6% |
| `pull_request` | 36,836 | 19.4% |
| `status` | 28,191 | 14.9% |
| `schedule` | 22,110 | 11.7% |
| `issue_comment` | 14,669 | 7.7% |
| `dynamic` | 13,213 | 7.0% |
| `issues` | 11,963 | 6.3% |
| `workflow_run` | 10,776 | 5.7% |
| `pull_request_target` | 2,251 | 1.2% |
| `workflow_dispatch` | 1,835 | 1.0% |
| other | 783 | 0.4% |

`status` and `dynamic` are non-code events (external service state changes and computed triggers); they may behave differently from code-push events and warrant filtering for environment-failure research.

### Temporal range

| Field | Earliest | Latest |
|---|---|---|
| `created_at` / `timestamp_raw` | 2016-08-08 17:58:18 UTC | 2026-04-18 17:48:19 UTC |

All 303,079 rows have a parseable timestamp in at least one date column. The 2016–2017 portion is entirely from TravisTorrent.

---

## 6. Post-Execution Fields and Target Leakage

The following columns are **known post-execution** and must be excluded from any predictive feature set:

| Column | Why it leaks |
|---|---|
| `conclusion` | The target itself |
| `status` | Records the execution outcome (`completed`, `success`, `failure`, etc.) — determined after the run |
| `duration` | Measured after the run ends; strongly correlated with outcome (failed runs exit early or time out) |
| `updated_at` | Timestamp when the run record was last updated — always after completion |
| `run_started_at` | Recorded when the runner picks up the job — available only after the queue is assigned, not reliably before execution begins |
| `created_at` | Available at trigger time but recorded by GitHub infrastructure, not the committer; borderline — treat as metadata, not a committer-side feature |
| `timestamp_raw` | Duplicate of commit timestamp; not execution-derived; safe if used as a temporal ordering column but not as a predictor |

**Duration anomaly:** `duration` ranges from 0 to 36,522,375 seconds (422.7 days). Values above ~86,400 s (1 day) are TravisTorrent artifacts where the timestamp difference between commit date and CI completion date was used instead of actual run duration. These rows must be excluded or capped before any analysis using `duration`.

---

## 7. Group-Based and Temporal Split Feasibility

### Group-based split (by repository)

| Metric | Value |
|---|---|
| Unique repositories | 654 |
| Repositories with ≥ 1 failure-class run | **31** (4.7%) |
| Repositories with both failure and non-failure runs | **31** |

**Critical finding:** only 31 of 654 repositories have any failure-class run. A group-based split (train on some repos, test on others) would require the test set to contain repos from the 31 failure-bearing repos, leaving very few training examples for the failure class. Stratified group splitting is not feasible at this scale — holding out even 5 repos with failures would leave only ~26 for training, covering an unknown fraction of the 13,897 failure rows.

### Temporal split

The dataset spans 2016–2026. A temporal split (e.g. train on pre-2025 runs, test on 2025–2026) is structurally feasible because `timestamp_raw` is complete (0 missing). However:

- The TravisTorrent partition (2016–2017) is a qualitatively different data source; it must be excluded or treated as a separate stratum.
- For the GHA partition, `created_at` is missing for 91,030 rows (the same TravisTorrent rows), so `timestamp_raw` is the reliable temporal key.
- The top repos contribute so many rows that a temporal split still leaves the same repos in both train and test sets, partially defeating the generalisation goal.

**Recommended approach:** filter to GHA-only rows (event not empty), apply a temporal cut at 2024-01-01 (train) / 2024-onwards (test), and report both in-distribution and temporal generalisation metrics.

---

## 8. Features Available Before CI Execution

The following columns are available to a prediction model before the CI run concludes (i.e., known at commit time or at workflow trigger):

| Column | Missing (full dataset) | Missing (GHA partition only) | Category |
|---|---|---|---|
| `commit_sha` | 0 | 0 | Commit identity |
| `repo` | 0 | 0 | Repository identity |
| `head_branch` | 91,031 (30%) | ~0 in GHA | Branch metadata |
| `event` | 113,616 (37.5%) | 0 in GHA | Trigger type |
| `actor_login` | 113,616 (37.5%) | 0 in GHA | Developer identity |
| `triggering_actor_login` | 113,616 (37.5%) | 0 in GHA | Developer identity |
| `authored_date` | 113,616 (37.5%) | 0 in GHA | Commit timing |
| `committed_date` | 113,616 (37.5%) | 0 in GHA | Commit timing |
| `message` | 113,616 (37.5%) | 0 in GHA | Commit message text |
| `msg_len` | 0 | 0 | Commit message length |
| `is_merge` | 113,616 (37.5%) | 0 in GHA | Merge commit flag |
| `num_parents` | 113,616 (37.5%) | 0 in GHA | Parent count |
| `additions` | 0 | 0 | Lines added |
| `deletions` | 0 | 0 | Lines deleted |
| `total_churn` | 113,616 (37.5%) | 0 in GHA | Total code change |
| `files_modified` | 0 | 0 | Files changed |
| `time_since_last_commit` | 113,616 (37.5%) | 0 in GHA | Commit cadence |
| `run_number` | 91,030 (30%) | ~0 in GHA | Run history count |
| `workflow_id` | 113,616 (37.5%) | 0 in GHA | Workflow identity |
| `run_attempt` | 113,616 (37.5%) | 0 in GHA | Retry count |
| `timestamp_raw` | 0 | 0 | Commit timestamp |

Within the **GHA-only partition (189,463 rows)**, all of the above are fully populated. The dataset thus provides **20 usable pre-execution features** for the GHA subset.

**No runtime version, OS, dependency, runner label, workflow configuration, or environment-related columns exist in this dataset.** The 20 features are entirely commit-metadata and workflow-trigger attributes.

---

## 9. Can GADFPD Evaluate ReproLens Environment-Induced Failure Prediction?

**Verdict: No — not directly.**

### Why not

ReproLens predicts **environment-induced CI failures**: failures caused by mismatches between the development environment (runtime version, OS, dependency declarations) and the CI environment. Its feature schema consists of:

- `runtime_mismatch`, `runtime_compatible` — derived from comparing dev vs. CI runtime declarations
- `dependency_mismatch`, `dependency_compatible` — derived from declared vs. resolved dependencies
- `os_mismatch`, `os_compatible` — derived from OS/architecture fingerprints
- `config_mismatch`, `config_compatible` — derived from environment variable declarations
- `resource_mismatch`, `resource_sufficient` — derived from resource constraints

GADFPD contains **none of these features**. It has no:
- Runtime version at the time of the run (Node, Python, Java, Ruby)
- OS or runner label
- Workflow YAML content or setup action configuration
- Dev-side environment declarations
- Dependency lock file contents

The `conclusion` target is also not root-cause labelled. A run labelled `failure` could have failed due to a flaky test, a network timeout, a code defect, an environment mismatch, or any other cause. GADFPD provides no mechanism to distinguish environment-induced failures from non-environment failures.

### What GADFPD can support for ReproLens research

| Use | Feasible | Notes |
|---|---|---|
| Baseline commit-metadata failure predictor | ✓ | Train on the 20 pre-execution features; establishes how much predictive signal exists without env features |
| Class imbalance benchmarking | ✓ | 6.56% failure rate in labelled GHA rows; tests SMOTE, class-weight, threshold calibration |
| Temporal generalisation study | ✓ | 2016–2026 span with complete timestamps |
| Cross-dataset gap analysis | ✓ | Compare accuracy on GADFPD (no env features) vs. ReproLens controlled benchmark (env features); quantifies the env-feature contribution |
| Environment-induced failure prediction | ✗ | No env features; no root-cause labels |
| Direct extension of ReproLens feature schema | ✗ | Would require re-extracting runtime/OS/dep info from the 654 repos by commit SHA |

### Potential extension path

If runtime and OS data are required, they can be recovered by: (1) using `commit_sha` and `repo` to retrieve the workflow YAML at that commit via the GitHub API, (2) running `reprolens fingerprint` on the checked-out commit. This would add runtime and environment columns to a subset of the 189,463 GHA rows, but it is a substantial data-collection effort outside the scope of this audit.

---

## 10. Summary Table

| Property | Value |
|---|---|
| File | `final_research_dataset_MASTER.csv` |
| File size | 185.62 MB (194,638,363 bytes) |
| SHA-256 | `b6a89418e39e6144f4ac71496256474c7bc27651e099557fe074d7798da1e73e` |
| Total rows | 303,079 |
| Duplicate rows | 0 |
| Columns | 38 |
| Sub-populations | 2: GHA live (189,463) + TravisTorrent legacy (113,616) |
| Unique repositories | 654 |
| Temporal range | 2016-08-08 to 2026-04-18 |
| Target variable | `conclusion` |
| Failure-class rows | 13,897 (4.59% of total; 6.56% of labelled) |
| Rows with empty conclusion | 91,047 (TravisTorrent legacy) |
| Leakage columns | `duration`, `status`, `updated_at`, `run_started_at`, `created_at` |
| Environment features | None |
| Group split feasible | Marginal (only 31/654 repos have failures) |
| Temporal split feasible | Yes (after filtering to GHA partition) |
| Supports ReproLens env prediction | **No** |
| Supports baseline commit-metadata prediction | **Yes** |
| Licence | CC BY 4.0 |
| Citation | Joshua Faruna, DOI 10.17632/mggwn7rj9f.1 |

---

## 11. Files

```
data/external/gadfpd/
├── final_research_dataset_MASTER.csv   185.6 MB  full dataset
├── gadfpd_master_sample_5mb.csv          5.0 MB  first 5,072 rows (pre-existing sample)
├── README.txt                                     download provenance notes
└── _audit_stats.json                              raw audit statistics (machine-readable)
```

Audit scripts (not part of the application):
```
data/external/
├── _audit_gadfpd_full.py      full streaming audit script
└── _audit_gadfpd_detail.py    detail/breakdown script
```

> **Note:** `data/external/` is untracked and gitignored. The 185.6 MB master file must not be committed to the repository. Add `data/external/` to `.gitignore` before staging if not already present.
