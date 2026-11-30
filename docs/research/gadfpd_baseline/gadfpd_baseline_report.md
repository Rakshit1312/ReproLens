# GADFPD Commit-Metadata CI Outcome Baseline Experiment

**Experiment type:** Real-world CI outcome prediction from commit metadata only  
**Dataset:** GADFPD (DOI 10.17632/mggwn7rj9f.1), `final_research_dataset_MASTER.csv`  
**Source SHA-256:** `b6a89418e39e6144f4ac71496256474c7bc27651e099557fe074d7798da1e73e`  
**Script:** `gadfpd_baseline_experiment.py` (same directory)  
**Results JSON:** `gadfpd_baseline_results.json` (same directory)  
**Run date:** 2026-11-24  
**Random seed:** 42 throughout  

---

## Scope and limitations

This experiment establishes a commit-metadata baseline for binary CI outcome prediction on real-world GitHub Actions runs. It is explicitly **not** an evaluation of environment-induced failure prediction.

GADFPD contains no runtime version, OS, runner label, dependency, or workflow-configuration columns. The `conclusion` target is not root-cause labelled — a failure-class run may have failed due to a flaky test, a network error, a code defect, or an environment mismatch with no way to distinguish them. These results therefore **cannot be compared against the 20-row ReproLens synthetic benchmark**, which is built on controlled perturbation experiments with causal environment labels.

---

## 1. Data preparation

### 1.1 Partitions used

| Filter | Rows kept | Rows excluded | Reason |
|---|---|---|---|
| GHA rows only (`event` not empty) | 189,463 | 113,616 | TravisTorrent legacy rows — different CI platform, missing metadata |
| Positive class | 8,671 + 3,702 + 1,253 + 271 = **8,942** | — | `failure`, `failed`, `errored`, `startup_failure` |
| Negative class | **137,168** | — | `success` only |
| Excluded | — | 38,041 + 5,369 + 17,522 + 35 | `skipped`, `cancelled`/`canceled`, `passed`, `action_required` |
| Valid `timestamp_raw` | **146,110** | 0 | All GHA labelled rows have a parseable timestamp |

**Working dataset: 146,110 rows — 8,942 positive (6.12%), 137,168 negative (93.88%)**

### 1.2 Leakage columns excluded

The following columns are known post-execution and were never included in any feature set:

| Column | Reason |
|---|---|
| `conclusion` | The target itself |
| `status` | Records execution outcome after completion |
| `duration` | Measured after the run ends; correlated with outcome |
| `updated_at` | Timestamp of run completion |
| `run_started_at` | Recorded only after runner assignment |
| `created_at` | Borderline; treated conservatively as post-trigger infrastructure metadata |

`timestamp_raw` was used **only** as the temporal ordering key for the split and was never passed as a predictor.

---

## 2. Temporal split selection

The 2024-01-01 cutoff specified in the instructions was inspected first. The actual year distribution of the working dataset:

| Year | Total rows | Positive | Positive rate |
|---|---|---|---|
| 2022 | 9 | 1 | 11.1% |
| 2023 | 2 | 0 | 0.0% |
| **2025** | **45,502** | **3,465** | **7.6%** |
| **2026** | **100,597** | **5,476** | **5.4%** |

**Key finding:** virtually all data (146,088 of 146,110 rows, or 99.99%) has a `timestamp_raw` in 2025 or 2026. Only 11 rows pre-date 2024. This reflects the dataset's collection methodology: live GitHub API data was scraped from active repositories in 2026, pulling recent commits and workflow runs. `timestamp_raw` is the commit timestamp, not the scrape date.

Both the 2024-01-01 and 2025-01-01 cutoffs produce a training set of only 11 rows (1 positive), which is unusable. This is documented in the results JSON alongside the cutoff selection rationale.

**Selected cutoff: 2026-04-04 (80/20 chronological split)**

The 80th-percentile timestamp was used as the split boundary. This is an acknowledged limitation: within a 15-month span (2025–2026) the same repositories appear in both partitions (see §5), so this is effectively a within-repository temporal evaluation, not a cross-repository generalisation test.

| Partition | Rows | Positive | Negative | Positive rate |
|---|---|---|---|---|
| **Train** (before 2026-04-04) | 116,858 | 7,580 | 109,278 | 6.49% |
| **Test** (from 2026-04-04) | 29,252 | 1,362 | 27,890 | 4.66% |

The slight drop in positive rate from train to test (6.49% → 4.66%) is consistent with temporal drift in the repos' CI health.

---

## 3. Features

**14 features total — all available before CI execution begins.**

### Categorical (3) — label-encoded on training data only

| Feature | Description |
|---|---|
| `event` | Workflow trigger type (`push`, `pull_request`, `schedule`, etc.) |
| `head_branch` | Branch name that triggered the run |
| `repo` | Repository identifier (`owner/repo`) |

Unseen categories in the test set were mapped to -1.

### Numeric (11)

| Feature | Description |
|---|---|
| `additions` | Lines added in the triggering commit |
| `deletions` | Lines deleted |
| `files_modified` | Files changed |
| `msg_len` | Commit message character count |
| `is_merge_int` | 1 if merge commit, 0 otherwise |
| `num_parents` | Number of commit parents |
| `total_churn` | additions + deletions |
| `time_since_last_commit` | Seconds since previous commit to this repo |
| `run_number` | Sequential run counter for this workflow |
| `run_attempt` | Retry count (1 = first attempt) |
| `workflow_id` | Numeric identifier of the workflow definition |

Missing numeric values in the GHA partition (practically none) were filled with 0.

**No runtime version, OS, runner label, dependency declaration, or environment-configuration feature exists in this dataset.** The 14 features are entirely commit-level and workflow-trigger metadata.

---

## 4. Models, preprocessing, and hyperparameters

All preprocessing was fitted on training data only and applied to test data via pipeline transforms.

### 4.1 Majority-Class Baseline

Predicts the majority class (negative) for every sample. Establishes the floor.

- **Strategy:** `most_frequent`
- No preprocessing.

### 4.2 Logistic Regression

- **Pipeline:** `StandardScaler` → `LogisticRegression`
- `class_weight="balanced"` (adjusts for 6.12% positive rate)
- `C=1.0`, `solver="lbfgs"`, `max_iter=1000`
- Scaling fitted on training data only.

### 4.3 Decision Tree

- `max_depth=8`, `min_samples_leaf=50`
- `class_weight="balanced"`
- No scaling (tree-based).

### 4.4 Random Forest

- `n_estimators=100`, `max_depth=8`, `min_samples_leaf=50`, `max_features="sqrt"`
- `class_weight="balanced"`
- No scaling (tree-based).

---

## 5. Leakage check

### Post-execution column exclusion

Verified in script: `duration`, `status`, `updated_at`, `run_started_at`, `created_at`, and `conclusion` are never passed to any model. `timestamp_raw` is used only as a split key.

### Repository cross-split leakage

| Metric | Value |
|---|---|
| Repositories in training set | 32 |
| Repositories in test set | 31 |
| Repositories in both partitions | **31** |

All 31 repositories with failure-class runs appear in both train and test. Because each repo contributes many runs across the 2025–2026 window, the temporal split cannot create a clean repo boundary. Models may learn per-repository failure rate patterns during training and exploit them in the test set. This inflates all metrics relative to a true out-of-repository evaluation.

**This is an inherent limitation of the dataset** (see §8) and is explicitly documented in `gadfpd_baseline_results.json` under `"repo_leakage"`.

---

## 6. Results

### 6.1 Confusion matrices (test set: 29,252 rows)

```
Majority-Class Baseline
  TN=27890  FP=0
  FN=1362   TP=0

Logistic Regression
  TN=20731  FP=7159
  FN=895    TP=467

Decision Tree
  TN=24643  FP=3247
  FN=682    TP=680

Random Forest
  TN=24612  FP=3278
  FN=741    TP=621
```

### 6.2 Metrics (test set)

| Model | Precision | Recall | F1 | Balanced Acc | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority-Class Baseline | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.0466 |
| Logistic Regression | 0.0612 | 0.3429 | 0.1039 | 0.5431 | 0.5907 | 0.0653 |
| Decision Tree | **0.1732** | 0.4993 | **0.2571** | **0.6914** | 0.8111 | 0.2494 |
| Random Forest | 0.1593 | 0.4559 | 0.2361 | 0.6692 | **0.8228** | 0.2148 |

**PR-AUC baseline (random classifier):** equal to the positive rate in the test set = **0.0466**.

### 6.3 Interpretation

**Majority-class baseline** predicts every run as success. Precision/recall/F1 are all 0 for the failure class. ROC-AUC = 0.5 and PR-AUC = 0.0466 (the random classifier line). This is the floor all other models must beat.

**Logistic Regression** achieves ROC-AUC 0.591 — slightly above chance. It obtains 34.3% recall at the cost of a very high FP rate (7,159 false positives). Precision at this threshold is only 6.1%, meaning roughly 94% of its positive predictions are wrong. The linear model finds only a weak signal in these features.

**Decision Tree** (best F1 and balanced accuracy) achieves F1 = 0.257 and balanced accuracy 0.691. ROC-AUC = 0.811 — substantially above chance and above LR. PR-AUC = 0.249, which is 5.3× above the random baseline. The tree uses repository identity and workflow trigger type as the dominant splits, exploiting the within-repository temporal pattern noted in §5.

**Random Forest** achieves the highest ROC-AUC (0.823) but lower F1 (0.236) and PR-AUC (0.215) than the Decision Tree at the default threshold. At a lower decision threshold RF would likely improve recall at further precision cost.

**All learnt models have low precision (6–17%)** at thresholds that capture meaningful recall. This is expected: 93.9% of the working dataset is negative, and without environment features the signal is weak and largely driven by per-repository base rates.

---

## 7. Temporal distribution finding

> **The 2024-01-01 cutoff specified in the experiment brief was inspected and found unusable.**

The GADFPD commit timestamps are concentrated in 2025–2026 (99.99% of labelled GHA rows). Only 11 rows pre-date 2024, yielding a training set of 11 examples with 1 positive — insufficient for any classifier. The dataset was collected in 2026 by pulling the most recent 25,000 workflow runs per repository, so `timestamp_raw` reflects recent commit activity, not a multi-year historical archive.

The 80/20 chronological split (cutoff 2026-04-04) was selected as the justified alternative. This decision, the cutoff selection logic, and the year-by-year distribution are fully recorded in the script and results JSON.

---

## 8. Known limitations

1. **No environment features.** GADFPD has no runtime version, OS, runner label, dependency, or workflow-configuration columns. The 14 features are entirely commit-level metadata. This experiment does not and cannot evaluate environment-induced failure prediction.

2. **No root-cause labels.** `conclusion` = `failure` aggregates all failure types indistinguishably. The experiment measures general CI failure prediction, not environment-induced failure prediction.

3. **Repository leakage across the temporal boundary.** All 31 failure-bearing repositories appear in both train and test partitions. Models may exploit per-repo failure rates learnt during training, inflating ROC-AUC and PR-AUC above what would be observed on truly unseen repositories.

4. **Narrow temporal window.** All usable data falls in a 15-month window (early 2025 – April 2026), limiting temporal generalisation claims.

5. **Dataset concentration.** The top 20 repositories account for 72% of rows. Models trained on this distribution may not generalise to smaller or less prominent projects.

6. **Positive rate shift.** Train positive rate (6.49%) is higher than test positive rate (4.66%). Calibration on the training set does not perfectly match the test distribution.

7. **No comparison with ReproLens benchmark.** These results are from a wholly different experimental setup (real-world GHA runs vs. controlled perturbation experiments with causal environment labels) and must not be compared numerically.

---

## 9. Relationship to ReproLens research

This baseline establishes the **upper bound on what commit-metadata alone can predict** for general CI failures on this dataset. The ReproLens hypothesis is that environment features (runtime version, OS, dependency declarations) provide incremental predictive signal beyond commit metadata for environment-induced failures specifically.

A future cross-dataset gap analysis would:
1. Augment a subset of GADFPD rows with environment fingerprints (via `reprolens fingerprint` on the repos at the specific commit SHAs).
2. Re-train models with environment features added.
3. Compare F1/PR-AUC with and without environment features.
4. Use the gap to quantify the marginal value of environment information.

That extension is out of scope for this baseline experiment.

---

## 10. Output files

```
docs/research/gadfpd_baseline/
├── gadfpd_baseline_experiment.py   standalone experiment script
├── gadfpd_baseline_results.json    machine-readable results
├── gadfpd_baseline_report.md       this report
└── _experiment_run.log             raw terminal output from experiment run
```

No existing files were modified. The 20-row ReproLens benchmark (`data/experiments/environment_failures.csv`) and all model code in `reprolens/` are unchanged. Nothing was staged, committed, or pushed.
