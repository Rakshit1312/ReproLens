"""
GADFPD Commit-Metadata CI Outcome Baseline Experiment
======================================================
Standalone, reproducible experiment that trains four classifiers on the
GitHub Actions partition of the GADFPD dataset and evaluates them on a
chronological hold-out set.

Important constraints (read docs/research/gadfpd_audit.md before modifying):
  - Uses ONLY the 189,463 GHA records (event column not empty).
  - Positive class: failure, failed, errored, startup_failure.
  - Negative class: success only.
  - Excludes: skipped, cancelled, canceled, passed, action_required, empty.
  - Post-execution leakage columns EXCLUDED from features:
      duration, status, updated_at, run_started_at, created_at.
  - timestamp_raw used ONLY for chronological split, never as a predictor.
  - Does NOT evaluate environment-induced failures (no such features exist).
  - Does NOT compare against the 20-row ReproLens synthetic benchmark.
  - Does NOT modify any existing ReproLens model or benchmark files.

Random seed: 42 throughout.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# ── Paths ────────────────────────────────────────────────────────────────────

REPO_ROOT   = Path(__file__).resolve().parents[3]
CSV_PATH    = REPO_ROOT / "data/external/gadfpd/final_research_dataset_MASTER.csv"
OUT_DIR     = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "gadfpd_baseline_results.json"

RANDOM_SEED = 42

# ── Constants ────────────────────────────────────────────────────────────────

POSITIVE_LABELS = frozenset({"failure", "failed", "errored", "startup_failure"})
NEGATIVE_LABELS = frozenset({"success"})
EXCLUDE_LABELS  = frozenset({"skipped", "cancelled", "canceled", "passed",
                              "action_required", ""})

# Post-execution leakage columns – never used as features
LEAKAGE_COLS = frozenset({
    "conclusion", "status", "duration", "updated_at",
    "run_started_at", "created_at",
})

# Temporal split cutoff: initially inspect 2024-01-01; adjust if class counts
# are insufficient (< 50 positives in test set).
INITIAL_CUTOFF = datetime(2024, 1, 1, tzinfo=timezone.utc)

# Columns used as categorical features (will be label-encoded)
CATEGORICAL_FEATURES = ["event", "head_branch", "repo"]

# Columns used as numeric features
NUMERIC_FEATURES = [
    "additions",
    "deletions",
    "files_modified",
    "msg_len",
    "is_merge_int",        # derived: int(is_merge == 'True')
    "num_parents",
    "total_churn",
    "time_since_last_commit",
    "run_number",
    "run_attempt",
    "workflow_id",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# ── Helpers ──────────────────────────────────────────────────────────────────

def _parse_ts(s: str) -> datetime | None:
    if not s:
        return None
    s = s.strip().replace(" ", "T")
    for fmt in (
        "%Y-%m-%dT%H:%M:%S%z",
        "%Y-%m-%dT%H:%M:%S.%f%z",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
    ):
        try:
            return datetime.strptime(s[:26], fmt)
        except ValueError:
            pass
    return None


def _safe_float(v: str, default: float = 0.0) -> float:
    try:
        return float(v)
    except (ValueError, TypeError):
        return default


def _encode_label(val: str) -> int | None:
    v = val.strip()
    if v in POSITIVE_LABELS:
        return 1
    if v in NEGATIVE_LABELS:
        return 0
    return None  # exclude


# ── Step 1: Load and filter ──────────────────────────────────────────────────

def load_dataset():
    print(f"Loading {CSV_PATH} ...")
    if not CSV_PATH.exists():
        sys.exit(f"ERROR: CSV not found at {CSV_PATH}")

    rows_loaded = 0
    rows_gha    = 0
    rows_labelled = 0

    records = []  # list of dicts with parsed values

    with open(CSV_PATH, encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows_loaded += 1

            # --- GHA filter: event must be non-empty ---
            event = row.get("event", "").strip()
            if not event:
                continue
            rows_gha += 1

            # --- Label filter ---
            label = _encode_label(row.get("conclusion", ""))
            if label is None:
                continue
            rows_labelled += 1

            # --- Timestamp (for split only) ---
            ts = _parse_ts(row.get("timestamp_raw", ""))
            if ts is None:
                continue  # no temporal key — skip (should be 0 in GHA partition)

            # --- Categorical features ---
            head_branch = row.get("head_branch", "").strip() or "__MISSING__"
            repo        = row.get("repo", "").strip() or "__MISSING__"

            # --- Numeric features (use 0 for missing within GHA partition,
            #     which should be rare) ---
            is_merge_raw = row.get("is_merge", "").strip().lower()
            is_merge_int = 1 if is_merge_raw == "true" else 0

            rec = {
                # metadata (not features)
                "ts":   ts,
                "repo": repo,
                "y":    label,
                # categorical
                "event":       event,
                "head_branch": head_branch,
                # numeric
                "additions":               _safe_float(row.get("additions")),
                "deletions":               _safe_float(row.get("deletions")),
                "files_modified":          _safe_float(row.get("files_modified")),
                "msg_len":                 _safe_float(row.get("msg_len")),
                "is_merge_int":            float(is_merge_int),
                "num_parents":             _safe_float(row.get("num_parents")),
                "total_churn":             _safe_float(row.get("total_churn")),
                "time_since_last_commit":  _safe_float(row.get("time_since_last_commit")),
                "run_number":              _safe_float(row.get("run_number")),
                "run_attempt":             _safe_float(row.get("run_attempt")),
                "workflow_id":             _safe_float(row.get("workflow_id")),
            }
            records.append(rec)

            if rows_loaded % 50000 == 0:
                print(f"  ... {rows_loaded:,} rows read", flush=True)

    print(f"  Total rows in file:            {rows_loaded:,}")
    print(f"  GHA rows (event not empty):    {rows_gha:,}")
    print(f"  Labelled (pos+neg only):       {rows_labelled:,}")
    print(f"  With valid timestamp:          {len(records):,}")
    return records


# ── Step 2: Inspect temporal distribution and choose cutoff ──────────────────

def choose_cutoff(records: list[dict]) -> datetime:
    # Sort chronologically
    records.sort(key=lambda r: r["ts"])
    total = len(records)
    pos   = sum(r["y"] for r in records)

    # Inspect year-by-year counts
    print("\n-- Temporal distribution (year, total, positive) --")
    year_total: Counter = Counter()
    year_pos:   Counter = Counter()
    for r in records:
        yr = r["ts"].year
        year_total[yr] += 1
        year_pos[yr]   += r["y"]
    for yr in sorted(year_total):
        print(f"  {yr}  total={year_total[yr]:6,}  pos={year_pos[yr]:5,}  "
              f"({year_pos[yr]*100/year_total[yr]:.2f}%)")

    # Inspect proposed cutoffs: 2024-01-01 and 2025-01-01
    for cutoff_dt in (
        datetime(2024, 1, 1, tzinfo=timezone.utc),
        datetime(2025, 1, 1, tzinfo=timezone.utc),
    ):
        train = [r for r in records if r["ts"] < cutoff_dt]
        test  = [r for r in records if r["ts"] >= cutoff_dt]
        pos_train = sum(r["y"] for r in train)
        pos_test  = sum(r["y"] for r in test)
        print(f"\n  Cutoff {cutoff_dt.date()}: "
              f"train={len(train):,} (pos={pos_train:,}), "
              f"test={len(test):,} (pos={pos_test:,})")
        if pos_test >= 50 and len(test) >= 200:
            if pos_train >= 100:
                return cutoff_dt

    # Fallback: use 80/20 chronological split
    idx = int(total * 0.8)
    fallback = records[idx]["ts"]
    fallback_dt = fallback.replace(microsecond=0)
    print(f"\n  Falling back to 80/20 chronological split at {fallback_dt}")
    return fallback_dt


# ── Step 3: Build feature matrices ───────────────────────────────────────────

def _encode_column_batched(
    values: list[str],
    le: LabelEncoder,
) -> np.ndarray:
    """Encode a column of categorical strings in one vectorised pass.

    Uses np.searchsorted against the sorted le.classes_ array, which is
    equivalent to le.transform() for known values but avoids per-row Python
    overhead. Unseen values are mapped to -1, matching the previous row-wise
    behaviour.

    Returns a float64 array of length len(values).
    """
    classes = le.classes_          # sorted ndarray of str
    arr     = np.asarray(values)   # object array of str

    # np.searchsorted gives the insertion index; values that match exactly
    # satisfy classes[idx] == arr[i]. Values absent from classes_ either fall
    # out-of-range or land on a neighbour — both cases are caught below.
    idx     = np.searchsorted(classes, arr)

    # Clip to valid index range before comparison to avoid out-of-bounds read.
    clipped = np.clip(idx, 0, len(classes) - 1)
    known   = classes[clipped] == arr          # boolean mask: True = seen

    result  = np.where(known, clipped.astype(np.float64), -1.0)
    return result


def build_matrices(records: list[dict], cutoff: datetime):
    train_recs = [r for r in records if r["ts"] < cutoff]
    test_recs  = [r for r in records if r["ts"] >= cutoff]

    # Fit label encoders on TRAINING data only
    cat_encoders: dict[str, LabelEncoder] = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        train_vals = [r[col] for r in train_recs]
        le.fit(train_vals)
        cat_encoders[col] = le

    def _build_X(recs: list[dict]) -> np.ndarray:
        n = len(recs)
        ncols = len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES)
        X = np.empty((n, ncols), dtype=np.float64)

        # Categorical columns: one batched pass per column
        for ci, col in enumerate(CATEGORICAL_FEATURES):
            vals = [r[col] for r in recs]
            X[:, ci] = _encode_column_batched(vals, cat_encoders[col])

        # Numeric columns: one batched pass per column
        offset = len(CATEGORICAL_FEATURES)
        for ni, col in enumerate(NUMERIC_FEATURES):
            X[:, offset + ni] = [r[col] for r in recs]

        return X

    X_train = _build_X(train_recs)
    y_train = np.array([r["y"] for r in train_recs], dtype=np.int32)
    X_test  = _build_X(test_recs)
    y_test  = np.array([r["y"] for r in test_recs],  dtype=np.int32)

    return X_train, y_train, X_test, y_test, cat_encoders, train_recs, test_recs


# ── Step 4: Evaluate a fitted model ──────────────────────────────────────────

def evaluate(name: str, model, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    y_pred = model.predict(X_test)

    # Probability estimates for AUC (not all models return probabilities)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        df = model.decision_function(X_test)
        y_prob = (df - df.min()) / (df.max() - df.min() + 1e-12)
    else:
        y_prob = y_pred.astype(float)

    cm = confusion_matrix(y_test, y_pred).tolist()
    prec  = float(precision_score(y_test, y_pred, zero_division=0))
    rec   = float(recall_score(y_test, y_pred, zero_division=0))
    f1    = float(f1_score(y_test, y_pred, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))

    # AUC metrics require both classes present
    pos_in_test = int(y_test.sum())
    if pos_in_test > 0 and pos_in_test < len(y_test):
        roc  = float(roc_auc_score(y_test, y_prob))
        pr   = float(average_precision_score(y_test, y_prob))
    else:
        roc, pr = None, None

    return {
        "model":             name,
        "precision":         round(prec, 4),
        "recall":            round(rec, 4),
        "f1":                round(f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "roc_auc":           round(roc, 4) if roc is not None else None,
        "pr_auc":            round(pr, 4) if pr is not None else None,
        "confusion_matrix":  cm,
        "predicted_positive": int(y_pred.sum()),
        "actual_positive":    int(y_test.sum()),
        "test_total":         int(len(y_test)),
    }


# ── Step 5: Cross-split repo leakage check ───────────────────────────────────

def repo_leakage_check(train_recs: list[dict], test_recs: list[dict]) -> dict:
    train_repos = {r["repo"] for r in train_recs}
    test_repos  = {r["repo"] for r in test_recs}
    shared = train_repos & test_repos
    return {
        "train_repos":  len(train_repos),
        "test_repos":   len(test_repos),
        "shared_repos": len(shared),
        "note": (
            f"{len(shared)} repositories appear in both train and test partitions "
            "because a temporal split cannot isolate repositories completely. "
            "Models may exploit per-repo patterns learned during training."
        ),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("GADFPD Commit-Metadata CI Outcome Baseline Experiment")
    print("=" * 70)
    print(f"Source: {CSV_PATH}")
    print(f"Output: {OUT_DIR}")
    print(f"Random seed: {RANDOM_SEED}")
    print()

    # 1. Load
    records = load_dataset()
    if not records:
        sys.exit("ERROR: No usable records after filtering.")

    pos_total = sum(r["y"] for r in records)
    neg_total = len(records) - pos_total
    print(f"\nFiltered dataset: {len(records):,} rows  "
          f"(positive={pos_total:,}, negative={neg_total:,}, "
          f"rate={pos_total*100/len(records):.2f}%)")

    # 2. Choose cutoff
    cutoff = choose_cutoff(records)
    print(f"\nSelected temporal cutoff: {cutoff.date()}")

    # 3. Build matrices
    X_train, y_train, X_test, y_test, cat_encoders, train_recs, test_recs = \
        build_matrices(records, cutoff)

    pos_train = int(y_train.sum())
    neg_train = len(y_train) - pos_train
    pos_test  = int(y_test.sum())
    neg_test  = len(y_test) - pos_test

    print(f"\nTrain: {len(y_train):,}  (pos={pos_train:,}, neg={neg_train:,})")
    print(f"Test:  {len(y_test):,}  (pos={pos_test:,}, neg={neg_test:,})")

    if pos_test == 0:
        sys.exit("ERROR: No positive-class examples in test set. "
                 "Adjust cutoff date.")

    # 4. Leakage check
    leakage = repo_leakage_check(train_recs, test_recs)
    print(f"\nRepo leakage: {leakage['shared_repos']} shared repos "
          f"({leakage['train_repos']} train, {leakage['test_repos']} test)")

    # 5. Fit and evaluate models
    # Scaling is fitted on training data only via Pipeline
    models = {
        "Majority-Class Baseline": DummyClassifier(
            strategy="most_frequent", random_state=RANDOM_SEED
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=RANDOM_SEED,
                solver="lbfgs",
                C=1.0,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            max_depth=8,
            min_samples_leaf=50,
            random_state=RANDOM_SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=50,
            class_weight="balanced",
            max_depth=6,
            min_samples_leaf=100,
            max_features="sqrt",
            random_state=RANDOM_SEED,
            n_jobs=1,
        ),
    }

    results_list = []
    for name, model in models.items():
        print(f"\nFitting: {name} ...", flush=True)
        model.fit(X_train, y_train)
        result = evaluate(name, model, X_test, y_test)
        results_list.append(result)
        cm = result["confusion_matrix"]
        print(f"  Confusion matrix (TN FP / FN TP): "
              f"{cm[0][0]} {cm[0][1]} / {cm[1][0]} {cm[1][1]}")
        print(f"  Precision={result['precision']:.4f}  "
              f"Recall={result['recall']:.4f}  "
              f"F1={result['f1']:.4f}  "
              f"BalAcc={result['balanced_accuracy']:.4f}  "
              f"ROC-AUC={result['roc_auc']}  "
              f"PR-AUC={result['pr_auc']}")

    # 6. Feature list (for documentation)
    feature_names = ALL_FEATURES

    # 7. Save JSON results
    output = {
        "experiment": "GADFPD Commit-Metadata CI Outcome Baseline",
        "source_file": str(CSV_PATH),
        "source_sha256": "b6a89418e39e6144f4ac71496256474c7bc27651e099557fe074d7798da1e73e",
        "random_seed": RANDOM_SEED,
        "positive_labels": sorted(POSITIVE_LABELS),
        "negative_labels": sorted(NEGATIVE_LABELS),
        "excluded_labels": sorted(EXCLUDE_LABELS),
        "leakage_columns_excluded": sorted(LEAKAGE_COLS),
        "feature_names": feature_names,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "temporal_cutoff": str(cutoff.date()),
        "train": {
            "rows": int(len(y_train)),
            "positive": pos_train,
            "negative": neg_train,
            "positive_rate": round(pos_train / len(y_train), 4),
        },
        "test": {
            "rows": int(len(y_test)),
            "positive": pos_test,
            "negative": neg_test,
            "positive_rate": round(pos_test / len(y_test), 4),
        },
        "repo_leakage": leakage,
        "results": results_list,
        "limitations": [
            "GADFPD has no runtime version, OS, dependency, or workflow-configuration columns.",
            "conclusion is not root-cause labelled; failures include flaky tests, network errors, code defects, and environment mismatches indistinguishably.",
            "Same repositories appear in both train and test partitions (temporal split cannot isolate repos).",
            "Only 31 of 654 repositories have any failure-class run.",
            "These results do NOT evaluate environment-induced failure prediction.",
            "These results MUST NOT be compared directly against the 20-row ReproLens synthetic benchmark.",
        ],
    }

    RESULTS_JSON.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nResults saved to: {RESULTS_JSON}")
    print("Done.")
    return output


if __name__ == "__main__":
    main()
