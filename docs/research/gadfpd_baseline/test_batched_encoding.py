"""
Focused test: batched categorical encoding produces the same values as the
original row-wise implementation, including unseen categories.

Run from the repo root:
    python -m pytest docs/research/gadfpd_baseline/test_batched_encoding.py -v
or directly:
    python docs/research/gadfpd_baseline/test_batched_encoding.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

# Make the experiment script importable without executing main()
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gadfpd_baseline_experiment import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    _encode_column_batched,
)


# ── Reference: original row-wise encoder (copied verbatim from old code) ─────

def _encode_row_original(r: dict, encoders: dict[str, LabelEncoder]) -> list[float]:
    feats = []
    for col in CATEGORICAL_FEATURES:
        val = r[col]
        le = encoders[col]
        if val in le.classes_:
            feats.append(float(le.transform([val])[0]))
        else:
            feats.append(-1.0)
    for col in NUMERIC_FEATURES:
        feats.append(r[col])
    return feats


def _make_records_and_encoders():
    """Return a small synthetic record list and fitted LabelEncoders."""
    # Training vocabulary
    events       = ["push", "pull_request", "schedule", "push", "pull_request"]
    head_branches= ["main", "dev", "main", "feature/x", "main"]
    repos        = ["org/a", "org/b", "org/a", "org/b", "org/c"]

    # Encode on training values
    encoders: dict[str, LabelEncoder] = {}
    for col, vals in zip(
        CATEGORICAL_FEATURES, [events, head_branches, repos]
    ):
        le = LabelEncoder()
        le.fit(vals)
        encoders[col] = le

    # Build records: 3 seen + 2 unseen categories
    records = [
        # seen values
        {"event": "push",         "head_branch": "main",      "repo": "org/a",
         **{c: 0.0 for c in NUMERIC_FEATURES}},
        {"event": "pull_request", "head_branch": "dev",       "repo": "org/b",
         **{c: 1.0 for c in NUMERIC_FEATURES}},
        {"event": "schedule",     "head_branch": "feature/x", "repo": "org/c",
         **{c: 2.0 for c in NUMERIC_FEATURES}},
        # unseen values in every categorical column
        {"event": "workflow_dispatch", "head_branch": "hotfix/y", "repo": "org/z",
         **{c: 3.0 for c in NUMERIC_FEATURES}},
        # mixed: one unseen, two seen
        {"event": "push",         "head_branch": "__UNKNOWN__", "repo": "org/a",
         **{c: 4.0 for c in NUMERIC_FEATURES}},
    ]
    return records, encoders


def _reference_matrix(records, encoders):
    """Build matrix using the original row-wise approach."""
    rows = [_encode_row_original(r, encoders) for r in records]
    return np.array(rows, dtype=np.float64)


def _batched_matrix(records, encoders):
    """Build matrix using the new batched approach (mirrors _build_X in script)."""
    n = len(records)
    ncols = len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES)
    X = np.empty((n, ncols), dtype=np.float64)
    for ci, col in enumerate(CATEGORICAL_FEATURES):
        X[:, ci] = _encode_column_batched([r[col] for r in records], encoders[col])
    offset = len(CATEGORICAL_FEATURES)
    for ni, col in enumerate(NUMERIC_FEATURES):
        X[:, offset + ni] = [r[col] for r in records]
    return X


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_seen_categories_match():
    records, encoders = _make_records_and_encoders()
    ref = _reference_matrix(records[:3], encoders)
    new = _batched_matrix(records[:3], encoders)
    assert np.array_equal(ref, new), (
        f"Seen-category mismatch.\nref:\n{ref}\nnew:\n{new}"
    )


def test_unseen_category_maps_to_minus_one():
    records, encoders = _make_records_and_encoders()
    # Row index 3 has all unseen categorical values
    new = _batched_matrix(records[3:4], encoders)
    for ci in range(len(CATEGORICAL_FEATURES)):
        assert new[0, ci] == -1.0, (
            f"Column {ci} ({CATEGORICAL_FEATURES[ci]}): expected -1.0 for unseen "
            f"value, got {new[0, ci]}"
        )


def test_mixed_seen_unseen_matches_reference():
    records, encoders = _make_records_and_encoders()
    # Row index 4: event='push' (seen), head_branch='__UNKNOWN__' (unseen), repo='org/a' (seen)
    ref = _reference_matrix(records[4:5], encoders)
    new = _batched_matrix(records[4:5], encoders)
    assert np.array_equal(ref, new), (
        f"Mixed seen/unseen mismatch.\nref:\n{ref}\nnew:\n{new}"
    )


def test_full_set_matches_reference():
    records, encoders = _make_records_and_encoders()
    ref = _reference_matrix(records, encoders)
    new = _batched_matrix(records, encoders)
    assert np.array_equal(ref, new), (
        f"Full-set mismatch.\nref:\n{ref}\nnew:\n{new}"
    )


def test_numeric_features_preserved():
    records, encoders = _make_records_and_encoders()
    new = _batched_matrix(records, encoders)
    offset = len(CATEGORICAL_FEATURES)
    for i, rec in enumerate(records):
        for ni, col in enumerate(NUMERIC_FEATURES):
            expected = rec[col]
            got = new[i, offset + ni]
            assert got == expected, (
                f"Row {i}, numeric col {col!r}: expected {expected}, got {got}"
            )


def test_output_dtype_is_float64():
    records, encoders = _make_records_and_encoders()
    new = _batched_matrix(records, encoders)
    assert new.dtype == np.float64, f"Expected float64, got {new.dtype}"


def test_output_shape():
    records, encoders = _make_records_and_encoders()
    new = _batched_matrix(records, encoders)
    expected_cols = len(CATEGORICAL_FEATURES) + len(NUMERIC_FEATURES)
    assert new.shape == (len(records), expected_cols), (
        f"Expected shape ({len(records)}, {expected_cols}), got {new.shape}"
    )


# ── Standalone runner ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_seen_categories_match,
        test_unseen_category_maps_to_minus_one,
        test_mixed_seen_unseen_matches_reference,
        test_full_set_matches_reference,
        test_numeric_features_preserved,
        test_output_dtype_is_float64,
        test_output_shape,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
