"""Repeated runs (mean ± SD) and feature-family ablation for the report.

    python docs/research/repeated_runs/repeated_runs_ablation.py [--skip-gadfpd]

Experiment A (controlled benchmark, 20 examples): the published result uses
one stratified 75/25 split (random_state 42). Here the same protocol is
repeated over 10 stratified splits (seeds 0-9; the split seed is also the
model seed) and each metric is reported as mean ± sample standard deviation.
The ablation re-trains Logistic Regression and the Decision Tree on the same
10 splits with: all ten features, mismatch-only, compatibility-only, and
leave-one-family-out.

Experiment B (GADFPD): the chronological split is fixed by design, so only
model randomness can vary; Decision Tree and Random Forest are re-fitted with
seeds 42, 43 and 44 (Logistic Regression and the majority baseline are
deterministic on a fixed split).

Writes results.json next to this script.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

from reprolens.baseline import predict_baseline  # noqa: E402
from reprolens.predictor import FEATURE_COLUMNS, load_dataset  # noqa: E402

SEEDS_A = list(range(10))
SEEDS_B = [42, 43, 44]
FAMILIES = {
    "runtime": ["runtime_mismatch", "runtime_compatible"],
    "dependency": ["dependency_mismatch", "dependency_compatible"],
    "os": ["os_mismatch", "os_compatible"],
    "configuration": ["config_mismatch", "config_compatible"],
    "resources": ["resource_mismatch", "resource_sufficient"],
}
MISMATCH = [c for c in FEATURE_COLUMNS if c.endswith("_mismatch")]
COMPATIBILITY = [c for c in FEATURE_COLUMNS if not c.endswith("_mismatch")]


def _metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def _summary(runs):
    out = {}
    for key in runs[0]:
        values = [run[key] for run in runs]
        out[key] = {
            "mean": round(statistics.mean(values), 4),
            "sd": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "runs": [round(v, 4) for v in values],
        }
    return out


def _models(seed):
    return {
        "Logistic Regression": LogisticRegression(random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed, max_depth=4),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, max_depth=5),
    }


def experiment_a():
    rows = load_dataset()
    y = [row["environment_failure"] for row in rows]
    per_model = {name: [] for name in [*_models(0), "Rule-Based Baseline"]}
    variants = {
        "All ten features": FEATURE_COLUMNS,
        "Mismatch-only (5)": MISMATCH,
        "Compatibility-only (5)": COMPATIBILITY,
        **{f"Without {family}": [c for c in FEATURE_COLUMNS if c not in cols] for family, cols in FAMILIES.items()},
    }
    ablation = {model: {variant: [] for variant in variants} for model in ("Logistic Regression", "Decision Tree")}

    for seed in SEEDS_A:
        rows_train, rows_test, y_train, y_test = train_test_split(
            rows, y, test_size=0.25, random_state=seed, stratify=y
        )
        X_train = [[r[c] for c in FEATURE_COLUMNS] for r in rows_train]
        X_test = [[r[c] for c in FEATURE_COLUMNS] for r in rows_test]
        for name, model in _models(seed).items():
            model.fit(X_train, y_train)
            per_model[name].append(_metrics(y_test, model.predict(X_test)))
        per_model["Rule-Based Baseline"].append(
            _metrics(y_test, [predict_baseline(r) for r in rows_test])
        )
        for model_name in ablation:
            for variant, cols in variants.items():
                model = _models(seed)[model_name]
                model.fit([[r[c] for c in cols] for r in rows_train], y_train)
                ablation[model_name][variant].append(
                    _metrics(y_test, model.predict([[r[c] for c in cols] for r in rows_test]))
                )

    return {
        "protocol": "10 stratified 75/25 splits of the 20-example benchmark (seeds 0-9); "
                    "mean and sample standard deviation over the 10 test sets of 5 examples",
        "seeds": SEEDS_A,
        "models": {name: _summary(runs) for name, runs in per_model.items()},
        "ablation": {
            model: {variant: _summary(runs) for variant, runs in results.items()}
            for model, results in ablation.items()
        },
        "variants": {name: cols for name, cols in variants.items()},
    }


def experiment_b():
    sys.path.insert(0, str(ROOT / "docs" / "research" / "gadfpd_baseline"))
    import gadfpd_baseline_experiment as g  # noqa: E402

    records = g.load_dataset()
    cutoff = g.choose_cutoff(records)
    X_train, y_train, X_test, y_test, *_ = g.build_matrices(records, cutoff)
    runs = {"Decision Tree": [], "Random Forest": []}
    for seed in SEEDS_B:
        models = {
            "Decision Tree": DecisionTreeClassifier(
                class_weight="balanced", max_depth=8, min_samples_leaf=50, random_state=seed),
            "Random Forest": RandomForestClassifier(
                n_estimators=50, class_weight="balanced", max_depth=6, min_samples_leaf=100,
                max_features="sqrt", random_state=seed, n_jobs=1),
        }
        for name, model in models.items():
            model.fit(X_train, y_train)
            result = g.evaluate(name, model, X_test, y_test)
            runs[name].append({k: float(result[k]) for k in
                               ("precision", "recall", "f1", "balanced_accuracy", "roc_auc", "pr_auc")})
    return {
        "protocol": "fixed chronological 80/20 split (cutoff from the original experiment); "
                    "models re-fitted with seeds 42, 43, 44",
        "seeds": SEEDS_B,
        "cutoff": str(cutoff),
        "test_rows": int(len(y_test)),
        "models": {name: _summary(r) for name, r in runs.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-gadfpd", action="store_true")
    args = parser.parse_args()
    out = {"experiment_a": experiment_a()}
    if not args.skip_gadfpd:
        out["experiment_b"] = experiment_b()
    path = Path(__file__).with_name("results.json")
    path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
