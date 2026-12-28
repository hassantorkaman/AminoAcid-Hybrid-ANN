"""A reproducible imbalanced-classification smoke benchmark using synthetic data only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

FEATURES = [f"feature_{i}" for i in range(1, 8)]
SEED = 16


def synthetic():
    """Generate a deliberately imbalanced fixture; not biological data."""
    x, y = make_classification(
        n_samples=600, n_features=7, n_informative=4, n_redundant=2,
        weights=[0.95, 0.05], random_state=SEED,
    )
    frame = pd.DataFrame(x, columns=FEATURES)
    frame["label"] = y
    return frame


def validated_data(frame, label_col, group_col=None):
    """Validate features, exclude unknown labels and prevent target/group leakage."""
    if label_col in FEATURES or group_col in FEATURES or group_col == label_col:
        raise ValueError("Label/group cannot also be model features")
    needed = FEATURES + [label_col] + ([group_col] if group_col else [])
    missing = [name for name in needed if name not in frame]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    known = frame[label_col].notna()
    work = frame.loc[known, needed].copy()
    labels = pd.to_numeric(work[label_col], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Labels must be 0 or 1; missing labels are excluded")
    y = labels.astype(int).to_numpy()
    x = work[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy()
    if not np.isfinite(x).all():
        raise ValueError("Features must be finite numeric values")
    if len(np.unique(y)) != 2 or np.bincount(y).min() < 5:
        raise ValueError("At least five labeled examples per class required")
    groups = None
    if group_col:
        if work[group_col].isna().any():
            raise ValueError("Each labeled example must have a group ID")
        groups = work[group_col].to_numpy()
    return x, y, groups, int((~known).sum())


def split(x, y, groups):
    """Use a stratified split, or a group-disjoint fold when groups are supplied."""
    idx = np.arange(len(x))
    if groups is None:
        return train_test_split(idx, test_size=0.2, random_state=SEED, stratify=y)
    if len(set(groups)) < 5:
        raise ValueError("At least five independent groups required")
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train, test in folds.split(x, y, groups):
        if len(set(y[train])) == 2 and len(set(y[test])) == 2:
            assert set(groups[train]).isdisjoint(groups[test])
            return train, test
    raise ValueError("No disjoint holdout with both classes; acquire more independent labels")


def models():
    """The train-only scaling and PCA steps live inside the estimator pipelines."""
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "rf_weighted": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=SEED
        ),
        "svm_weighted": Pipeline([
            ("scale", MinMaxScaler()),
            ("model", SVC(class_weight="balanced", random_state=SEED)),
        ]),
        "adaboost": AdaBoostClassifier(n_estimators=100, random_state=SEED),
        "ann_pca": Pipeline([
            ("scale", MinMaxScaler()), ("pca", PCA(n_components=4)),
            ("model", MLPClassifier(hidden_layer_sizes=(32, 16),
                                   max_iter=500, random_state=SEED)),
        ]),
    }


def evaluate(frame, label_col="label", group_col=None):
    x, y, groups, unknown = validated_data(frame, label_col, group_col)
    train, test = split(x, y, groups)
    rows = []
    for name, model in models().items():
        model.fit(x[train], y[train])
        pred = model.predict(x[test])
        score = (model.predict_proba(x[test])[:, 1] if hasattr(model, "predict_proba")
                 else model.decision_function(x[test]))
        rows.append({
            "model": name, "accuracy": float(accuracy_score(y[test], pred)),
            "precision": float(precision_score(y[test], pred, zero_division=0)),
            "recall": float(recall_score(y[test], pred, zero_division=0)),
            "f1": float(f1_score(y[test], pred, zero_division=0)),
            "average_precision": float(average_precision_score(y[test], score)),
            "roc_auc": float(roc_auc_score(y[test], score)),
            "confusion_matrix_labels_0_1": confusion_matrix(
                y[test], pred, labels=[0, 1]
            ).tolist(),
        })
    return {
        "source": "synthetic smoke test ONLY",
        "n_labeled": len(y), "unknown_labels_excluded": unknown,
        "n_train": len(train), "n_test": len(test),
        "test_positive_prevalence": float(y[test].mean()),
        "split": ("group-disjoint" if groups is not None else
                  "stratified row split (exploratory; group dependence not excluded)"),
        "seed": SEED, "metrics": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    result = evaluate(synthetic())
    encoded = json.dumps(result, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
