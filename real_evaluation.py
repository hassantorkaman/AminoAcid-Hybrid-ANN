"""Independent benchmark of observed positive-vs-zero-coded labels.

Zeros in the historical merged CSV include previously unlabelled rows, so
these results do not establish true negatives or disease-prediction validity.
"""
import argparse
import hashlib
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

FEATURES = ["AT", "DPX", "ASA", "Average Bfactor", "CX", "RMSF", "kdHydrophobicity"]
SEED = 16
SOURCE_SIZES = (414, 622, 587, 618, 441, 559)
SOURCE_POSITIVES = (20, 20, 25, 21, 17, 33)
# Git object identity of the recovered historical CSV. This is not a credential.
EXPECTED_GIT_BLOB = "315bca8e57ba2793a0425e153759d9a134e3ab1f"


def git_blob_sha1(payload):
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def source_proxy(frame, blob_hash):
    """Reconstruct historical concatenation blocks only for the verified file."""
    if blob_hash != EXPECTED_GIT_BLOB:
        raise ValueError("Source proxy requires the original CSV byte sequence")
    if len(frame) != sum(SOURCE_SIZES):
        raise ValueError("Historical source lengths do not match")
    ids = pd.to_numeric(frame["ID"], errors="raise").to_numpy()
    if not np.all(np.diff(ids) == 1):
        raise ValueError("Expected consecutive ordered IDs")
    labels = pd.to_numeric(frame["label"], errors="raise").to_numpy()
    groups = np.repeat(np.arange(len(SOURCE_SIZES)), SOURCE_SIZES)
    observed = tuple(int(np.sum(labels[groups == i])) for i in range(len(SOURCE_SIZES)))
    if observed != SOURCE_POSITIVES:
        raise ValueError("Historical positive counts do not match")
    return groups


def load_historical(path):
    payload = path.read_bytes()
    blob_hash = git_blob_sha1(payload)
    frame = pd.read_csv(path)
    required = ["ID", "Chain", "label"] + FEATURES
    if not set(required).issubset(frame):
        raise ValueError("Expected historical ID, Chain, label and feature columns")
    source_groups = source_proxy(frame, blob_hash)
    labels = pd.to_numeric(frame["label"], errors="raise")
    if not labels.isin([0, 1]).all():
        raise ValueError("Historical merged artifact must have a binary observed label")
    y = labels.astype(int).to_numpy()
    x = frame[FEATURES].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Historical features must be finite")
    if frame["Chain"].isna().any():
        raise ValueError("Missing chain labels")
    return x, y, source_groups, pd.factorize(frame["Chain"], sort=True)[0], blob_hash


def smote_numeric(x, y, seed=SEED, k=5):
    """Train-only SMOTE-style interpolation, no imbalanced-learn dependency."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=int)
    if len(x) != len(y) or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected aligned binary training samples")
    counts = np.bincount(y, minlength=2)
    minority = int(np.argmin(counts))
    need = int(counts.max() - counts.min())
    if need == 0:
        return x.copy(), y.copy()
    subset = x[y == minority]
    if len(subset) < 2:
        raise ValueError("At least two minority training rows are required")
    # Query with X=None, excluding each sample itself.
    n = min(k, len(subset) - 1)
    neighbors = NearestNeighbors(n_neighbors=n).fit(subset).kneighbors(return_distance=False)
    rng = np.random.default_rng(seed)
    base = rng.integers(0, len(subset), size=need)
    partner = neighbors[base, rng.integers(0, n, size=need)]
    alpha = rng.random((need, 1))
    generated = subset[base] + alpha * (subset[partner] - subset[base])
    return np.concatenate([x, generated]), np.concatenate([y, np.full(need, minority)])


def mlp():
    return MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=350,
                         random_state=SEED, n_iter_no_change=12)


def plain_models():
    return {
        "majority": lambda: DummyClassifier(strategy="most_frequent"),
        "rf_unweighted": lambda: RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1),
        "rf_weighted": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=SEED, n_jobs=1),
        "svm_weighted": lambda: Pipeline([("scale", MinMaxScaler()), ("model", SVC(class_weight="balanced", random_state=SEED))]),
        "adaboost": lambda: AdaBoostClassifier(n_estimators=100, random_state=SEED),
        "ann_pca": lambda: Pipeline([("scale", MinMaxScaler()), ("pca", PCA(n_components=4)), ("model", mlp())]),
    }


def train_predict(name, x_train, y_train, x_test):
    """Fit all learned steps exclusively on one fold's training data."""
    if name in ("rf_smote", "ann_smote_pca"):
        scaler = MinMaxScaler().fit(x_train)
        train = scaler.transform(x_train)
        test = scaler.transform(x_test)
        train, labels = smote_numeric(train, y_train)
        if name == "ann_smote_pca":
            pca = PCA(n_components=4).fit(train)
            train, test = pca.transform(train), pca.transform(test)
            model = mlp()
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
        model.fit(train, labels)
        return model.predict(test), model.predict_proba(test)[:, 1]
    model = plain_models()[name]()
    model.fit(x_train, y_train)
    score = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(x_test)
    return model.predict(x_test), score


def metrics(y, pred, score):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def fold_indices(x, y, groups=None):
    if groups is None:
        splits = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(x, y)
    else:
        splits = LeaveOneGroupOut().split(x, y, groups)
    for train, test in splits:
        if (len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2):
            raise ValueError("Every fold must contain both observed label codes")
        if groups is not None and set(groups[train]) & set(groups[test]):
            raise ValueError("Group overlap")
        yield train, test


def cross_evaluate(x, y, groups=None, names=None):
    names = names or list(plain_models()) + ["rf_smote", "ann_smote_pca"]
    folds = list(fold_indices(x, y, groups))
    rows = {name: [] for name in names}
    for n, (train, test) in enumerate(folds, start=1):
        for name in names:
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter("always", ConvergenceWarning)
                pred, score = train_predict(name, x[train], y[train], x[test])
            row = metrics(y[test], pred, score)
            row.update(fold=n, n_train=len(train), n_test=len(test),
                       test_positive_count=int(y[test].sum()),
                       convergence_warning=any(issubclass(w.category, ConvergenceWarning) for w in observed))
            rows[name].append(row)
    summary = {}
    for name, instances in rows.items():
        keys = ("accuracy", "precision", "recall", "f1", "average_precision", "roc_auc")
        macro = {key: float(np.mean([row[key] for row in instances])) for key in keys}
        sd = {key: float(np.std([row[key] for row in instances], ddof=1)) for key in keys}
        cm = np.sum([row["confusion_matrix"] for row in instances], axis=0)
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if tp + fp else 0.
        recall = tp / (tp + fn) if tp + fn else 0.
        summary[name] = {"fold_macro": macro, "fold_sample_sd": sd,
                         "pooled_confusion_matrix": cm.tolist(),
                         "pooled_threshold_metrics": {"accuracy": float((tn + tp) / cm.sum()),
                          "precision": float(precision), "recall": float(recall),
                          "f1": float(2*precision*recall/(precision+recall)) if precision+recall else 0.},
                         "convergence_warning_folds": sum(row["convergence_warning"] for row in instances),
                         "folds": instances}
    return {"n_folds": len(folds), "fold_macro_positive_prevalence": float(np.mean([y[test].mean() for _, test in folds])),
            "models": summary}


def run_historical(path):
    x, y, source, chain, blob_hash = load_historical(path)
    return {
        "evaluation_kind": "retrospective classification of observed historical label codes",
        "source_git_blob_sha1": blob_hash,
        "n_rows": len(y), "n_features": len(FEATURES), "positive_codes": int(y.sum()),
        "zero_codes_not_verified_negatives": int((y == 0).sum()),
        "positive_prevalence": float(y.mean()), "seed": SEED,
        "source_proxy_basis": "Six contiguous historical concatenation blocks reconstructed only for exact original blob and validated against historical sizes, label counts, and consecutive IDs. Biological independence is unverified.",
        "chain_proxy_basis": "Chain labels are reused across inferred source blocks and are not confirmed independent structures.",
        "label_limitation": "The original merge filled missing labels with zero; observed zero does not establish true negative. Metrics target observed labels only, not disease or clinical outcomes.",
        "resampling": "Train-fold-only numeric SMOTE-style nearest-neighbor interpolation, scaled using only training data. No test-fold resampling.",
        "model_selection": "Fixed exploratory baseline configurations; not tuned. No independent external validation. Ranking scores are averaged by fold, not pooled across independently trained models.",
        "models_not_reproduced": ["CNN", "SOM-ANN", "ADASYN", "SMOTE-ENN"],
        "evaluations": {
            "leave_one_inferred_source_out": cross_evaluate(x, y, source),
            "leave_one_chain_out": cross_evaluate(x, y, chain),
            "stratified_row_cv_reference": cross_evaluate(x, y),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if args.synthetic:
        from benchmark import evaluate, synthetic
        result = evaluate(synthetic())
    else:
        result = run_historical(args.csv)
    encoded = json.dumps(result, indent=2)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)


if __name__ == "__main__":
    main()

