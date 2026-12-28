"""Nested group-aware ranking and capacity-limited screening of observed labels.

This is retrospective exploratory ML, not a biological classifier. Historical zeros
may be unlabeled. No score estimates the probability of a true biological positive.
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from real_evaluation import FEATURES, SEED, fold_indices, load_historical, plain_models

RESIDUE = "Residue Name"
BUDGETS = (0.05, 0.10, 0.20)
CANDIDATES = (
    "ann_pca_reference", "weighted_svm_reference", "weighted_logistic",
    "residue_weighted_logistic", "residue_shallow_boosting", "shallow_boosting",
    "residue_extra_trees", "pu_bagged_logistic",
)


def load_features(path):
    x, y, source, chain, blob = load_historical(path)
    frame = pd.DataFrame(x, columns=FEATURES)
    residue = pd.read_csv(path, usecols=[RESIDUE])[RESIDUE]
    if residue.isna().any():
        raise ValueError("Missing residue names")
    frame[RESIDUE] = residue.astype(str)
    return frame, y, source, chain, blob


def preprocessor(use_residue):
    steps = [("numeric", StandardScaler(), FEATURES)]
    if use_residue:
        steps.append(("residue", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [RESIDUE]))
    return ColumnTransformer(steps)


def fit_score(name, train, y, test):
    """Fit only using the supplied training partition; never consume test labels."""
    if name in ("ann_pca_reference", "weighted_svm_reference"):
        key = {"ann_pca_reference": "ann_pca", "weighted_svm_reference": "svm_weighted"}[name]
        model = plain_models()[key]()
        model.fit(train[FEATURES].to_numpy(), y)
        inputs = test[FEATURES].to_numpy()
        return model.predict_proba(inputs)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(inputs)
    prep = preprocessor(name.startswith("residue_") or name == "pu_bagged_logistic")
    if name == "pu_bagged_logistic":
        # Heuristic PU-inspired bagging: all known positives, repeated random
        # subsets of zero-coded (unlabeled) training rows as provisional negatives.
        # This does NOT identify hidden positives or estimate calibrated probabilities.
        a, b = prep.fit_transform(train), prep.transform(test)
        pos, zero = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        rng = np.random.default_rng(SEED)
        scores = []
        for _ in range(16):
            sampled = rng.choice(zero, min(4 * len(pos), len(zero)), replace=False)
            indices = np.concatenate([pos, sampled])
            model = LogisticRegression(C=0.3, class_weight="balanced", max_iter=500)
            model.fit(a[indices], y[indices])
            scores.append(model.predict_proba(b)[:, 1])
        return np.mean(scores, axis=0)
    if name in ("weighted_logistic", "residue_weighted_logistic"):
        model = LogisticRegression(C=0.3, class_weight="balanced", max_iter=500)
    elif name in ("residue_shallow_boosting", "shallow_boosting"):
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7, min_samples_leaf=25,
                                               learning_rate=0.05, l2_regularization=2,
                                               class_weight="balanced", early_stopping=False,
                                               random_state=SEED)
    elif name == "residue_extra_trees":
        model = ExtraTreesClassifier(n_estimators=160, min_samples_leaf=5,
                                     class_weight="balanced", random_state=SEED, n_jobs=1)
    else:
        raise ValueError(f"Unknown candidate: {name}")
    pipe = Pipeline([("prep", prep), ("model", model)])
    pipe.fit(train, y)
    return pipe.predict_proba(test)[:, 1]


def screening_metrics(y, scores, budget):
    """Select at most ceil(budget * n) rows; ties use stable input order."""
    if not 0 < budget <= 1 or len(y) != len(scores):
        raise ValueError("Invalid budget or score dimensions")
    k = int(np.ceil(budget * len(y)))
    # No labels are used in ranking or tie-breaking. Input order is preserved.
    selected = np.argsort(-np.asarray(scores), kind="stable")[:k]
    hits = int(np.asarray(y)[selected].sum())
    return {"reviewed": k, "observed_positives_retrieved": hits,
            "observed_precision": hits / k, "observed_recall": hits / int(np.sum(y))}


def inner_select(frame, y, groups, candidates=CANDIDATES):
    """Choose on mean *inner* held-out AP. The outer test group is inaccessible."""
    values = {name: [] for name in candidates}
    for a, b in fold_indices(frame, y, groups):
        for name in candidates:
            score = fit_score(name, frame.iloc[a], y[a], frame.iloc[b])
            values[name].append(float(average_precision_score(y[b], score)))
    means = {name: float(np.mean(v)) for name, v in values.items()}
    # Candidate ordering provides a deterministic tie-break.
    return max(candidates, key=means.get), means


def fold_result(y, score):
    return {"average_precision": float(average_precision_score(y, score)),
            "roc_auc": float(roc_auc_score(y, score)),
            "screening": {str(budget): screening_metrics(y, score, budget) for budget in BUDGETS}}


def summarize(rows):
    totals = {}
    for budget in BUDGETS:
        values = [r["screening"][str(budget)] for r in rows]
        reviewed = sum(v["reviewed"] for v in values)
        hits = sum(v["observed_positives_retrieved"] for v in values)
        n = sum(r["n_test"] for r in rows)
        positive = sum(r["test_positives"] for r in rows)
        totals[str(budget)] = {
            "reviewed": reviewed, "observed_positives_retrieved": hits,
            "observed_precision": hits / reviewed, "observed_recall": hits / positive,
            "actual_review_fraction": reviewed / n,
            "enrichment_over_prevalence": (hits / reviewed) / (positive / n),
        }
    ap = [r["average_precision"] for r in rows]
    return {"mean_ap": float(np.mean(ap)), "fold_ap_sd": float(np.std(ap, ddof=1)),
            "mean_roc_auc": float(np.mean([r["roc_auc"] for r in rows])),
            "screening": totals, "folds": rows}


def nested_evaluate(frame, y, groups, candidates=CANDIDATES):
    rows = {name: [] for name in (*candidates, "nested_selection")}
    decisions = []
    for a, b in fold_indices(frame, y, groups):
        train, test = frame.iloc[a], frame.iloc[b]
        pick, inner_ap = inner_select(train, y[a], groups[a], candidates)
        decisions.append({"outer_group": int(groups[b[0]]), "selected": pick, "inner_mean_ap": inner_ap})
        for name in candidates:
            score = fit_score(name, train, y[a], test)
            result = fold_result(y[b], score)
            result.update(outer_group=int(groups[b[0]]), n_test=len(b), test_positives=int(y[b].sum()))
            rows[name].append(result)
            if name == pick:
                rows["nested_selection"].append({**result, "selected": pick})
    return {"selection": decisions, "models": {name: summarize(r) for name, r in rows.items()}}


def run(path):
    frame, y, source, chain, blob = load_features(path)
    with threadpool_limits(limits=1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            experiments = {"source_proxy": nested_evaluate(frame, y, source),
                           "chain_proxy": nested_evaluate(frame, y, chain)}
    return {"dataset_git_blob": blob, "n_rows": len(y), "positive_codes": int(y.sum()),
            "warnings": {"convergence": sum(issubclass(w.category, ConvergenceWarning) for w in caught)},
            "method": "Fixed candidate comparison plus nested leave-one-group-out AP model selection; fixed per-cohort screening budgets; source and chain are unverified grouping proxies.",
            "scope": "Observed historical labels only. Retrospective extension on the same dataset; external generalization is unverified. Individual outer candidate results are descriptive and must not be used as an unbiased estimate after winner selection.",
            "candidates": list(CANDIDATES), "experiments": experiments}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.csv)
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
