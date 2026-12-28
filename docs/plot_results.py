"""Render the published aggregate research metrics as a static SVG.

Optional visualization dependency: matplotlib. Run from repository root.
"""
from pathlib import Path
import json
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
payload = json.loads((ROOT / "results/historical_evaluation.json").read_text())
evaluation = payload["evaluations"]["leave_one_inferred_source_out"]
labels = {
    "majority": "Majority",
    "rf_unweighted": "Random forest",
    "rf_weighted": "Weighted random forest",
    "svm_weighted": "Weighted SVM",
    "adaboost": "AdaBoost",
    "ann_pca": "ANN + PCA",
    "rf_smote": "RF + SMOTE-style",
    "ann_smote_pca": "ANN + SMOTE-style + PCA",
}
models = evaluation["models"]
keys = sorted(models, key=lambda name: models[name]["fold_macro"]["average_precision"])
ap = [models[name]["fold_macro"]["average_precision"] for name in keys]
std = [models[name]["fold_sample_sd"]["average_precision"] for name in keys]
recall = [models[name]["pooled_threshold_metrics"]["recall"] for name in keys]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6), sharey=True,
                               gridspec_kw={"width_ratios": [1.25, 1]})
fig.patch.set_facecolor("#ffffff")
y = range(len(keys))
colors = ["#0F766E" if k == "ann_pca" else "#526A88" for k in keys]
ax1.barh(y, ap, xerr=std, color=colors, alpha=.93, capsize=3, height=.62,
         error_kw={"ecolor": "#64748b", "linewidth": 1})
ax1.axvline(evaluation["fold_macro_positive_prevalence"], color="#b45309", linestyle="--",
            linewidth=1.3, label="Mean positive-code prevalence")
ax1.set_yticks(list(y), [labels[k] for k in keys], fontsize=9)
ax1.set_xlabel("Average precision (fold mean ± SD)")
ax1.set_xlim(0, max(a+s for a,s in zip(ap,std)) * 1.23)
ax1.legend(loc="lower right", fontsize=8, frameon=False)
for i, a in enumerate(ap):
    ax1.text(a + std[i] + .003, i, f"{a:.3f}", va="center", fontsize=8)
colors2 = ["#0F766E" if k == "svm_weighted" else "#526A88" for k in keys]
ax2.barh(y, recall, color=colors2, height=.62, alpha=.93)
ax2.set_xlabel("Pooled recall of positive codes")
ax2.set_xlim(0, .84)
for i, value in enumerate(recall):
    ax2.text(value + .015, i, f"{value:.1%}", va="center", fontsize=8)
for ax in [ax1, ax2]:
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
fig.suptitle("Historical dataset • ranking versus threshold trade-off", x=.47, fontsize=17, fontweight="bold")
fig.text(.5, .91, "Six inferred source-block holdouts; observed label codes, not verified biological negatives.",
         ha="center", fontsize=10, color="#475569")
fig.text(.5, .02, "Exploratory results only. Group provenance remains unverified; error bars are fold SD, not confidence intervals.",
         ha="center", fontsize=9, color="#475569")
fig.subplots_adjust(left=.22, right=.97, top=.83, bottom=.13, wspace=.21)
fig.savefig(ROOT / "docs/benchmark.svg", format="svg", metadata={"Date": None})
