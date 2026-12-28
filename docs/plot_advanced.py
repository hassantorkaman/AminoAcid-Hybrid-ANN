"""Render the checked-in advanced results as a self-contained SVG."""
import json
from pathlib import Path
from html import escape

ROOT = Path(__file__).resolve().parents[1]


def render(data):
    labels = {
        "ann_pca_reference": "ANN + PCA (prior)",
        "weighted_svm_reference": "Weighted SVM (prior)",
        "weighted_logistic": "Weighted logistic",
        "residue_weighted_logistic": "Logistic + residue",
        "residue_shallow_boosting": "Shallow boosting + residue",
        "shallow_boosting": "Shallow boosting",
        "residue_extra_trees": "Extra Trees + residue",
        "pu_bagged_logistic": "PU-inspired bagging",
        "nested_selection": "Nested model selection",
    }
    models = data["experiments"]["source_proxy"]["models"]
    order = sorted(models, key=lambda k: models[k]["mean_ap"], reverse=True)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="480" viewBox="0 0 920 480">',
           '<rect width="920" height="480" rx="16" fill="#f8fafc"/>',
           '<g font-family="system-ui, sans-serif" fill="#172b4d">',
           '<text x="24" y="35" font-size="22" font-weight="700">Observed-label ranking and screening</text>',
           '<text x="24" y="58" font-size="13">Six inferred-source holdouts · average precision and recall at 10% review capacity</text>',
           '<text x="300" y="89" font-size="13" font-weight="650">Mean AP (scale 0–0.25)</text>',
           '<text x="620" y="89" font-size="13" font-weight="650">Observed recall (scale 0–100%)</text>']
    for i, key in enumerate(order):
        y = 110 + i * 36
        model = models[key]
        ap, recall = model["mean_ap"], model["screening"]["0.1"]["observed_recall"]
        color = "#0f766e" if key == "nested_selection" else "#64748b" if key.endswith("reference") else "#2563eb"
        svg += [
            f'<text x="24" y="{y+15}" font-size="14">{escape(labels[key])}</text>',
            f'<rect x="300" y="{y}" width="{min(ap/.25,1)*235:.2f}" height="20" rx="4" fill="{color}"/>',
            f'<text x="545" y="{y+15}" font-size="13">{ap:.3f}</text>',
            f'<rect x="620" y="{y}" width="{recall*215:.2f}" height="20" rx="4" fill="{color}"/>',
            f'<text x="845" y="{y+15}" font-size="13">{recall:.1%}</text>',
        ]
    svg += ['<text x="24" y="455" font-size="12" fill="#475569">Zero codes may be unlabeled. Group identities and external biological performance are unverified.</text>',
            '</g></svg>']
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    data = json.loads((ROOT / "results/advanced_evaluation.json").read_text())
    (ROOT / "docs/advanced_benchmark.svg").write_text(render(data), encoding="utf-8")
