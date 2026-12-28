# Advanced experiment: ranking under partial labels

The original project focused on balancing the minority class before training an ANN. This follow-up reframes the problem as **ranking observed positive examples for limited review capacity**. The original data, historical source, baseline evaluation, and results are unchanged.

## Protocol

- Two six-fold outer leave-one-group-out protocols: inferred concatenation blocks (primary) and chain codes (sensitivity analysis).
- Within each outer training partition, five inner group holdouts select the configuration with the highest mean average precision (AP). Model selection never sees the held-out outer labels.
- Fit all scalers and categorical encoders only on the training partition. The seven numerical inputs match the prior benchmark; selected candidates add the original residue name as a one-hot feature. Neither ID, chain code nor inferred block ID is a predictor.
- Eight fixed configurations: the previous ANN+PCA and weighted SVM, weighted logistic regression with and without residue identity, shallow regularized histogram boosting with and without residue identity, Extra Trees with residue identity, and positive–unlabeled-inspired logistic bagging.
- The PU-inspired approach repeatedly trains on all observed positive codes and a randomly selected subset of zero codes from the training group. Sixteen training-only models average their scores. This is a heuristic sensitivity experiment, **not** statistically identified PU learning; annotation propensity, class priors and actual negatives remain unknown.
- To compare decisions independent of model calibration, rank each complete outer test cohort and review the top 5%, 10% or 20% (rounded up to a whole row). The review capacity is fixed before evaluating test labels. This is cohort/batch prioritization, not a decision threshold or probability for a single new sample.
- AP and ROC-AUC are averaged across outer folds, never computed across pooled heterogeneous model scores. Screening counts are pooled over the outer test groups, each observation appearing once. Enrichment is observed-code precision divided by observed-code prevalence.

The eight models' separate outer scores are descriptive; selecting the highest result after examining them would create selection bias. The nested selection row evaluates a training-only model-selection procedure. This is still a retrospective extension on the same original dataset, not an independent final validation cohort.

## Results (original data)

![Comparison of AP and review capacity](advanced_benchmark.svg)

| Configuration | Mean AP ± fold SD | Top 10% observed positives | Top 20% observed positives |
| --- | ---: | ---: | ---: |
| ANN + PCA (prior) | 0.1231 ± 0.0261 | 33/136 (24.3%) | 57/136 (41.9%) |
| Nested model selection | 0.1145 ± 0.0357 | 31/136 (22.8%) | 53/136 (39.0%) |
| Shallow boosting | 0.1122 ± 0.0460 | 34/136 (25.0%) | 51/136 (37.5%) |
| Weighted logistic + residue | 0.1110 ± 0.0289 | 30/136 (22.1%) | 46/136 (33.8%) |
| Weighted logistic | 0.1105 ± 0.0246 | 30/136 (22.1%) | 57/136 (41.9%) |
| PU-inspired logistic bagging | 0.1097 ± 0.0262 | 28/136 (20.6%) | 49/136 (36.0%) |
| Weighted SVM (prior) | 0.0922 ± 0.0485 | 26/136 (19.1%) | 43/136 (31.6%) |
| Shallow boosting + residue | 0.0893 ± 0.0263 | 28/136 (20.6%) | 48/136 (35.3%) |
| Extra Trees + residue | 0.0713 ± 0.0124 | 27/136 (19.9%) | 39/136 (28.7%) |

The previous ANN + PCA remains the strongest AP performer under the primary source-proxy protocol. None of the new individual configurations, nor the nested-selection procedure, improves its primary mean AP. The shallow boosting model retrieves one additional observed positive at the 10% review capacity (34 vs. 33), an exploratory difference rather than evidence of general superiority.

The useful improvement is the decision policy: the previous ANN + PCA at its default decision threshold retrieved **zero** positives, whereas ranking each held-out cohort and reviewing its highest-scoring 20% retrieved **57 of 136 observed positives (41.9%)** from 651 of 3,241 rows (20.1%). Observed-code precision was 8.76%, approximately 2.09× the dataset prevalence. At 10% capacity the same model retrieves 33 of 136 positives, with 10.09% observed-code precision. Review capacity is configurable; these are retrospective, illustrative operating points rather than a clinically validated threshold.

Across the chain-proxy sensitivity analysis, the previous weighted SVM had the highest mean AP (0.1459), weighted logistic regression scored 0.1407, and the prior ANN + PCA scored 0.1396. Nested selection scored 0.1064. This changes the ranking and confirms that grouping provenance matters; the six folds are not sufficiently independent or numerous to support formal superiority claims.

**Recommendation:** retain the original ANN + PCA as a reference, add explicit capacity-limited ranking as an alternative decision policy, keep the alternative methods available, and do not replace the ANN on the basis of a small retrospective comparison. The new results reveal both improvements and negative findings.

## Reproduction

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python advanced_evaluation.py --csv data/final_csv.csv --json-out results/advanced_evaluation.json
python docs/plot_advanced.py
```

The nested experiment is more expensive than a single model fit. Results are saved in [JSON](../results/advanced_evaluation.json) with all fold metrics, inner selections and convergence-warning count.

## Interpretation

Zero-coded observations may be unlabeled, so the reported precision, recall and enrichment refer strictly to the historical observed label encoding. This experiment cannot establish biological specificity, diagnostic performance, or a true positive prevalence. The source/chain groups are provenance proxies, not verified independent specimens. A meaningful next experiment requires confirmed label semantics, true group identifiers and a genuinely held-out external dataset.
