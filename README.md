# Amino-acid classification | Imbalanced ML research benchmark

An exploratory machine-learning project revisited with reproducible evaluation, the **original 3,241-row dataset**, and a separate archive of historical experiments. The central engineering question is how to measure minority-class performance meaningfully when only a small fraction of observations have explicit positive labels.

**Research status:** retrospective experimental work, not a validated biological or clinical classifier. Historical unlabeled rows were encoded as zero, and the original data-source metadata is incomplete. This repository reports agreement with those observed label codes, not confirmed disease outcomes.

## Project at a glance

| Original observations | Positive label codes | Numeric features | Fixed baseline configurations |
| ---: | ---: | ---: | ---: |
| 3,241 | 136 (4.20%) | 7 | 8 |

- **Data:** The exact original CSV is preserved in [data/final_csv.csv](data/final_csv.csv), with a [dataset card](docs/DATASET.md).
- **Engineering:** Data integrity verification, explicit feature selection, source-block-aware and chain-aware validation, training-fold-only feature scaling, PCA and SMOTE-style interpolation.
- **Evaluation:** Average precision (AP), ROC-AUC, precision, recall, F1, confusion matrices and fold variability.
- **History:** Original experimental code and professionally edited explanations are preserved under [legacy/](legacy/HISTORICAL_NOTES.md).

## Results on the original dataset

![Average precision and recall trade-offs in the six inferred-source holdouts](docs/benchmark.svg)

The primary protocol holds out each of six **inferred source blocks** in turn. These blocks were reconstructed only after matching the original CSV's byte identity, record order, historical block lengths and positive counts. The inference is not independent confirmation of protein/specimen identity.

| Model | Mean AP ± fold SD | Mean ROC-AUC | Pooled precision | Pooled recall | Pooled F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ANN + PCA | 0.1231 ± 0.0261 | 0.7276 | 0.0000 | 0.0000 | 0.0000 |
| Random forest | 0.0988 ± 0.0206 | 0.6732 | 0.3333 | 0.0074 | 0.0144 |
| Weighted SVM | 0.0922 ± 0.0485 | 0.6844 | 0.0671 | 0.6691 | 0.1220 |
| AdaBoost | 0.0884 ± 0.0250 | 0.6900 | 0.0000 | 0.0000 | 0.0000 |
| ANN + SMOTE-style + PCA | 0.0729 ± 0.0195 | 0.6763 | 0.0616 | 0.3897 | 0.1064 |
| RF + SMOTE-style | 0.0697 ± 0.0186 | 0.6586 | 0.0491 | 0.0588 | 0.0535 |
| Weighted random forest | 0.0694 ± 0.0120 | 0.6568 | 0.0000 | 0.0000 | 0.0000 |
| Majority dummy | 0.0424 ± 0.0100 | 0.5000 | 0.0000 | 0.0000 | 0.0000 |

**What did the experiment reveal?** The ANN + PCA ranked the observed positive codes highest in this comparison (mean AP 0.1231 versus a majority baseline of 0.0424), but never predicted a positive code at its default threshold. Weighted SVM detected 91 of 136 positive codes (66.9% recall), with only 6.7% observed-code precision. These results highlight why accuracy and an arbitrary threshold can mislead on strongly imbalanced data. The SMOTE-style ANN encountered convergence warnings in each primary fold.

Chain-disjoint sensitivity analysis and stratified five-fold row CV are reported separately in the [full results JSON](results/historical_evaluation.json). Their rankings differ, underscoring the importance of group provenance. No model is presented as a production or diagnostic system. Configurations were fixed before evaluation and are not externally validated.

## Advanced research extension: capacity-limited ranking

![Average precision and top-10% screening performance](docs/advanced_benchmark.svg)

A separate AI-assisted follow-up adds nested group-aware model selection, weighted logistic regression, shallow gradient boosting, Extra Trees, residue-name encoding and a PU-inspired bagging heuristic. It preserves the original benchmark and dataset. Across two group-holdout protocols, candidate selection is performed exclusively inside each outer training group partition.

**Key finding:** none of the new methods exceeded the previous ANN + PCA's primary mean AP (0.1231). Rather than replace the original model, use its ranking differently: the prior default threshold found zero observed positive codes; reviewing the highest-ranked 20% of each held-out cohort found **57/136 (41.9%)**, inspecting 651/3,241 rows (20.1%) at 8.76% observed-code precision, about 2.09× the historical prevalence. Reviewing the top 10% found 33/136 positives. These are observed-code retrospective batch-screening results, not validated biological predictions or calibrated probabilities.

See the [advanced methodology and full comparison](docs/ADVANCED.md) and [per-fold results](results/advanced_evaluation.json). Reproduce with:

```bash
python advanced_evaluation.py --csv data/final_csv.csv --json-out results/advanced_evaluation.json
python docs/plot_advanced.py
```

## Reproduce the experiment

Python 3.12 (pinned dependency versions):

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python -m unittest -v
python real_evaluation.py --csv data/final_csv.csv --json-out outputs/historical_evaluation.json
```

The full eight-model evaluation uses 17 folds across three evaluation protocols; allow several minutes, depending on hardware. A quick synthetic sanity check remains available:

```bash
python benchmark.py --synthetic --json-out outputs/synthetic-smoke.json
```

## Experimental pipeline

```text
Original CSV + integrity verification
    -> explicit seven-feature matrix + observed label codes
    -> source-proxy / chain-proxy / stratified CV partitions
    -> fit preprocessing and any interpolation only on the training fold
    -> fixed majority, RF, SVM, AdaBoost and ANN baselines
    -> predictions on held-out, unresampled observations
    -> aggregate metrics, variability and reproducible JSON
```

The ANN implementation is a modern scikit-learn MLP. The train-only SMOTE-style + PCA + MLP workflow revisits the historical hybrid preprocessing concept; it does not reproduce the original TensorFlow weights or the separate SOM–ANN pseudo-labeling architecture. CNN, SOM–ANN, ADASYN and SMOTE–ENN experiments are preserved as historical research context, not reported as newly validated implementations.

## Repository structure

- `data/final_csv.csv`: original, byte-verified dataset.
- `real_evaluation.py`: corrected observed-label evaluation pipeline.
- `advanced_evaluation.py`: nested group-aware ranking and review-capacity evaluation.
- `results/advanced_evaluation.json`: advanced per-fold scores and selection decisions.
- `benchmark.py`: synthetic-only smoke benchmark (independent of the historical dataset).
- `test_*.py`: integrity, leakage guards, interpolation, group isolation, and metric tests.
- `results/historical_evaluation.json`: aggregate and per-fold results from the real-data run.
- `docs/`: dataset card and benchmark visualization.
- `legacy/`: edited historical source and methodology notes; not supported execution entry points.

## Limitations and next research steps

1. Recover original annotation semantics, verified negative labels and independent biological grouping.
2. Extend the nested selection and capacity-limited ranking experiment to an independently collected cohort; validate operating thresholds and annotation assumptions before individual-sample use.
3. Evaluate the original neural/hybrid concepts with fully isolated validation and a separate external dataset before making any biological prediction claims.

No inference about clinical diagnosis or prognosis is supported. The historical model artifacts were not loaded or evaluated as validated models in this release.
