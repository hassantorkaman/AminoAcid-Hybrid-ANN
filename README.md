# Imbalanced Classification | Reproducible ML Benchmark

A synthetic-only engineering demonstration revisiting the evaluation methodology of an earlier exploratory machine-learning project. It shows how to construct a reproducible comparison of classifiers when the positive class is rare, avoid common data leakage pitfalls, and report minority-class performance.

**Status:** demonstration refactor. No biological data, earlier research results, or clinical claims are included. The historical hybrid models are not implemented here.

## Quick start

Python 3.12:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
python benchmark.py --synthetic --json-out outputs/smoke.json
python -m unittest -v
```

The experiment generates a deterministic, deliberately imbalanced fixture with 600 rows and seven anonymous numerical features. It is not a representation of any actual people, patients, proteins or biological study.

## Design

```text
Synthetic fixture
    -> feature/label validation
    -> stratified holdout (group-disjoint split helper available)
    -> train-only preprocessing where needed
    -> majority baseline and four classifiers
    -> held-out metrics and JSON report
```

The benchmark compares a majority-class dummy model, class-weighted Random Forest, class-weighted SVM, AdaBoost, and an MLP with scaling and PCA inside the pipeline. Transformations are fitted using training data only.

Metrics: accuracy, precision, recall, F1, average precision, ROC-AUC, and a confusion matrix. In imbalanced classification, accuracy alone can conceal failure on the minority class. The majority dummy provides a useful sanity check.

## Engineering safeguards and limitations

- Unknown labels are excluded rather than converted to negatives.
- Target and group identifiers cannot enter the model feature set.
- For correlated observations, a group-disjoint split is preferable; the default synthetic example uses stratified row splitting.
- This is a single fixed demonstration holdout, not a generalization guarantee or a model-selection protocol.
- No claim of real research performance, publication, validation or clinical usefulness follows from the synthetic demonstration.
- CNNs, hybrid SOM–ANN architectures, SMOTE and other resampling approaches are not implemented in this draft. They would require a properly scoped independent experiment and train-only resampling after the split.

## Reproducibility

The repository includes unit tests for model metrics, confusion-matrix population, group isolation, exclusion of unknown labels, invalid labels and leakage safeguards. The CI workflow is configured to run the synthetic demonstration and tests.
