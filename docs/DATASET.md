# Dataset card

## Origin and integrity

This repository retains the original historical dataset, `data/final_csv.csv`, with the author's permission. It is the same CSV recovered from the earlier version of this project, not a simulated or augmented replacement. Its Git blob identifier is `315bca8e57ba2793a0425e153759d9a134e3ab1f` (the file is unchanged).

The historical notebook describes concatenation of six spreadsheets containing 414, 622, 587, 618, 441, and 559 rows. The corresponding counts of explicitly positive labels were 20, 20, 25, 21, 17, and 33. The consecutive row blocks of the recovered CSV match both sequences exactly. Because original source identifiers and original spreadsheets are not included, source block membership is a provenance reconstruction, not independently verified protein or patient grouping.

## Schema and label interpretation

| Column | Role |
| --- | --- |
| ID | Row identifier, excluded from features |
| Chain | Chain identifier, used only to assess grouping sensitivity |
| Residue Name | Original categorical residue annotation, not used in the seven-feature baseline |
| AT, DPX, ASA, Average Bfactor, CX, RMSF, kdHydrophobicity | Original seven numerical model inputs |
| label | Historical binary encoding |

The recovered CSV contains 3,241 rows. There are 136 explicitly positive labels (4.20%) and 3,105 zero-coded rows (95.80%). The historical preparation filled missing labels with zero. Accordingly, many or all zero-coded rows may be unlabeled rather than confirmed biological negatives. **The benchmark measures agreement with this historical encoding, not biological specificity or clinical diagnostic performance.**

All seven numeric features are finite and the recovered file has no missing cells or exact duplicate rows. The six distinct Chain values are not the same as the six inferred source blocks: some chain values repeat across blocks. Neither grouping variable is independently validated as a protein, specimen, or patient identifier.

## Scope

This dataset is intended here for reproducibility of an exploratory computational experiment and methodological comparison. The file is included with the author's permission. No broader data license, clinical claims, validated biological endpoint, consent documentation, or external-validation cohort is asserted. Do not use the models or scores for diagnosis, prevention, or treatment.
