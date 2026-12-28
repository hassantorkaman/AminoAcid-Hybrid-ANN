# Historical source archive

This folder preserves the original exploratory amino-acid classification work so that readers can understand the progression from classical imbalance-handling experiments to neural networks and a SOM–ANN hybrid concept. These files predate the corrected reproducible benchmark and **are not supported training or prediction entry points**.

## Archived files

- `legacy_experiments.py.txt`: original Colab-exported sequence of dataset-assembly notes, exploratory plots, random forest, SVM, AdaBoost, SMOTE/undersampling/ADASYN/SMOTEENN, ANN, PCA, CNN, SOM, and the hybrid SOM–ANN concept. The text extension signals its archival-only status.
- `hybrid_ann.py`: original, smaller hybrid ANN training and interactive prediction script.
- `prediction.py`: original inference fragment derived from the training experiment; it depends on variables and preprocessing objects from that environment.

## Editorial changes

Comments, standalone notebook prose, section headings and model descriptions were edited for professional English and technical precision. The original control flow, algorithms, numerical hyperparameters, feature selections and historical experiments were preserved. A private notebook link and identifying path/name were removed. The original dataset path was changed to the neutral placeholder `final_csv.csv`, and the Colab-only package-install command was commented out; the Colab setup itself remains visible as historical context.

Documented observations remain qualitative unless the original notes contained numerical counts. For the random-forest SMOTE experiment, inconsistent historical percentages were corrected arithmetically from the existing confusion-matrix counts (not from a rerun). The dataset prevalence percentage was rounded consistently from the originally recorded counts. No new model results were invented, and none of the archived runs was re-executed for this edit.

## Experimental limitations

- Class imbalance is substantial in the original recorded dataset. It is especially important to report minority-class precision, recall, F1 and precision-recall performance rather than interpreting accuracy alone. Original notes also say missing labels were assigned zero; this does not establish that unlabeled observations are confirmed negatives.
- The original early normalization fits on training and test data separately; later SVM normalization also fits on test data. A fitted preprocessor should be learned exclusively on training data and then applied unchanged to validation/test data.
- Several original ANN workflows apply SMOTE and fit scaling/PCA to the complete dataset before splitting. This allows information leakage and evaluates against an artificially resampled distribution. Resampling and preprocessing must be fitted inside each training fold instead. Keras validation also reuses the corresponding held-out split in several experiments.
- Multiple SVM, tree, and neural-network choices are explored using shared holdouts. A selected configuration needs independent validation, ideally with grouping appropriate to biological dependence if source/group identifiers permit it.
- The SOM–ANN hybrid derives pseudo-labels from a selected SOM cell, fits and scores on the same data, and includes features selected by position. The final sample selection includes the original target column; earlier slices may contain identifier or metadata columns. These are reasons to preserve the experiment as a historical idea, not claim a validated model.
- The smaller training script saves the ANN but not the fitted scaler and PCA together. The inference fragment refers to preprocessing/model variables and imports that are not defined within that file. It is not a portable or self-contained deployment.
- Some original imports, notebook commands, and older library APIs are environment-specific. No dependency installation, file access, training, model export, or interactive prompt was executed to validate the historical scripts.

For the corrected portfolio, use the separately documented evaluation workflow. Historical notes are retained to make the experimental lineage and methodological improvements visible, not as a substitute for independently measured performance.

## Verification of this editorial archive

The edited source parses as Python after disabling the single Colab shell command. Executable abstract syntax trees were checked against the original source with standalone prose excluded and only the two documented archive edits (neutral dataset path and disabled notebook command) normalized. This confirms no other executable statements were modified; it does not certify that the original experiments are correct or runnable.
