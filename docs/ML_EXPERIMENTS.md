# Reliable ML experiments

This document describes the versioned experimental workflows. They do not update the
Flask production model or overwrite the historical result tables.

## Output and provenance

The updated training and analysis commands publish each successful run beneath
`results/experiments/<experiment>/<run-id>/`. A run ID combines a UTC timestamp and a
random suffix. Each published directory contains a `manifest.json` with the model and
parameters, preprocessing method, validation configuration, metrics, row counts, seed,
and installed versions of the main scientific libraries. Files are staged privately and
the complete run directory is published only after all outputs and the manifest have
been written. Failed runs are not published as complete experiment directories.

The existing `results/best_model.pkl`, `results/preprocessor.pkl`, root-level summary,
and historical tables remain the Flask and documentation artifacts. Running
`src/train_and_evaluate.py` now creates a versioned candidate model inside its run
directory. It never promotes a candidate automatically and never writes to
`results/best_model.pkl` or `results/preprocessor.pkl`. Flask continues to load the
existing production artifacts. Any future promotion must be a separate, explicit,
reviewed operation; this training command does not provide an implicit promotion step.

The statistical model comparison stores raw one-sided Nadeau–Bengio p-values and
Holm–Bonferroni adjusted p-values for its three comparisons. The significance flag
uses the adjusted p-value at alpha 0.05. The comparisons are exploratory evidence,
not confirmatory findings. The alternative for each comparison is that XGBoost has
higher mean fold F1 than the named comparison model; positive mean differences favor
XGBoost.

## Cross-validation

Three-fold classification experiments use a shared
`StratifiedKFold(n_splits=3, shuffle=True, random_state=42)` splitter. The main tuning
search and fold-wise comparison reuse the same splitter and raw outer-training rows.
The preprocessing adapter is part of the estimator pipeline, so each fold learns its
scaler and one-hot vocabulary only from that fold's training partition.

`experiments/statistical_model_comparison.py` retains ten folds for its statistical
comparison objective and applies fold-local preprocessing. Its paired inference uses a
Nadeau-Bengio corrected resampled t-test to account approximately for overlapping CV
training sets; fold scores should still be interpreted as a small-sample estimate.

`experiments/learning_curves.py` measures fractions of each fold's training partition.
Its CSV records the actual per-fold row counts (mean, minimum, and maximum). Each
fraction is selected reproducibly with class stratification, and preprocessing is fit
again for every fraction and fold.

## Feature-count selection

`experiments/feature_selection_analysis.py` selects the number of features using only
the outer training data and an inner three-fold stratified CV. The preprocessing and
`SelectKBest(f_classif)` selector are both fitted within each fold. Training-only ANOVA,
mutual-information, and L1 rankings are descriptive and do not determine the selected
feature count. After CV chooses `k`, the selected pipeline is fitted once on the complete
outer training split and evaluated once on the external test split.

## KNN comparison

`experiments/knn_experiment.py` adds KNN as an experimental model. It uses the shared
preprocessing pipeline; numeric variables are standardized before distance calculations.
The randomized search samples 10 of the 20 combinations formed by
`n_neighbors=[3,5,7,9,11]`, `weights=["uniform","distance"]`, and `p=[1,2]`. The sample
contains up to 10,000 stratified outer-training rows and uses the shared three-fold split.
For a bounded, fair comparison, all seven classifiers are fitted on that same sample
before scoring the same untouched outer test split. The manifest and
`knn_tuning_results.csv` record the sampled configurations and real
`cv_results_` scores. The seven models are then evaluated on shared CV partitions and
the same untouched external test split. KNN's CV score follows parameter selection on
those folds, so the external-test comparison is the unbiased comparison to emphasize.
No KNN artifact is installed in the Flask application.

## Commands

From the repository root, invoke the experiments individually:

```powershell
python -m src.train_and_evaluate
python experiments/statistical_model_comparison.py
python experiments/learning_curves.py
python experiments/feature_selection_analysis.py
python experiments/knn_experiment.py
```

These commands train experimental candidates and may take substantial time. Their outputs
are versioned and do not replace production model files. The complete legacy experiment
runner also runs artifact-dependent analyses; use it only when the approved production
artifacts are available.
