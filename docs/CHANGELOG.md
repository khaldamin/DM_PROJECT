# Changelog - Cupid AI Project

All notable changes to the **Cupid AI Matchmaking & Machine Learning Project** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [2.0.0] - 2026-12-21 - Final Academic Release

### Added
- **Reproducibility, CI/CD & Release Tooling:**
  - `requirements.txt`: Exact pinned dependency manifest verified against the full test suite (149/149 passing), including cross-platform WSGI server markers (`waitress` and `gunicorn` on non-Windows).
  - `.github/workflows/ci.yml`: GitHub Actions CI workflow installing `requirements.txt` and running `python -m pytest -q` on every push and pull request targeting `main`.
  - `.env.example`: Documented runtime configuration template (`CUPID_ENV`, `CUPID_DEBUG`, `CUPID_HOST`, `CUPID_PORT`, `CUPID_MAX_UPLOAD_MB`).
  - `docs/REPRODUCIBILITY_GUIDE.md`: End-to-end replication guide covering installation, random seeds, dataset/artifact SHA-256 checksums, training and experiment commands, CI verification, and WSGI serving.
- **ML Reliability, Models & Experiment Tracking:**
  - Added `src/models/adaboost_model.py` (AdaBoost), `src/models/knn_model.py` (KNN), and `src/models/svm_model.py` (calibrated SVM).
  - Added `src/data/pipeline.py` (`CupidFoldPreprocessor`, `make_cupid_pipeline`), `src/evaluation/splitters.py`, and `src/evaluation/experiment_tracking.py` (versioned run directories under `results/experiments/` with `manifest.json` and SHA-256 inventories).
  - Added out-of-fold (OOF) probability threshold optimization in `src/train_and_evaluate.py` (`threshold_optimization.csv`), plus expanded 24-trial XGBoost tuning.
  - Added `experiments/knn_experiment.py`, `experiments/svm_experiment.py`, and `experiments/shap_audit.py` with formal documentation (`docs/ML_EXPERIMENTS.md`, `docs/SHAP_AUDIT.md`, `docs/DATASET_DOCUMENTATION.md`, `docs/EVALUATION_REPORT.md`, `docs/PROJECT_DOCUMENTATION.md`).
- **Flask Web Application, Analytics & Security:**
  - Complete frontend UI/UX redesign across `templates/` (`base.html`, `batch_inference.html`, `benchmark.html`, `data_quality.html`, `eda.html`, `error.html`, `statistics.html`) and `static/js/ui.js`.
  - Unified benchmark data loading via `src/benchmark_data.py`.
  - Hardened Flask runtime configuration (`CUPID_ENV`, `CUPID_DEBUG`, `CUPID_HOST`, `CUPID_PORT`, `CUPID_MAX_UPLOAD_MB`) with safe defaults and upload size enforcement.
- **Expanded Automated Test Suite:**
  - Added `tests/test_flask_security.py`, `tests/test_generate_missing_figures.py`, `tests/test_ml_experiment_reliability.py`, and `tests/test_svm_and_threshold.py`.
  - Full suite now passes **149/149** tests (`python -m pytest -q`).

### Changed
- Consolidated documentation into `docs/` (`CHANGELOG.md`, `ENHANCED_METHODOLOGY.md`, `ENHANCEMENT_AUDIT.md`, `ENHANCEMENT_SUMMARY.md`, `rapport.pdf`).
- Re-encoded `docs/CHANGELOG.md` as clean UTF-8 (no BOM, LF normalized, ASCII-safe punctuation) to prevent Windows codepage display issues.
- Replaced legacy unpinned `requirement.txt` with exact pinned `requirements.txt`.
- Removed duplicate/exploratory clustering notebook (`notebooks/08_clustering.ipynb`) and clarified clustering as exploratory analysis (silhouette ~0.085 for K-Means `k=4`).
- Updated `results/best_model.pkl`, `results/preprocessor.pkl`, `results/summary.json`, and `results/model_comparison.csv` from the tracked `20261220T204716645004Z_8a4a58a3` training run.

### Fixed
- Fixed cross-validation data leakage across tuning, learning curves, feature selection, and statistical model comparisons by fitting preprocessing strictly inside each fold.
- Fixed Flask prediction pipeline reliability and security hardening issues (PR #6, PR #7, PR #8, PR #9).
- Fixed test alignment with updated repository structure and removed import-time side effects in experiment modules.

---

## [1.1.0] - 2026-11 - Academic Enhancement Additions

### Added
- **Academic Documentation Suite:**
  - `docs/ENHANCEMENT_AUDIT.md`: Repository audit, architectural assessment, and grading improvement priorities.
  - `docs/ENHANCED_METHODOLOGY.md`: Mathematical and empirical methodology report documenting problem formulation, feature engineering, leakage prevention, and validation protocols.
  - `ARCHITECTURE_DOCUMENTATION.md`: Software engineering blueprint with Mermaid diagrams and REST API specifications.
  - `EXPERIMENTAL_RESULTS.md`: Record of supervised and unsupervised findings, cross-validation metrics, and archetype affinity heatmaps.
- **Advanced Scientific Experiments Suite (`experiments/`):**
  - `experiments/learning_curves.py`: Bias-variance diagnostic and sample efficiency analysis with Stratified CV.
  - `experiments/ablation_study.py`: Feature group ablation isolating the marginal contribution of engineered feature groups.
  - `experiments/feature_selection_analysis.py`: Multi-criteria feature selection analysis.
  - `experiments/error_analysis.py`: Precision-Recall AUC (PR-AUC), Brier score calibration curve, and probability distribution diagnostics.
  - `experiments/model_robustness.py`: Stability across random seeds and Gaussian noise perturbation tests.
  - `experiments/statistical_model_comparison.py`: Paired statistical significance testing across cross-validation folds.
  - `experiments/clustering_extended_analysis.py`: 8-dimensional archetype radar charts and extended metric sweeps.
  - `experiments/advanced_shap_analysis.py`: SHAP bar, beeswarm, and dependence interaction plots.
  - `experiments/run_all_experiments.py`: Automated runner orchestrating all experimental scripts.
- **Application & Analytics Extensions:**
  - `templates/dashboard.html`, `static/js/dashboard.js`: Model Performance & Benchmark Dashboard.
  - `templates/archetypes.html`, `static/js/archetypes.js`: Personality Archetype Explorer.
  - `src/api/enhanced_routes.py`: Modular Flask Blueprint exposing `/dashboard`, `/archetypes`, and analytic JSON endpoints.
- **Automated Verification:**
  - `tests/test_enhancements.py`: Structural and integrity checks for enhancement deliverables.

---

## [1.0.0] - 2026-11 - Initial Baseline Evaluation (Commit: `421c9a7`)

### Added
- **Data & Preprocessing Pipeline:**
  - Ingestion of 100,000 raw dyadic records from `data/raw/cupid_algorithm_dataset.csv`.
  - Feature engineering pipeline generating 17 derived features (73 total transformed columns).
  - `CupidDataPreprocessor` implementing `OneHotEncoder` for categoricals and `StandardScaler` for numerical features.
- **Supervised Learning Engine:**
  - Implementation of 4 classification models: Logistic Regression, Decision Tree, Random Forest, and XGBoost.
  - Hyperparameter optimization via `RandomizedSearchCV` on XGBoost producing `results/best_model.pkl`.
  - 3-Fold Stratified cross-validation evaluation.
- **Unsupervised Segmentation:**
  - Implementation of K-Means (`k=4`), Ward Hierarchical Agglomerative clustering, and DBSCAN.
  - Extraction of 4 exploratory personality archetypes and cross-archetype compatibility matrix.
- **Explainable AI (SHAP):**
  - Integration of SHAP `TreeExplainer` producing global summary plots and local waterfall explanations.
- **Flask Web Application:**
  - Flask server with real-time prediction endpoint (`POST /api/predict`).
  - Interactive web interface with preset relationship scenarios.
- **Automated Tests:**
  - Initial unit and integration test suite in `tests/`.
