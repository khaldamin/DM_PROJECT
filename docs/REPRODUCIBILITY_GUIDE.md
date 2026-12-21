# Reproducibility Guide — Cupid Matchmaking (`v2.0.0`)

This guide provides step-by-step instructions to reproduce the environment, verify dataset and artifact integrity, execute the training and analysis pipelines, run the automated test suite, and launch the Flask web application.

---

## 1. System & Python Requirements

- **Python:** `3.12+` required (`numpy==2.5.4`, `scipy==1.18.1`, `xgboost==3.4.1`, and `shap==0.54.1` require Python `>=3.12`).
- **Verified reference environment:** Python `3.14.3` (Windows x64) and GitHub Actions `ubuntu-latest` with Python `3.14`.
- **Dependency manifest:** [`requirements.txt`](../requirements.txt) (exact pinned versions passing **149/149** automated tests).

---

## 2. Clean Installation

```bash
git clone https://github.com/khaldamin/DM_PROJECT.git
cd DM_PROJECT

# Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

# Install exact pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Production WSGI server:** `requirements.txt` installs `waitress==3.0.2` on all platforms and `gunicorn==27.0.1` on non-Windows platforms via environment marker (`sys_platform != "win32"`).

---

## 3. Environment Configuration

Copy `.env.example` and configure runtime variables before starting the web server:

```bash
cp .env.example .env
```

| Variable | Default | Allowed Values / Description |
|---|---|---|
| `CUPID_ENV` | `production` | `production` or `development` / `dev` |
| `CUPID_DEBUG` | `false` | `1`/`true`/`yes`/`on` (honored only when `CUPID_ENV` is `dev`/`development`) |
| `CUPID_HOST` | `127.0.0.1` | Bind host address for `python app.py` |
| `CUPID_PORT` | `5000` | Integer port in `1..65535` |
| `CUPID_MAX_UPLOAD_MB` | `25` | Positive integer max request / CSV upload size in MiB |

---

## 4. Dataset & Production Artifact Integrity (SHA-256)

All tracked raw data and production artifacts use LF line endings for the CSV dataset (`i/lf w/lf`, verified via `git ls-files --eol`).

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `data/raw/cupid_algorithm_dataset.csv` | `17,066,793` | `597b6f7bbdfbb901f77a4f9b73ff8f85ebdccb4b1d196581d52641e8eea70a19` |
| `results/best_model.pkl` | `667,919` | `c2bd093cf620b7b3d916b8a4bc75110012cb2c532aca073689637d4e34d80ff7` |
| `results/preprocessor.pkl` | `8,379` | `20ec1eb7b43e249ac91f5938c458917a2479d37481d541a220d1f60e4369c6f6` |

### Verify Checksums

**PowerShell (Windows):**
```powershell
Get-FileHash data\raw\cupid_algorithm_dataset.csv, results\best_model.pkl, results\preprocessor.pkl -Algorithm SHA256
```

**Linux / macOS:**
```bash
sha256sum data/raw/cupid_algorithm_dataset.csv results/best_model.pkl results/preprocessor.pkl
```

### Dataset Summary
- **Rows:** `100,000` pairwise profiles (`80,000` train / `20,000` hold-out test).
- **Target (`compatible`):** `57,119` class `0` (`57.119%`), `42,881` class `1` (`42.881%`).
- **Preprocessed dimensionality:** `73` features (`20` raw numeric + `17` engineered numeric + `36` one-hot encoded categorical).

---

## 5. Random Seeds & Validation Protocol

Determinism is enforced consistently across preprocessing, model initialization, cross-validation, tuning, and exploratory clustering:

| Component | Configuration | Seed |
|---|---|---:|
| Outer train/test split (`train_test_split`) | `test_size=0.2`, `stratify=compatible` | `42` |
| `CupidDataPreprocessor` | Default split seed, fit on train fold only | `42` |
| Shared CV splitter (`make_stratified_kfold`) | `StratifiedKFold(n_splits=3, shuffle=True)` | `42` |
| Tuning (`tune_hyperparameters` / `RandomizedSearchCV`) | `n_iter=24`, `scoring="f1"`, fold-local preprocessing | `42` |
| Classifiers (LR, DT, RF, AdaBoost, XGBoost, SVM) | All constructors default to fixed seed | `42` |
| Threshold optimization (`src/train_and_evaluate.py`) | Grid `0.20..0.80` (121 points), strictly on OOF predictions | `42` |
| Exploratory clustering (`src/run_clustering.py`) | `15,000` Partner A sample, K-Means `k=4`, PCA 2D | `42` |
| Archetype affinity (`src/run_archetype_affinity.py`) | Full `100,000` Partner A profiles, K-Means `k=4` | `42` |
| Robustness stress test (`experiments/model_robustness.py`) | Multi-seed sweep (documented inside script output) | multiple |

> **Note on floating-point determinism:** Minor rounding differences (`~1e-4`) may occur across CPU architectures, thread counts (`n_jobs`), or minor library versions. Exact reference provenance for tracked experiment runs is saved in `results/experiments/<experiment>/<run-id>/manifest.json`.

---

## 6. Reproducing Training & Experiments

All versioned experimental scripts write isolated outputs under `results/experiments/<experiment>/<run-id>/` with a `manifest.json` inventory (library versions, parameters, metrics, SHA-256 artifact hashes) and do **not** overwrite production Flask artifacts implicitly.

### Core Model Training & Tuning Pipeline
```bash
python -m src.train_and_evaluate
```
Reference run recorded in repo: `results/experiments/model_training/20261220T204716645004Z_8a4a58a3/`
- Best model: **Tuned XGBoost** (`subsample=0.9`, `n_estimators=250`, `max_depth=5`, `learning_rate=0.08`, `colsample_bytree=0.7`)
- Hold-out test (`threshold=0.5`): Accuracy `0.72565`, Precision `0.7038`, Recall `0.6220`, F1 `0.6604`, ROC-AUC `0.7970`
- Hold-out test (`OOF threshold=0.335`): Accuracy `0.69295`, Precision `0.6054`, Recall `0.8152`, F1 `0.6948`, ROC-AUC `0.7970`

*(Original training run libraries recorded in `manifest.json`: `numpy 2.3.3`, `pandas 2.3.3`, `scikit-learn 1.9.1`, `scipy 1.16.2`, `xgboost 3.4.1`.)*

### Individual Experiment Scripts
```bash
# Additional model benchmarks (leakage-free fold-local preprocessing)
python experiments/svm_experiment.py
python experiments/knn_experiment.py

# Diagnostics, interpretability, and statistical comparisons
python experiments/error_analysis.py
python experiments/ablation_study.py
python experiments/learning_curves.py
python experiments/feature_selection_analysis.py
python experiments/model_robustness.py
python experiments/statistical_model_comparison.py
python experiments/clustering_extended_analysis.py
python experiments/advanced_shap_analysis.py
python experiments/shap_audit.py

# Run legacy master suite sequentially
python experiments/run_all_experiments.py
```

### Unsupervised Clustering & SHAP Generation
```bash
python src/run_clustering.py
python src/run_archetype_affinity.py
python src/run_shap_analysis.py
```

---

## 7. Automated Verification (Tests & CI)

Run the full pytest suite from the repository root:

```bash
python -m pytest -q
```

Verified result: **149 passed, 0 failed** (with 28 non-fatal library warnings).

GitHub Actions (`.github/workflows/ci.yml`) automatically installs `requirements.txt` and runs `python -m pytest -q` on every push and pull request targeting `main`.

---

## 8. Launching the Web Application

**Local safe server (recommended for development/demo):**
```bash
python app.py
```
Available routes on `http://127.0.0.1:5000`:
- `/` — Interactive compatibility predictor with live SHAP XAI breakdown
- `/dashboard` — Model performance & benchmark dashboard
- `/archetypes` — Exploratory personality archetype viewer
- `/batch-inference` — Batch CSV prediction upload
- `/data-quality`, `/eda`, `/benchmark`, `/statistics` — Analytics views
- `/api/health` & `/api/model-info` — Health and metadata JSON endpoints

**Production WSGI examples:**
```bash
# Windows
waitress-serve --host=127.0.0.1 --port=5000 app:app

# Linux / macOS
gunicorn --bind 0.0.0.0:5000 app:app
```

---

## 9. Release Tagging

Once all pull requests are merged and GitHub Actions CI is green on `main`:

```bash
git checkout main
git pull --ff-only origin main
git tag -a v2.0.0 -m "Final 20/20 academic release"
git push origin v2.0.0
```
