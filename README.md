# 💘 Cupid Matchmaking — Machine Learning Compatibility & Profiling

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-green)
![SHAP](https://img.shields.io/badge/XAI-SHAP-purple)
![Flask](https://img.shields.io/badge/Flask-web--app-lightgrey?logo=flask)
![Tests](https://img.shields.io/badge/tests-169%20passed-brightgreen)

> **Can machine learning predict romantic compatibility and segment human temperaments?**  
> Cupid Matchmaking is an end-to-end data science and machine learning system that predicts compatibility between partner profile pairs using demographic data, Big 5 personality traits, and lifestyle metrics. It combines **supervised predictive modeling**, **SHAP explainability**, and a **Flask web application**. A personality clustering study is included as an **exploratory side analysis, outside the predictive pipeline**.

---

## 📋 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Project Structure](#-project-structure)
- [Data Description](#-data-description)
- [Feature Engineering Pipeline](#-feature-engineering-pipeline)
- [Supervised Learning Models](#-supervised-learning-models)
- [Results & Benchmark](#-results--benchmark)
- [Model Explainability (SHAP XAI)](#-model-explainability-shap-xai)
- [Exploratory Side Analysis: Clustering](#-exploratory-side-analysis-clustering)
- [Cross-Archetype Compatibility Affinity](#-cross-archetype-compatibility-affinity-exploratory)
- [Web Application (Flask API)](#-web-application-flask-api)
- [Installation & Quickstart](#-installation--quickstart)
- [Running Tests](#-running-tests)
- [Guided Notebooks (01 to 07)](#-guided-notebooks-01-to-07)
- [Soutenance & Presentation](#-soutenance--presentation)

---

## 🌟 Overview & Architecture

Cupid AI is organised around one predictive pipeline:
1. **Supervised Prediction Engine**: The saved Tuned XGBoost pipeline records an **ROC-AUC of 0.7970** and **72.57% Accuracy** (threshold 0.5) on the 20,000-row hold-out test set.
2. **Exploratory side analysis (not used by the predictive model)**: segmentation of a 15,000-profile sample with K-Means, Ward Hierarchical, and DBSCAN. The four K-Means groups are descriptive; the recorded silhouette score indicates weak separation.
3. **Explainable AI Layer (SHAP)**: Global feature attribution and local waterfall explanations explaining *why* a couple is compatible or incompatible.
4. **Web Application**: Interactive Glassmorphism UI built on Flask (course project, not a validated production service) with real-time prediction, health checks, and metadata endpoints.

---

## 🗂️ Project Structure

```
DM_PROJECT/
├── data/
│   ├── raw/
│   │   └── cupid_algorithm_dataset.csv      # 100,000 profile pairs (raw)
│   └── processed/
│       ├── cupid_cleaned.csv                # Cleaned dataset
│       └── cupid_cleaned_eda.csv            # EDA version
├── notebooks/
│   ├── 01_data_understanding_eda.ipynb      # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb               # Cleaning, encoding & scaling
│   ├── 03_logistic_regression.ipynb         # Logistic Regression baseline
│   ├── 04_decision_tree.ipynb               # Decision Tree classifier
│   ├── 05_random_forest.ipynb               # Random Forest ensemble
│   ├── 06_xgboost.ipynb                     # XGBoost gradient boosting
│   └── 07_evaluation_tuning.ipynb           # RandomizedSearchCV & CV
├── src/
│   ├── data/
│   │   └── preprocessing.py                 # CupidDataPreprocessor pipeline
│   ├── models/
│   │   ├── base_model.py                    # OOP Abstract Base Classifier
│   │   ├── logistic_regression.py          # CupidLogisticRegression
│   │   ├── decision_tree.py                # CupidDecisionTree
│   │   ├── random_forest.py                # CupidRandomForest
│   │   ├── xgboost_model.py                # CupidXGBoost
│   │   ├── adaboost_model.py               # CupidAdaBoost
│   │   ├── svm_model.py / knn_model.py     # Separate benchmarks
│   │   └── clustering.py                   # KMeans, Hierarchical & DBSCAN
│   ├── evaluation/                          # Metrics, CV, Tuning & SHAP
│   │   ├── metrics.py
│   │   ├── cross_validation.py
│   │   ├── tuning.py
│   │   └── shap_explainer.py                # Global & Local SHAP Explainability
│   ├── train_and_evaluate.py                # Full automated training pipeline
│   ├── run_clustering.py                    # Clustering pipeline & benchmarking
│   ├── run_archetype_affinity.py            # Cross-archetype affinity matrix
│   └── run_shap_analysis.py                 # SHAP figures generation script
├── results/
│   ├── best_model.pkl                       # Serialized Tuned XGBoost
│   ├── preprocessor.pkl                     # Serialized preprocessor
│   ├── summary.json                         # Best params and evaluation metrics
│   ├── figures/                             # Visualizations (ROC, SHAP, Heatmaps, PCA...)
│   └── tables/                              # Evaluation CSVs (Comparison, Affinity...)
├── docs/                                    # Dataset, methodology, and evaluation documentation
├── static/ & templates/                     # Flask Glassmorphism Frontend (HTML, CSS, JS)
├── tests/                                   # Pytest unit and integration suite (169 test cases)
└── app.py                                   # Flask web application server
```

---

## 📊 Data Description

The dataset comprises **100,000 synthetic dating profile pairs** modeled after OkCupid-style questionnaires. The target is not balanced: `compatible=0` occurs 57,119 times (57.119%) and `compatible=1` occurs 42,881 times (42.881%). Each record contains pairwise attributes for **Partner A** and **Partner B**:

| Feature Category | Variable Names | Description |
|---|---|---|
| **Demographics** | `a_age`, `b_age`, `a_education`, `b_education`, `a_location`, `b_location` | Observed ages 18-55; education codes 1-5; city |
| **Big 5 Traits** | `openness`, `extraversion`, `agreeableness`, `conscientiousness` | Core psychological dimensions on standardized scales |
| **Lifestyle & Habits** | `chronotype`, `spontaneity`, `emotional_expressiveness`, `career_ambition`, `career_field`, `love_language` | Circadian rhythm, planning style, communication style, industry |
| **Targets** | `compatible` (binary 0/1), `compatibility_score` (0-100), `relationship_longevity_months` | Primary classification target and relational longevity |

---

## ⚙️ Feature Engineering Pipeline

To capture inter-partner differences and concordance, `CupidDataPreprocessor` engineers **17 derived features** before model fitting. The fitted preprocessor produces 73 columns in total: 20 raw numeric columns, 17 derived numeric columns, and 36 one-hot columns from six categorical inputs.

| Feature Name | Calculation / Concept | Meaning |
|---|---|---|
| `age_diff` | $\|a\_age - b\_age\|$ | Age gap |
| `education_diff` | $\|a\_education - b\_education\|$ | Educational gap |
| `same_location` | $\mathbb{I}(a\_location == b\_location)$ | Geographical co-location |
| `same_career_field` | $\mathbb{I}(a\_field == b\_field)$ | Shared professional background |
| `same_love_language` | $\mathbb{I}(a\_love == b\_love)$ | Shared love language |
| `diff_*` (8 traits) | $\|a\_trait - b\_trait\|$ | Absolute divergence per psychological trait |
| `personality_euclidean_dist` | $\sqrt{\sum (a\_trait - b\_trait)^2}$ | Multidimensional Euclidean psychological distance |
| `personality_similarity_index` | $1 / (1 + \text{euclidean\_dist})$ | Inverse distance normalized similarity index |
| `avg_trait_diff` | $\frac{1}{8}\sum \|a\_trait - b\_trait\|$ | Average discrepancy across all personality traits |
| `big5_harmony_score` | Composite Big 5 harmony score | Alignment on fundamental stability traits |

---

## 🤖 Supervised Learning Models

All models use the same stratified 80/20 split (`random_state=42`). The main pipeline compares Logistic Regression, Decision Tree, Random Forest, AdaBoost, XGBoost and Tuned XGBoost. Tuning uses `RandomizedSearchCV` (24 trials, 3-fold stratified CV, F1 scoring; best CV F1 0.6616). SVM is benchmarked separately on a 10,000-row training subsample.

### Best Tuned Hyperparameters
```json
{"n_estimators": 250, "max_depth": 5, "learning_rate": 0.08, "subsample": 0.9, "colsample_bytree": 0.7}
```

---

## 📈 Results & Benchmark

Hold-out test set ($N=20,000$), source: `results/model_comparison.csv`.

| Model | Threshold | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.500 | 0.7235 | 0.7013 | 0.6186 | 0.6574 | 0.7934 |
| Decision Tree | 0.500 | 0.6868 | 0.6577 | 0.5623 | 0.6062 | 0.7253 |
| Random Forest | 0.500 | 0.7168 | 0.6991 | 0.5958 | 0.6434 | 0.7882 |
| AdaBoost | 0.500 | 0.7215 | 0.6972 | 0.6194 | 0.6560 | 0.7904 |
| XGBoost | 0.500 | 0.7241 | 0.7016 | 0.6206 | 0.6586 | 0.7960 |
| **Tuned XGBoost** 🏆 | 0.500 | **0.7257** | **0.7038** | **0.6220** | **0.6604** | **0.7970** |
| Logistic Regression (OOF threshold) | 0.340 | 0.6917 | 0.6049 | 0.8098 | 0.6925 | 0.7934 |
| Tuned XGBoost (OOF threshold) | 0.335 | 0.6930 | 0.6054 | 0.8152 | 0.6948 | 0.7970 |

- Thresholds are selected on out-of-fold training predictions only. They raise F1 and recall, and lower precision and accuracy.
- The web application still classifies at **0.5**; the optimal threshold is displayed as metadata and is not applied.
- Logistic Regression is very close to Tuned XGBoost (ROC-AUC gap 0.0035). A corrected resampled t-test on a fixed, untuned XGBoost configuration shows no evidence that it beats Logistic Regression (see [`EXPERIMENTAL_RESULTS.md`](EXPERIMENTAL_RESULTS.md)).

See also the [Model Card](docs/MODEL_CARD.md) for intended use and limitations.

---

## 🔍 Model Explainability (SHAP XAI)

To satisfy modern interpretability standards, Cupid integrates **SHAP (SHapley Additive exPlanations)**:

- **Global Attribution**: mean |SHAP| of the saved Tuned XGBoost on the 20,000 test pairs (log-odds units). The three dominant drivers are:

| Rank | Feature | Mean \|SHAP\| | Direction |
|:---:|---|:---:|---|
| 1 | `same_love_language` | 0.6220 | shared language raises the score |
| 2 | `avg_trait_diff` | 0.4606 | larger gap lowers the score |
| 3 | `diff_career_ambition` | 0.3515 | larger gap lowers the score |

`personality_euclidean_dist` ranks only 8th (0.0886). [`docs/SHAP_AUDIT.md`](docs/SHAP_AUDIT.md) is a historical snapshot (1,000 rows, earlier model): same top 3, different magnitudes. SHAP describes the model, not causal effects.
- **Local Waterfall Attribution** (`results/figures/shap_waterfall.png`): Computes individual Shapley values for any specific profile pair, pinpointing the exact factors contributing to compatibility or creating friction.

Run SHAP generation independently:
```bash
python src/run_shap_analysis.py
```

---

## 🔮 Exploratory Side Analysis: Clustering

> ⚠️ **Exploratory only — outside the predictive pipeline.** Cluster labels are not inputs of the model (K-Means silhouette = 0.0851).

User profile segmentation across 8 personality and lifestyle dimensions:

1. **K-Means**: The script compares $k \in [2, 8]$ and records a $k=4$ solution. Its silhouette score is **0.0851**, indicating weak separation rather than clearly distinct groups.
2. **Hierarchical Agglomerative Clustering**: Bottom-up merging with **Ward linkage** and dendrogram cut-off visualization.
3. **DBSCAN**: Density-based clustering with $k$-distance analysis. The recorded run finds one cluster and 23 noise points (0.15% of the 15,000-profile sample), so it does not provide a multi-cluster segmentation.

The clustering run samples **15,000 Partner A profiles**. Ward clustering has a recorded silhouette score of **0.0277**. These results support exploratory descriptions only, not claims of strong or stable archetype separation.

### 👥 Descriptive K-Means Labels:
- **Group 0 — Grounded Stabilizers (23.3%)**
- **Group 1 — Dynamic Visionaries (25.7%)**
- **Group 2 — Spontaneous Socializers (25.9%)**
- **Group 3 — Independent Thinkers (25.1%)**

These labels are informal descriptions of the recorded centroids. Given the weak silhouette scores, they should not be treated as validated personality types.

Run clustering:
```bash
python src/run_clustering.py
```

This command publishes a new versioned run under `results/experiments/clustering_pipeline/`;
it does not replace the historical figures or tables referenced below.

---

## 🧩 Cross-Archetype Compatibility Affinity (exploratory)

Descriptive compatibility rate of the synthetic labels for each pair of groups:

| Partner A \ Partner B | 0. Grounded Stabilizers | 1. Dynamic Visionaries | 2. Spontaneous Socializers | 3. Independent Thinkers |
|---|:---:|:---:|:---:|:---:|
| **0. Grounded Stabilizers** | **49.05%** | 41.20% | 42.60% | 39.76% |
| **1. Dynamic Visionaries** | 40.49% | **49.68%** | 42.73% | 40.12% |
| **2. Spontaneous Socializers** | 42.67% | 42.80% | **49.13%** | 39.35% |
| **3. Independent Thinkers** | 37.43% | 39.19% | 38.49% | **51.29%** 🏆 |

These recorded rates are stored in `results/tables/archetype_affinity_matrix.csv` and come from a separate full-dataset clustering script. They describe the synthetic labels in this dataset and are not independently recomputed here or generalized to real populations. The historical heatmap is available in `results/figures/clustering_archetype_affinity_heatmap.png`. Running `python src/run_archetype_affinity.py` publishes a new versioned candidate under `results/experiments/archetype_affinity/` instead of replacing these historical artifacts.

---

## 🌐 Web Application (Flask API)

The Flask web app exposes an interactive Glassmorphism UI and a REST API:

- `GET /` : Interactive prediction interface with presets (Perfect Harmony, Balanced Duo, Opposites Attract, High Friction).
- `POST /api/predict` : Predicts compatibility score (0-100), predicted class (0/1), estimated relationship longevity, Big 5 harmony score, and trait distances.
- `GET /api/health` : Health check confirming model and preprocessor status.
- `GET /api/model-info` : Returns model parameters, test size, and benchmark metrics from `summary.json`.

---

## 🛠️ Installation & Quickstart

```bash
# 1. Clone repository
git clone https://github.com/khaldamin/DM_PROJECT.git
cd DM_PROJECT

# 2. Create a virtual environment (Python 3.12+) and install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 3. Launch Flask Web Application
python app.py
# Open http://localhost:5000 in your browser!
```

The local launch defaults to `127.0.0.1` with Flask debug mode disabled. To
explicitly enable the development debugger, set `CUPID_ENV=development` and
`CUPID_DEBUG=1` before starting the app. Network binding is opt-in through
`CUPID_HOST`; for example, `CUPID_HOST=0.0.0.0` exposes the app on network
interfaces and should only be used when that exposure is intended. The maximum
request size is 25 MiB by default (`CUPID_MAX_UPLOAD_MB` can change it). This
default leaves room for multipart overhead above the repository's roughly
17.4 MB source CSV files. The limit applies to the complete HTTP request.

PowerShell example for local development with debug enabled:

```powershell
$env:CUPID_ENV = "development"
$env:CUPID_DEBUG = "1"
python app.py
```

Docker alternative:
```bash
docker build -t cupid .
docker run -p 5000:5000 cupid
```

See [`docs/REPRODUCIBILITY_GUIDE.md`](docs/REPRODUCIBILITY_GUIDE.md) for seeds and checksums.

To retrain models from scratch:
```bash
python src/train_and_evaluate.py
```

This writes a versioned candidate run under `results/experiments/model_training/`.
Training never promotes a candidate automatically and never writes to
`results/best_model.pkl` or `results/preprocessor.pkl`; Flask continues to load
the existing production artifacts until a separately reviewed, explicit promotion
process is performed. See
[`docs/ML_EXPERIMENTS.md`](docs/ML_EXPERIMENTS.md) for experiment provenance,
validation setup, and the commands for the additional analyses.

---

## 🧪 Running Tests

The repository contains **169 test cases** across unit and integration modules; all 169 passed on the last verification (December 2026, Python 3.12). The tests cover:
- Prevention of data leakage during scaling and encoding
- Stratified cross-validation fold preprocessor isolation
- Flask API contract, error handling, and health endpoints
- K-Means, Hierarchical, and DBSCAN clustering logic
- SHAP global and local attribution mechanics
- Dyadic symmetry (A, B) vs (B, A)

```bash
python -m pytest tests/ -v
```

---

## 📓 Guided Notebooks (01 to 07)

| Notebook | Topic |
|---|---|
| `01_data_understanding_eda.ipynb` | Dataset profiling, distributions, correlation analysis |
| `02_preprocessing.ipynb` | Handling missing values, OHE, StandardScaler, leakage prevention |
| `03_logistic_regression.ipynb` | Linear baseline, odds ratios, decision boundaries |
| `04_decision_tree.ipynb` | Decision tree depth tuning, non-linear classification |
| `05_random_forest.ipynb` | Bagging ensemble, out-of-bag validation, feature importance |
| `06_xgboost.ipynb` | Gradient boosted decision trees |
| `07_evaluation_tuning.ipynb` | RandomizedSearchCV, Stratified K-Fold, ROC/PR curves |

---

## 🎤 Soutenance & Presentation

- Slides (Marp): [`slides_soutenance.md`](slides_soutenance.md)
- [Model Card](docs/MODEL_CARD.md) · [Project documentation](docs/PROJECT_DOCUMENTATION.md) · [Experimental results](EXPERIMENTAL_RESULTS.md)
- [Dataset documentation](docs/DATASET_DOCUMENTATION.md) · [Methodology](docs/ENHANCED_METHODOLOGY.md)

```bash
npx @marp-team/marp-cli slides_soutenance.md --pptx
```
