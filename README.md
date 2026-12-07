# 💘 Cupid Matchmaking — Machine Learning Compatibility & Profiling

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-tuned-green)
![SHAP](https://img.shields.io/badge/XAI-SHAP-purple)
![Flask](https://img.shields.io/badge/Flask-web--app-lightgrey?logo=flask)
![Tests](https://img.shields.io/badge/tests-76%20test%20functions-blue)
![License](https://img.shields.io/badge/license-MIT-blue)

> **Can machine learning predict romantic compatibility and segment human temperaments?**  
> Cupid Matchmaking is an end-to-end data science and machine learning system that predicts compatibility between partner profile pairs using demographic data, Big 5 personality traits, and lifestyle metrics. It combines **supervised predictive modeling**, **unsupervised personality clustering**, **SHAP explainability**, and a **real-time Flask web application**.

---

## 📋 Table of Contents

- [Overview & Architecture](#-overview--architecture)
- [Project Structure](#-project-structure)
- [Data Description](#-data-description)
- [Feature Engineering Pipeline](#-feature-engineering-pipeline)
- [Supervised Learning Models](#-supervised-learning-models)
- [Results & Benchmark](#-results--benchmark)
- [Model Explainability (SHAP XAI)](#-model-explainability-shap-xai)
- [Unsupervised Learning & Clustering](#-unsupervised-learning--clustering)
- [Cross-Archetype Compatibility Affinity](#-cross-archetype-compatibility-affinity)
- [Web Application (Flask API)](#-web-application-flask-api)
- [Installation & Quickstart](#-installation--quickstart)
- [Running Tests](#-running-tests)
- [Guided Notebooks (01 to 07)](#-guided-notebooks-01-to-07)
- [Soutenance & Presentation](#-soutenance--presentation)

---

## 🌟 Overview & Architecture

Cupid AI provides a dual-engine architecture:
1. **Supervised Prediction Engine**: The saved Tuned XGBoost pipeline achieves an **ROC-AUC of 0.796871** and **72.645% Accuracy** on the 20,000-row hold-out test set.
2. **Unsupervised Profiling Engine**: Exploratory segmentation of a 15,000-profile sample with K-Means, Ward Hierarchical, and DBSCAN. The four K-Means groups are descriptive; the recorded silhouette score indicates weak separation.
3. **Explainable AI Layer (SHAP)**: Global feature attribution and local waterfall explanations explaining *why* a couple is compatible or incompatible.
4. **Production Web Application**: Interactive Glassmorphism UI built on Flask with real-time prediction, health checks, and metadata endpoints.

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
│   ├── 07_evaluation_tuning.ipynb           # RandomizedSearchCV & CV
├── src/
│   ├── data/
│   │   └── preprocessing.py                 # CupidDataPreprocessor pipeline
│   ├── models/
│   │   ├── base_model.py                    # OOP Abstract Base Classifier
│   │   ├── logistic_regression.py          # CupidLogisticRegression
│   │   ├── decision_tree.py                # CupidDecisionTree
│   │   ├── random_forest.py                # CupidRandomForest
│   │   ├── xgboost_model.py                # CupidXGBoost
│   │   └── clustering.py                   # KMeans, Hierarchical & DBSCAN
│   ├── evluation/                           # Metrics, Cross-Validation & Tuning
│   │   ├── metrics.py
│   │   ├── cross_validation.py
│   │   └── tuning.py
│   ├── evaluation/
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
├── tests/                                   # Pytest unit and integration suite (76 test functions)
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

The saved comparison artifact contains five reported configurations evaluated on a stratified 80% train / 20% test split. The current training script also declares an SVM, but the saved comparison contains no SVM result; it is therefore not included below.

1. **Logistic Regression**: Linear baseline with $L_2$ regularization.
2. **Decision Tree**: Non-linear tree classifier (`max_depth=12`, `min_samples_split=10`).
3. **Random Forest**: Ensemble bagging classifier with 100 trees (`max_depth=14`).
4. **XGBoost (Default)**: Gradient boosted trees with default hyperparameters.
5. **Tuned XGBoost**: Optimized via `RandomizedSearchCV` across a 5D parameter grid with 3-fold Stratified CV.

### Best Tuned Hyperparameters:
```json
{
  "n_estimators": 200,
  "max_depth": 6,
  "learning_rate": 0.12,
  "subsample": 0.9,
  "colsample_bytree": 0.8
}
```

---

## 📈 Results & Benchmark

Evaluation on the hold-out test set ($N=20,000$). The Tuned XGBoost row was independently re-evaluated from the saved model, preprocessor, and existing stratified split. The other rows below are copied from `results/model_comparison.csv`; they were not independently re-evaluated for this documentation update.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.7235 | 0.7013 | 0.6186 | 0.6574 | 0.7934 |
| Decision Tree | 0.6868 | 0.6577 | 0.5623 | 0.6062 | 0.7253 |
| Random Forest | 0.7168 | 0.6991 | 0.5958 | 0.6434 | 0.7882 |
| XGBoost | 0.7241 | 0.7016 | 0.6206 | 0.6586 | 0.7960 |
| **Tuned XGBoost** 🏆 | **0.7265** | **0.7042** | **0.6242** | **0.6618** | **0.7969** |

---

## 🔍 Model Explainability (SHAP XAI)

To satisfy modern interpretability standards, Cupid integrates **SHAP (SHapley Additive exPlanations)**:

- **Global Attribution** (`results/figures/shap_summary.png`): Identifies that `diff_career_ambition`, `personality_euclidean_dist`, `same_love_language`, and `same_location` are the dominant global drivers of compatibility.
- **Local Waterfall Attribution** (`results/figures/shap_waterfall.png`): Computes individual Shapley values for any specific profile pair, pinpointing the exact factors contributing to compatibility or creating friction.

Run SHAP generation independently:
```bash
python src/run_shap_analysis.py
```

---

## 🔮 Unsupervised Learning & Clustering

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

## 🧩 Cross-Archetype Compatibility Affinity

Cupid bridges unsupervised clustering and supervised matchmaking by evaluating the **cross-cluster compatibility rate**:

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

# 2. Install dependencies
# No dependency manifest is currently included in the repository.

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

The repository contains **140 collected test cases** across unit and integration modules. The latest full local run completed with all 140 passing. The tests cover:
- Prevention of data leakage during scaling and encoding
- Stratified cross-validation fold preprocessor isolation
- Flask API contract, error handling, and health endpoints
- K-Means, Hierarchical, and DBSCAN clustering logic
- SHAP global and local attribution mechanics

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

No slide deck is currently present in the repository. The dataset and methodology are documented in [`DATASET_DOCUMENTATION.md`](docs/DATASET_DOCUMENTATION.md) and [`ENHANCED_METHODOLOGY.md`](docs/ENHANCED_METHODOLOGY.md); model results and their limitations are summarized in [`EXPERIMENTAL_RESULTS.md`](EXPERIMENTAL_RESULTS.md) and [`EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).
