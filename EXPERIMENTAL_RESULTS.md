# 📊 Experimental Results & Benchmark Analysis — Cupid AI

> **Dataset:** Cupid Matchmaking Dataset (100,000 observations, 80,000 Train / 20,000 Test)  
> **Evaluation Date:** November 2026  
> **Target:** Binary Compatibility Classification (`compatible` $\in \{0, 1\}$)  
> **Status:** Recorded project results; see the verification notes below.

The raw dataset contains 100,000 observations: 57,119 class 0 (57.119%) and 42,881 class 1 (42.881%). This is a moderately imbalanced target, not a 50/50 split.

---

## 1. Executive Summary of Experimental Findings

The saved **Tuned XGBoost** model was evaluated on the existing stratified hold-out set of 20,000 pairs. Re-evaluation using the saved model and preprocessor gives **Accuracy 0.72645**, **Precision 0.704249**, **Recall 0.624184**, **F1 0.661804**, and **ROC-AUC 0.796871**. These are predictive metrics on the supplied synthetic dataset; they do not establish real-world romantic compatibility.

The results CSV records Logistic Regression at **ROC-AUC 0.7934** and **F1 0.6574**. This row, like the other non-tuned rows below, was not independently re-evaluated during this documentation update. The fitted preprocessing artifact produces 73 columns, including 17 derived dyadic features. These scores describe prediction of the dataset's synthetic label and should not be interpreted as evidence about real relationships.

---

## 2. Supervised Learning Model Comparison

The table below reproduces the five rows in `results/model_comparison.csv`. Only the Tuned XGBoost row was independently re-evaluated from the saved artifacts in this review; the other rows are recorded values and have not been independently re-evaluated here. The separate `results/tables/model_comparison.csv` contains four different rows and is not used as the source for this table.

| Model Paradigm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| **Logistic Regression** | 0.7235 | 0.7013 | 0.6186 | 0.6574 | 0.7934 |
| **Decision Tree** | 0.6868 | 0.6577 | 0.5623 | 0.6062 | 0.7253 |
| **Random Forest** | 0.7168 | 0.6991 | 0.5958 | 0.6434 | 0.7882 |
| **XGBoost** | 0.7241 | 0.7016 | 0.6206 | 0.6586 | 0.7960 |
| **Tuned XGBoost** | **0.7265** | **0.7042** | **0.6242** | **0.6618** | **0.7969** |

```text
Performance Metrics Radar Summary
──────────────────────────────────────────────────────────────────
Metric             Logistic Reg.    Random Forest    Tuned XGBoost
──────────────────────────────────────────────────────────────────
Accuracy              72.35%           71.68%           72.65% ★
Precision             70.13%           69.91%           70.42% ★
Recall                61.86%           59.58%           62.42% ★
F1-Score              65.74%           64.34%           66.18% ★
ROC-AUC               0.7934           0.7882           0.7969 ★
──────────────────────────────────────────────────────────────────
```

---

## 3. Stratified Cross-Validation Dynamics

To verify fold-to-fold generalization and guard against partition variance, 3-fold Stratified Cross-Validation was conducted across the 80,000 training observations with full fold-wise preprocessor isolation:

| Evaluated Model | Fold 1 (F1) | Fold 2 (F1) | Fold 3 (F1) | Mean F1-Score | Standard Deviation ($\sigma$) |
|---|:---:|:---:|:---:|:---:|:---:|
| **Decision Tree** | 0.6071 | 0.6113 | 0.5990 | 0.6058 | $\pm$ 0.0051 |
| **Random Forest** | 0.6460 | 0.6473 | 0.6421 | 0.6452 | $\pm$ 0.0022 |
| **Logistic Regression** | 0.6634 | 0.6603 | 0.6582 | 0.6607 | $\pm$ 0.0021 |
| **XGBoost (Default)** | 0.6631 | 0.6623 | 0.6572 | 0.6609 | $\pm$ 0.0026 |
| **Tuned XGBoost (RandomizedSearch)** | — | — | — | **0.660766** | Not recorded in the matching summary |

The tuned model's saved summary reports best CV F1 **0.660766**. No matching fold-wise standard deviation is available in that summary. Similar fold scores describe variation across these partitions; they do not prove the absence of overfitting.

---

## 4. Hyperparameter Optimization Trajectory

The current training code configures a 6-draw `RandomizedSearchCV` over five parameters, with 3-fold stratified CV and F1 scoring. The saved model and `results/summary.json` record the winning parameters and best CV F1 shown below:

| Parameter | Recorded best value |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 6 |
| `learning_rate` | 0.12 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.8 |
| Best CV F1 | 0.660766 |

The existing `results/tables/tuning_results.csv` has a different schema and score range from the current search configuration. Its trial rows are not used as evidence here, and no per-trial ranking is reported.

---

## 5. Unsupervised Clustering Evaluation

The clustering script samples **15,000 Partner A profiles** and evaluates three algorithms across eight personality dimensions (`openness`, `extraversion`, `agreeableness`, `conscientiousness`, `chronotype`, `spontaneity`, `emotional_expressiveness`, `career_ambition`). The values below are those recorded in `results/tables/clustering_comparison.csv`; they were not recomputed in this review.

| Algorithm | Clusters ($k$) | Noise Points | Noise Ratio | Silhouette Score | Davies-Bouldin | Calinski-Harabasz |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **K-Means ($k=4$)** | **4** | **0** | **0.00%** | **0.0851** | **2.4191** | **1310.61** |
| **Ward Hierarchical ($k=4$)** | 4 | 0 | 0.00% | 0.0277 | 3.2865 | 239.20 |
| **DBSCAN ($\epsilon=1.85$)** | 1 | 23 | 0.15% | N/A (1 cluster) | N/A | N/A |

The silhouette values (0.0851 for K-Means and 0.0277 for Ward) indicate weak separation. DBSCAN returns one cluster and 23 noise points, so its multi-cluster quality metrics are undefined. These outputs support exploratory cluster descriptions only; they do not establish clearly separated or stable archetypes.

---

## 6. The 4 Empirical Archetypes & Cross-Affinity Matrix

### 6.1 Archetype Centroid Coordinates

| Centroid Dimension | 0. Grounded Stabilizers | 1. Dynamic Visionaries | 2. Spontaneous Socializers | 3. Independent Thinkers |
|---|:---:|:---:|:---:|:---:|
| **Population Share** | **23.3%** | **25.7%** | **25.9%** | **25.1%** |
| `openness` | 0.50 | 0.47 | 0.52 | 0.50 |
| `extraversion` | 0.40 | **0.65** | 0.35 | **0.61** |
| `agreeableness` | **0.68** | 0.60 | 0.29 | 0.45 |
| `conscientiousness` | 0.45 | **0.65** | **0.56** | 0.31 |
| `chronotype` | 0.44 | 0.60 | 0.54 | 0.42 |
| `spontaneity` | **0.53** | 0.40 | 0.44 | **0.63** |
| `emotional_expressiveness` | 0.32 | **0.61** | 0.44 | **0.61** |
| `career_ambition` | 0.48 | 0.49 | 0.51 | 0.51 |

### 6.2 Cross-Archetype Compatibility Affinity Matrix (%)

| Partner A \ Partner B | 0. Grounded Stabilizers | 1. Dynamic Visionaries | 2. Spontaneous Socializers | 3. Independent Thinkers |
|---|:---:|:---:|:---:|:---:|
| **0. Grounded Stabilizers** | **49.05%** | 41.20% | 42.60% | 39.76% |
| **1. Dynamic Visionaries** | 40.49% | **49.68%** | 42.73% | 40.12% |
| **2. Spontaneous Socializers** | 42.67% | 42.80% | **49.13%** | 39.35% |
| **3. Independent Thinkers** | 37.43% | 39.19% | 38.49% | **51.29%** 🏆 |

These affinity values are descriptive rates recorded for the project's synthetic dataset and predefined archetype assignments. They should not be presented as sociological findings or generalized to real populations without independent validation.

## Related project documents

- [Evaluation verification report](docs/EVALUATION_REPORT.md)
- [Dataset documentation](docs/DATASET_DOCUMENTATION.md)
- [Preprocessing and model methodology](docs/ENHANCED_METHODOLOGY.md)
- [Project overview](README.md)
