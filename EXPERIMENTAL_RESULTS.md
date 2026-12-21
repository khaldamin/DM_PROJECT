# 📊 Experimental Results & Benchmark Analysis — Cupid AI

> **Dataset:** Cupid Matchmaking Dataset (100,000 observations, 80,000 Train / 20,000 Test)  
> **Evaluation Date:** December 2026  
> **Target:** Binary Compatibility Classification (`compatible` $\in \{0, 1\}$)  
> **Status:** Recorded project results; see the verification notes below.

The raw dataset contains 100,000 observations: 57,119 class 0 (57.119%) and 42,881 class 1 (42.881%). This is a moderately imbalanced target, not a 50/50 split.

---

## 1. Executive Summary

The saved **Tuned XGBoost** model, evaluated on the 20,000-pair stratified hold-out set, records **Accuracy 0.7257**, **Precision 0.7038**, **Recall 0.6220**, **F1 0.6604** and **ROC-AUC 0.7970** at threshold 0.5 (`results/summary.json`). These metrics describe prediction of a synthetic label and are not evidence about real relationships.

---

## 2. Model Comparison (external test set)

Source: `results/model_comparison.csv`.

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | 0.5 | 0.7235 | 0.7013 | 0.6186 | 0.6574 | 0.7934 |
| Decision Tree | 0.5 | 0.6868 | 0.6577 | 0.5623 | 0.6062 | 0.7253 |
| Random Forest | 0.5 | 0.7168 | 0.6991 | 0.5958 | 0.6434 | 0.7882 |
| AdaBoost | 0.5 | 0.7215 | 0.6972 | 0.6194 | 0.6560 | 0.7904 |
| XGBoost | 0.5 | 0.7241 | 0.7016 | 0.6206 | 0.6586 | 0.7960 |
| Tuned XGBoost | 0.5 | 0.7257 | 0.7038 | 0.6220 | 0.6604 | 0.7970 |
| Logistic Regression (OOF threshold) | 0.340 | 0.6917 | 0.6049 | 0.8098 | 0.6925 | 0.7934 |
| Tuned XGBoost (OOF threshold) | 0.335 | 0.6930 | 0.6054 | 0.8152 | 0.6948 | 0.7970 |

Thresholds were chosen on out-of-fold training predictions. They raise F1 and recall at the cost of precision and accuracy.

SVM is benchmarked separately on a 10,000-row training subsample (`experiments/svm_experiment.py`): tuned linear SVM F1 0.6430, ROC-AUC 0.7897. Its training size differs, so it is not directly comparable with the rows above.

### Why is Logistic Regression so close to XGBoost?

The ROC-AUC gap is 0.0035 (0.7934 vs 0.7970). A plausible explanation, not tested here, is that the engineered dyadic features (absolute differences, match indicators, distances) already encode most of the pairwise signal in a form a linear model can use, leaving little non-linear structure for boosted trees to exploit. An ablation of the derived features for both models would test this.

---

## 3. Cross-Validation and Statistical Tests

10-fold stratified CV on a 25,000-row training subset, fold-local preprocessing (`experiments/statistical_model_comparison.py`). XGBoost here uses fixed parameters (100 trees, depth 5, learning rate 0.1); it is **not** the tuned model.

| Model | Mean F1 | Std (folds) |
|---|:---:|:---:|
| Logistic Regression | 0.6625 | 0.0143 |
| XGBoost | 0.6542 | 0.0106 |
| Random Forest | 0.6376 | 0.0096 |
| Decision Tree | 0.6104 | 0.0179 |

Nadeau–Bengio corrected resampled t-test, one-sided (XGBoost > baseline), Holm–Bonferroni across three comparisons:

| XGBoost vs | Mean F1 difference | t | Raw p | Adjusted p | Significant (0.05) |
|---|:---:|:---:|:---:|:---:|:---:|
| Logistic Regression | -0.0083 | -2.12 | 0.969 | 0.969 | No |
| Decision Tree | +0.0438 | 5.76 | 0.00014 | 0.00041 | Yes |
| Random Forest | +0.0166 | 3.08 | 0.0066 | 0.0132 | Yes |

There is no evidence that this XGBoost configuration beats Logistic Regression. The one-sided test does not establish that the two are equivalent, nor that Logistic Regression is better. The results are exploratory.

---

## 4. Hyperparameter Optimization

`RandomizedSearchCV`, 24 trials, 3-fold stratified CV, F1 scoring. Best CV F1: **0.6616** (std 0.0020).

| Parameter | Best value |
|---|---:|
| `n_estimators` | 250 |
| `max_depth` | 5 |
| `learning_rate` | 0.08 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.7 |

---

## 4bis. Robustness

Five split seeds (fixed XGBoost configuration): F1 0.6572 ± 0.0037, ROC-AUC 0.7972 ± 0.0029.

**Protocol correction.** The earlier experiment added Gaussian noise to the preprocessed matrix, including binary and one-hot columns, which produced a drop of about 8 F1 points at sigma = 0.05. A diagnostic run showed the drop came from the binary columns. Noise is now added to the raw continuous traits (sigma as a fraction of each trait's training standard deviation) and derived features are recomputed. The old and new sigma scales are not directly comparable.

| Sigma | 0.00 | 0.05 | 0.10 | 0.20 | 0.35 |
|---|:---:|:---:|:---:|:---:|:---:|
| F1 | 0.6546 | 0.6587 | 0.6544 | 0.6393 | 0.6097 |
| ROC-AUC | 0.7950 | 0.7939 | 0.7908 | 0.7815 | 0.7617 |

This covers noise on the eight personality traits only (one noise draw); age, education and categorical errors are not tested.

---

## 4ter. Dyadic Symmetry (A, B) vs (B, A)

Saved Tuned XGBoost on the 20,000-pair test set:

- Absolute probability gap: mean 0.0321, 95th percentile 0.0921, maximum 0.3359.
- Decisions that flip: 4.6% at threshold 0.5, 5.3% at threshold 0.335.

| Scoring | ROC-AUC | F1 @ 0.5 | F1 @ 0.335 |
|---|:---:|:---:|:---:|
| Raw `P(A,B)` | 0.7970 | 0.6604 | 0.6948 |
| Symmetrized `(P(A,B)+P(B,A))/2` | 0.7982 | 0.6612 | 0.6964 |

Symmetrized scoring removes the order dependence by construction. It is **proposed, not deployed**: the Flask application still scores `P(A,B)`. The threshold 0.335 was selected for raw scores and should be re-selected on out-of-fold symmetrized scores before adoption. The alternative is to augment the training data with swapped pairs and retrain. `tests/test_symmetry.py` checks a 2,000-pair sample.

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
