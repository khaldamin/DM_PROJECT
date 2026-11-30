# 📚 Documentation complète du projet *Cupid Matchmaking*

## 🎤 Résumé de présentation

```
---
marp: true
theme: default
paginate: true
header: "Cupid AI — Data Mining & Matchmaking Prediction"
footer: "DM_PROJECT — Soutenance de Projet Machine Learning"
---

# 💘 Cupid Matchmaking
### Prédiction de la Compatibilité Relationnelle & Segmentation des Personnalités

*Auteurs : Équipe DM_PROJECT*
*Date : Novembre 2026*
*Dépôt GitHub : https://github.com/khaldamin/DM_PROJECT*
```

Le dépôt ne contient pas de fichier de diapositives. Pour préparer la présentation, consulter aussi la [documentation du dataset](DATASET_DOCUMENTATION.md), la [méthodologie](ENHANCED_METHODOLOGY.md), les [résultats expérimentaux](../EXPERIMENTAL_RESULTS.md) et le [rapport d'évaluation](EVALUATION_REPORT.md).

## 📊 Données et méthode vérifiées

Le dataset contient 100 000 paires : `compatible=0` représente 57 119 observations (57,119 %) et `compatible=1` 42 881 (42,881 %). Les âges observés vont de 18 à 55 ans et les valeurs d'éducation de 1 à 5. Le préprocesseur sauvegardé produit 73 colonnes (20 numériques brutes, 17 dérivées et 36 one-hot). Le dépôt comprend sept notebooks, numérotés de 01 à 07, et le pipeline d'entraînement utilise une validation croisée stratifiée à trois plis.

---

## 📄 README (extraits principaux)

````markdown
# 💘 Cupid Matchmaking — Machine Learning Compatibility & Profiling

> Can machine learning predict romantic compatibility and segment human temperaments?

## 📋 Table of Contents
- Overview & Architecture
- Project Structure
- Data Description
- Feature Engineering Pipeline
- Supervised Learning Models
- Results & Benchmark
- Model Explainability (SHAP XAI)
- Unsupervised Learning & Clustering
- Web Application (Flask API)
- Installation & Quickstart
- Running Tests
- Guided Notebooks (01 to 07)
- Soutenance & Presentation

## ⚙️ Installation & Quickstart
```bash
# No dependency manifest is currently included in the repository.
python app.py            # launch Flask UI
```

## ✅ Tests
```bash
python -m pytest tests/ -v
```

## 📈 Results & Benchmark
| Model | Accuracy | Precision | Recall | F1-Score | ROC‑AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7235 | 0.7013 | 0.6186 | 0.6574 | 0.7934 |
| Decision Tree | 0.6868 | 0.6577 | 0.5623 | 0.6062 | 0.7253 |
| Random Forest | 0.7168 | 0.6991 | 0.5958 | 0.6434 | 0.7882 |
| XGBoost | 0.7241 | 0.7016 | 0.6206 | 0.6586 | 0.7960 |
| **Tuned XGBoost** 🏆 | **0.7265** | **0.7042** | **0.6242** | **0.6618** | **0.7969** |
```

The Tuned XGBoost row was re-evaluated from the saved model and preprocessor on the existing stratified test split. The other rows reproduce the values stored in `results/model_comparison.csv` and were not independently re-evaluated for this documentation update. The current training code also declares an SVM, but no SVM row is available in that results file.

Le [README complet](../README.md) est le point d'entrée de la documentation du dépôt.
````
---

## 📦 Dépendances

Aucun fichier de dépendances n'est actuellement présent à la racine du dépôt. La commande `pip install -r requirement.txt` citée dans l'ancien README ne correspond donc pas à un fichier livré. Les versions nécessaires doivent être recensées dans un manifeste avant de pouvoir garantir une installation reproductible.

---

*Cette documentation regroupe la présentation, le README et les dépendances du projet pour faciliter la remise et la revue.*
