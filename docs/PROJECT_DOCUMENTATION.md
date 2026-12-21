# 📚 Documentation du projet Cupid Matchmaking

## Objectif

Prédire la compatibilité (0/1) d'une paire de profils à partir de 100 000 paires synthétiques.

## Données et méthode

- Classes : 57,119 % non compatibles, 42,881 % compatibles.
- Âges de 18 à 55 ans, éducation de 1 à 5.
- 73 variables : 20 numériques brutes, 17 dérivées, 36 one-hot.
- Test stratifié de 20 000 paires ; recherche d'hyperparamètres à 3 plis, 24 essais.

## Résultats principaux

| Modèle | F1 (seuil 0,5) | ROC-AUC | F1 (seuil OOF) |
|---|:---:|:---:|:---:|
| Logistic Regression | 0,6574 | 0,7934 | 0,6925 (0,340) |
| Tuned XGBoost | 0,6604 | 0,7970 | 0,6948 (0,335) |

Le clustering est une **analyse exploratoire annexe, hors pipeline prédictif**.

## Installation

```bash
pip install -r requirements.txt   # Python 3.12+
python -m pytest -q               # 169 tests
python app.py                     # http://localhost:5000
```

## Soutenance

Les diapositives sont dans [slides_soutenance.md](../slides_soutenance.md) (format Marp).

## Index

| Document | Contenu |
|---|---|
| [README](../README.md) | Point d'entrée |
| [Model Card](MODEL_CARD.md) | Usage, limites, équité |
| [Résultats expérimentaux](../EXPERIMENTAL_RESULTS.md) | Benchmark, tests statistiques, robustesse |
| [Dataset](DATASET_DOCUMENTATION.md) | Description des données |
| [Méthodologie](ENHANCED_METHODOLOGY.md) | Prétraitement et modèles |
| [Expériences ML](ML_EXPERIMENTS.md) | Traçabilité des exécutions |
| [Audit SHAP](SHAP_AUDIT.md) | Instantané historique |
| [Reproductibilité](REPRODUCIBILITY_GUIDE.md) | Installation et empreintes |
