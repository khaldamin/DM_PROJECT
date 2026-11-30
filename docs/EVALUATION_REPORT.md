# Rapport de vérification des résultats scientifiques

## Périmètre

Cette note vérifie la documentation à partir des fichiers de données et résultats déjà présents dans le dépôt. Les statistiques de distribution ont été recalculées depuis les CSV. Le modèle sauvegardé a été réévalué sur le découpage test existant à l'aide du préprocesseur et des artefacts fournis. Aucun entraînement ou nouveau calcul de clustering n'a été lancé.

## Dataset et prétraitement

| Élément | Valeur vérifiée |
|---|---:|
| Observations | 100 000 |
| `compatible = 0` | 57 119 (57,119 %) |
| `compatible = 1` | 42 881 (42,881 %) |
| Âge observé, partenaires A et B | 18 à 55 ans |
| Éducation observée, partenaires A et B | Valeurs entières de 1 à 5 |
| Variables produites par le préprocesseur sauvegardé | 73 |
| Décomposition des 73 variables | 20 numériques brutes + 17 dérivées + 36 one-hot |

Le jeu nettoyé conserve les effectifs et plages indiqués. Les fichiers `cupid_cleaned.csv` et `cupid_cleaned_eda.csv` retirent `pair_id`, ajoutent `age_gap` et passent les catégories en minuscules. Le pipeline d'entraînement documenté lit le CSV brut.

Le dépôt contient **7 notebooks**, numérotés de 01 à 07. La validation croisée du pipeline actuel utilise **3 plis**.

## Modèle sauvegardé et test

Le modèle livré est **Tuned XGBoost** avec les paramètres suivants :

| Paramètre | Valeur sauvegardée |
|---|---:|
| `n_estimators` | 200 |
| `max_depth` | 6 |
| `learning_rate` | 0.12 |
| `subsample` | 0.9 |
| `colsample_bytree` | 0.8 |
| F1 CV enregistré | 0.660766 |

Les métriques suivantes ont été recalculées à partir du modèle, du préprocesseur et du découpage stratifié existants (`test_size=0.2`, `random_state=42`, 20 000 lignes) :

| Métrique | Valeur réévaluée |
|---|---:|
| Accuracy | 0.72645 |
| Precision | 0.704249 |
| Recall | 0.624184 |
| F1 | 0.661804 |
| ROC-AUC | 0.796871 |

Le F1 CV est une valeur enregistrée dans `results/summary.json`; il n'a pas été recalculé ici, car cela nécessiterait de relancer la recherche ou la validation d'apprentissage.

## Comparaison des résultats et réserves

- La ligne Tuned XGBoost de `results/model_comparison.csv` concorde avec `results/summary.json` et avec la réévaluation ci-dessus.
- Les autres lignes de `results/model_comparison.csv` sont des valeurs conservées dans le dépôt. Elles n'ont pas été réévaluées indépendamment pour ce rapport.
- `results/tables/model_comparison.csv` contient quatre lignes différentes et ne concorde pas avec le CSV racine. Il n'est pas utilisé comme source de référence dans cette note.
- `results/tables/tuning_results.csv` contient neuf essais portant sur deux paramètres et des scores différents de la recherche actuelle décrite dans `src/train_and_evaluate.py`. Sa provenance n'étant pas établie, ses essais ne sont pas utilisés pour justifier les paramètres gagnants.
- Le code d'entraînement déclare également un SVM, mais aucun résultat SVM correspondant n'est disponible dans le CSV racine.

## Clustering exploratoire

Le script de clustering échantillonne **15 000 profils du partenaire A**. Les artefacts enregistrent une silhouette de **0.0851** pour K-Means (`k=4`) et de **0.0277** pour Ward (`k=4`). DBSCAN retourne un seul cluster et 23 points de bruit (0,15 %); ses autres métriques ne sont pas définies pour un seul cluster.

Ces scores indiquent une séparation faible. Les noms attribués aux groupes peuvent servir de descriptions exploratoires, mais ne valident pas quatre types de personnalité distincts ou stables.

## Références du projet

- [Documentation du dataset](DATASET_DOCUMENTATION.md)
- [Méthodologie](ENHANCED_METHODOLOGY.md)
- [Résultats expérimentaux détaillés](../EXPERIMENTAL_RESULTS.md)
- [Présentation générale du projet](PROJECT_DOCUMENTATION.md)
- Résultats machine lisibles : `results/summary.json`, `results/model_comparison.csv`, `results/tables/cross_validation.csv` et `results/tables/clustering_comparison.csv`.
