# Model Card — Cupid Tuned XGBoost

## Détails du modèle

| Élément | Valeur |
|---|---|
| Type | Classification binaire (`compatible` 0/1), XGBoost |
| Artefacts | `results/best_model.pkl`, `results/preprocessor.pkl` |
| Entrées | Paires de profils A/B, 73 variables après prétraitement |
| Hyperparamètres | 250 arbres, profondeur 5, learning rate 0,08, subsample 0,9, colsample_bytree 0,7 |
| Seuil appliqué par l'application | 0,5 (seuil OOF 0,335 mesuré mais non appliqué) |
| Auteurs | Équipe DM_PROJECT (projet académique) |

## Usage prévu

Démonstration pédagogique d'une chaîne de data mining : préparation, comparaison de modèles, explicabilité et application web.

**Usages exclus :** recommandation ou filtrage de personnes réelles, décisions affectant des individus, conclusions psychologiques ou sociologiques.

## Données

100 000 paires **synthétiques** (style questionnaire OkCupid). Classes : 57 119 non compatibles (57,12 %), 42 881 compatibles (42,88 %). Découpage stratifié 80/20 (`random_state=42`). Voir [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md).

`compatibility_score` et `relationship_longevity_months` ne sont pas des entrées du modèle. La durée affichée par l'application est une heuristique, pas une prédiction du modèle.

## Métriques (test, 20 000 paires)

| Seuil | Accuracy | Precision | Recall | F1 | ROC-AUC |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0,500 | 0,7257 | 0,7038 | 0,6220 | 0,6604 | 0,7970 |
| 0,335 | 0,6930 | 0,6054 | 0,8152 | 0,6948 | 0,7970 |

Au seuil 0,5 : PR-AUC 0,7508, score de Brier 0,1805, matrice de confusion TN 9 179 · FP 2 245 · FN 3 242 · TP 5 334.

## Équité et biais

Mesures au seuil 0,5 sur le jeu de test (âge et éducation du partenaire A, localisation de A) :

| Sous-groupe | n | Taux réel de positifs | Taux prédit | Recall | ROC-AUC |
|---|:---:|:---:|:---:|:---:|:---:|
| Âge 18–25 | 4 206 | 0,423 | 0,373 | 0,626 | 0,798 |
| Âge 26–35 | 5 264 | 0,441 | 0,385 | 0,626 | 0,801 |
| Âge 36–45 | 5 200 | 0,429 | 0,386 | 0,617 | 0,791 |
| Âge 46–55 | 5 330 | 0,421 | 0,372 | 0,619 | 0,797 |
| Éducation 1 | 2 066 | 0,405 | 0,336 | 0,585 | 0,802 |
| Éducation 3 | 6 921 | 0,444 | 0,400 | 0,638 | 0,797 |
| Éducation 5 | 2 061 | 0,399 | 0,351 | 0,616 | 0,803 |
| Rural | 3 104 | 0,421 | 0,357 | 0,615 | 0,799 |
| Suburbain | 6 994 | 0,423 | 0,374 | 0,617 | 0,798 |
| Urbain | 9 902 | 0,435 | 0,390 | 0,628 | 0,795 |
| Localisations différentes | 12 135 | 0,408 | 0,346 | 0,591 | 0,797 |
| Même localisation | 7 865 | 0,461 | 0,430 | 0,664 | 0,794 |

Les ROC-AUC sont proches entre groupes ; le recall varie davantage (0,585 à 0,664). Le jeu ne contient ni genre, ni orientation, ni origine : l'équité sur ces attributs **ne peut pas être évaluée**. Ces mesures sur données synthétiques ne garantissent rien pour une population réelle.

## Limites

- **Asymétrie :** P(A,B) diffère de P(B,A) (écart moyen 0,032, maximum 0,336 ; 4,6 % des décisions changent au seuil 0,5). Un score symétrisé est proposé mais non déployé.
- **Robustesse :** testée uniquement avec du bruit sur les huit traits de personnalité (F1 0,6546 sans bruit, 0,6097 à sigma 0,35, protocole de l'étude de robustesse).
- **Performance modérée :** 37,8 % des couples compatibles sont manqués au seuil 0,5.
- **Proximité avec un modèle linéaire :** la régression logistique atteint un ROC-AUC de 0,7934.
- **Clustering :** analyse exploratoire, hors modèle (silhouette 0,0851).

## Explicabilité

Trois premiers facteurs (moyenne |SHAP|, test) : `same_love_language` (0,6220), `avg_trait_diff` (0,4606), `diff_career_ambition` (0,3515). Ces valeurs ne sont pas causales.

## Éthique

La compatibilité amoureuse ne se réduit pas à un score. Toute réutilisation avec des données réelles exigerait le consentement, la protection des données personnelles, un audit de biais et une validation indépendante.
