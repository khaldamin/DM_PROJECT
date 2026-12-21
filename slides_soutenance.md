---
marp: true
theme: default
paginate: true
footer: "DM_PROJECT — Cupid Matchmaking"
style: section { font-size: 26px; }
---

# 💘 Cupid Matchmaking
### Prédire la compatibilité d'un couple par le Data Mining
Équipe DM_PROJECT — Soutenance

---

## Problématique
- Peut-on prédire la compatibilité à partir de deux profils ?
- Cible binaire : `compatible` (0/1)
- Objectif : comparer des modèles et expliquer leurs décisions

---

## Données
- 100 000 paires **synthétiques**
- Démographie, Big 5, style de vie
- 57,12 % non compatibles / 42,88 % compatibles
- Déséquilibre modéré : F1 et ROC-AUC, pas seulement l'accuracy

---

## EDA : points clés
- Âges 18–55, éducation 1–5
- Les différences entre partenaires portent le signal
- `compatibility_score` et la longévité sont exclus des entrées

---

## Feature engineering
- 20 variables brutes + 17 dérivées + 36 one-hot = **73**
- Écarts absolus, correspondances (langage amoureux, ville, métier)
- Distance euclidienne et score d'harmonie Big 5

---

## Protocole
- Split stratifié 80/20, `random_state=42`
- Prétraitement ajusté sur l'entraînement uniquement
- 24 essais, validation croisée à 3 plis
- Seuil choisi sur les prédictions out-of-fold

---

## Benchmark (test, seuil 0,5)
| Modèle | F1 | ROC-AUC |
|---|---|---|
| Decision Tree | 0,6062 | 0,7253 |
| Random Forest | 0,6434 | 0,7882 |
| AdaBoost | 0,6560 | 0,7904 |
| Logistic Regression | 0,6574 | 0,7934 |
| XGBoost | 0,6586 | 0,7960 |
| **Tuned XGBoost** | **0,6604** | **0,7970** |

SVM (10 000 lignes d'entraînement, non comparable) : F1 0,6430, AUC 0,7897

---

## LR ≈ XGBoost : pourquoi ?
- Écart d'AUC : 0,0035 seulement
- Hypothèse (non testée) : les variables dérivées captent déjà l'essentiel
- Nadeau–Bengio + Holm : aucune preuve que XGBoost non optimisé batte la LR (p = 0,97)
- Cela ne prouve pas l'équivalence

---

## Seuil optimal (Tuned XGBoost)
| | 0,500 | 0,335 |
|---|---|---|
| Recall | 0,622 | **0,815** |
| Precision | **0,704** | 0,605 |
| F1 | 0,660 | **0,695** |
| Accuracy | **0,726** | 0,693 |

Compromis : moins de couples manqués, plus de faux positifs. L'application reste à 0,5.

---

## Explicabilité SHAP
| Facteur | moyenne \|SHAP\| |
|---|---|
| `same_love_language` | 0,622 |
| `avg_trait_diff` | 0,461 |
| `diff_career_ambition` | 0,352 |

Langage commun : score en hausse. Écarts : score en baisse. Pas de causalité.

---

## Limites
- Données synthétiques
- Asymétrie (A,B)/(B,A) : écart moyen 0,032, 4,6 % de décisions inversées
- Robustesse testée seulement sur les traits de personnalité

---

## Clustering : exploratoire seulement
- K-Means k=4 : silhouette **0,0851** ; Ward : 0,0277
- DBSCAN : un seul cluster
- Séparation faible, **non utilisé par le modèle prédictif**

---

## Démo Flask
1. Choisir un preset (Perfect Harmony, High Friction)
2. Lancer la prédiction, lire les forces et frictions
3. Montrer `/benchmark` et le seuil
4. Montrer le bandeau sur `/archetypes`

---

## Conclusion
- Tuned XGBoost : AUC 0,797, très proche de la LR
- Le seuil OOF améliore le F1 (0,660 → 0,695)
- Suite : score symétrisé, validation sur données réelles

**Questions ?**
