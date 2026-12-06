# Rapport de reproduction : IANN de Rahman et al. (2021)

**Article :** Rahman M.A., Muniyandi R.C., Albashish D., Rahman M.M., Usman O.L. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer.* PeerJ Computer Science 7:e344.
**Projet :** Nucleo, ESPRIT. Réalisé par Fayez Frikha, Nadine Zairi, Mohamed Salim Sassi, Tayssir Zarrouk, Selim Sghaier et Salma Talbi ; encadré par Fares Hasni.

Tous les chiffres ci-dessous sont lus dans les fichiers de `resultats/`, produits par `python -m nucleo.reproduction` (graines fixes : relancer la commande redonne les mêmes valeurs). Les réglages et leurs sources sont détaillés dans `SPECIFICATION_REPRODUCTION.md`.

## 1. En bref

- Le réseau de l'article (`patternnet` de MATLAB, 15 neurones `tansig`, sortie softmax, entraînement `trainscg`, arrêt après 6 échecs de validation) a été recodé en Python et vérifié : gradient exact (écart relatif 6·10⁻¹⁰ avec les différences finies), coût d'entraînement qui ne remonte jamais.
- Le **comportement d'entraînement** est celui décrit par l'article : arrêt anticipé vers la 23ᵉ époque en moyenne (article : 26), meilleur réseau 6 époques avant l'arrêt.
- L'**exactitude de test** moyenne sur 30 essais est de **96,5 % ± 1,2** (170 cas mis de côté), contre **98,8 %** annoncés. L'écart est de 2,3 points.
- Le choix de **15 neurones** ne se détache pas des autres valeurs de 10 à 20 quand on répète les essais.

## 2. Ce qui a été reproduit

| Élément | Article | Reproduction |
|---|---|---|
| Données | WDBC, 569 cas, 30 mesures | Identique (copie UCI) |
| Réseau | 15 neurones cachés, softmax | Identique, 497 poids |
| Entraînement | `patternnet` MATLAB R2017b | `trainscg`, `tansig`, Nguyen-Widrow, `mapminmax`, `max_fail` = 6 (défauts MATLAB) |
| Protocole | 30 essais ; 399/170 puis 279/60/60 | Identique, 30 graines fixées |
| Métriques | Exactitude, sensibilité, spécificité, F-score (positif = normal), ROC | Identiques |

## 3. Résultats

### 3.1 Les 30 essais (tableau 3 de l'article)

| Exactitude moyenne (30 essais) | Article | Reproduction (moyenne ± écart-type) | Étendue |
|---|---|---|---|
| Entraînement (279 cas) | 98,5 % | 98,2 % ± 1,0 | 96,4 – 99,6 % |
| Validation (60 cas) | 98,3 % | 97,2 % ± 2,4 | 88,3 – 100 % |
| Test interne (60 cas) | — | 96,8 % ± 2,0 | 93,3 – 100 % |
| **Test mis de côté (170 cas)** | **98,8 %** | **96,5 % ± 1,2** | 94,1 – 99,4 % |
| AUC sur le test | « grande » | 0,99 ± 0,01 | 0,98 – 1,00 |
| Époques (meilleure / arrêt) | 20 / 26 | 17 / 23 | arrêt de 13 à 41 |

![Les 30 essais de l'article et les nôtres](../resultats/figures/fig_30_essais.png)

Chaque point est un essai ; le trait épais est la médiane des 30 essais. À gauche (orange), les valeurs du tableau 3 de l'article ; à droite (bleu), notre reproduction.

### 3.2 Matrices et métriques (tableau 4, figures 8 et 10)

Classe positive = « normal », comme dans l'article.

| Test | Article (figure 10) | Reproduction, moyenne des 30 essais | Reproduction, essai n° 1 |
|---|---|---|---|
| Exactitude | 98,8 % | 96,5 % | 96,5 % |
| Sensibilité (normaux reconnus) | 99,1 % | 97,9 % ± 2,0 | 100 % |
| Spécificité (cancers reconnus) | 98,4 % | 94,3 % ± 3,2 | 91,4 % |
| F-score | 98,8 % | 97,2 % ± 1,0 | 97,1 % |

![Matrices de confusion de l'essai n° 1](../resultats/figures/fig_matrices.png)

(a) Les 399 cas transmis à l'entraînement, comme la figure 8 de l'article. (b) Les 170 cas jamais vus, comme la figure 10. Pour l'essai n° 1, les 6 erreurs sont toutes des cancers classés « normaux » ; cliniquement, c'est le type d'erreur le plus grave.

### 3.3 Courbe d'apprentissage et ROC (figures 5, 6, 9 et 11)

![Courbe d'apprentissage, essai n° 1](../resultats/figures/fig_apprentissage.png)

Entropie croisée à chaque époque pour l'essai n° 1. La meilleure validation est à l'époque 26 (entropie croisée 0,017), l'arrêt à l'époque 32. Article : époque 20, arrêt à 26, entropie croisée 0,032.

![Courbes ROC, essai n° 1](../resultats/figures/fig_roc.png)

AUC de 0,994 sur les 399 cas d'entraînement et de 0,989 sur les 170 cas de test.

### 3.4 Nombre de neurones (tableau 2)

Exactitude de **validation** avec 15 neurones :

| Découpage | Article (1 essai) | Reproduction (1 essai) | Reproduction (moyenne de 30 essais, ajout) |
|---|---|---|---|
| 50/25/25 | 93,9 % | 97,2 % | 97,2 % |
| 60/20/20 | 96,2 % | 95,6 % | 97,3 % |
| 70/15/15 | 98,3 % | 100 % | 97,1 % |
| 80/10/10 | 93,8 % | 96,5 % | 97,5 % |

Avec un seul essai par case, comme l'article, le meilleur nombre de neurones change d'un découpage à l'autre : 16, 19, 15 et 10. En moyenne sur 30 essais, toutes les cases de 10 à 20 neurones tombent entre 96,6 % et 98,1 %, sans pic à 15. L'effet du nombre de neurones est plus petit que la variabilité d'un essai à l'autre. Les fichiers complets sont `tableau2_un_essai.csv` et `tableau2_30_essais.csv`.

### 3.5 Validation croisée à 10 plis (tableau 7)

| | Article | Reproduction |
|---|---|---|
| Entraînement (moyenne des 10 plis) | 98,5 % | 97,8 % |
| Test (moyenne des 10 plis) | 98,7 % | 96,7 % (de 89,5 à 100 %) |

### 3.6 Contrôle sur les mêmes 30 découpages

| Modèle | Exactitude de test (170 cas) |
|---|---|
| IANN reproduit | 96,5 % ± 1,2 |
| Régression logistique (scikit-learn) | 97,4 % ± 1,0 |
| Réseau 15 neurones tanh (scikit-learn, L-BFGS, sans arrêt anticipé) | 96,4 % ± 1,5 |

Un réseau équivalent entraîné par une autre bibliothèque obtient le même niveau. Notre chiffre ne vient donc pas d'un défaut de notre implémentation.

### 3.7 Les 20 autres classifieurs (tableau 5) et la littérature (tableau 6)

Les 20 préréglages de Classification Learner sont évalués sur les mêmes 30 découpages que l'IANN (170 cas de test), puis en validation croisée à 5 plis sur les 569 cas. Fichier : `resultats/tableau5_comparaison.csv`.

| Modèle | Article | Nous : 30 essais | Nous : CV 5 plis |
|---|---|---|---|
| Fine / Medium / Coarse Tree | 97,2 / 96,9 / 97,5 % | 92,6 / 92,6 / 92,6 % | 92,1 / 92,1 / 92,3 % |
| Linear SVM | 98,0 % | 97,1 % | 97,5 % |
| Quadratic / Cubic SVM | 97,7 / 97,0 % | 94,6 / 94,8 % | 94,4 / 94,6 % |
| Fine / Medium / Coarse Gaussian SVM | 80,7 / 97,9 / 98,1 % | 75,4 / 97,1 / 95,2 % | 77,0 / 97,7 / 95,6 % |
| Fine / Medium / Coarse KNN | 79,8 / 97,8 / 96,3 % | 95,5 / 96,0 / 92,4 % | 95,8 / 96,3 / 93,1 % |
| Cosine / Cubic / Weighted KNN | 97,1 / 97,6 / 97,8 % | 95,9 / 95,8 / 96,5 % | 96,3 / 96,3 / 96,7 % |
| Boosted / Bagged / RUSBoosted Trees | 62,7 / 97,3 / 62,7 % | 92,5 / 95,2 / 95,1 % | 93,3 / 95,3 / 95,8 % |
| Subspace Discriminant / KNN | 95,8 / 85,4 % | 96,1 / 96,4 % | 95,6 / 96,5 % |
| **IANN** | **98,8 %** | **96,5 %** | — |

![Tableau 5 : article et reproduction](../resultats/figures/fig_tableau5.png)

Pour chaque modèle, le losange donne le chiffre de l'article, et le point la moyenne ± l'écart-type de nos 30 essais. La ligne pointillée marque 62,7 %, le score d'un modèle qui répondrait toujours « bénin ».

**Ce qu'on retient :**
- Dans l'article, l'IANN dépasse les 20 modèles. Dans notre reproduction, il est au niveau des meilleurs mais ne les dépasse pas. La SVM linéaire (97,1 %), la SVM gaussienne moyenne (97,1 %) et le KNN pondéré (96,5 %) font jeu égal ou légèrement mieux, à moins d'un écart-type.
- Boosted Trees et RUSBoosted Trees valent exactement 62,7 % dans l'article, soit la part de cas bénins (357/569). Ces deux modèles ont répondu « bénin » à tous les cas, ce qui ressemble à un échec d'entraînement. Chez nous, ils dépassent 92 %.
- Le Fine Gaussian SVM est mauvais dans les deux cas : son noyau étroit lui fait apprendre les données par cœur. Le Fine KNN (79,8 %) et le Subspace KNN (85,4 %) de l'article restent inexpliqués : nous obtenons plus de 90 % même sans standardisation.
- Nos arbres de décision font environ 5 points de moins que ceux de l'article, pour une raison que nous n'avons pas identifiée. Nos SVM polynomiaux font aussi moins bien : leur échelle « automatique » de MATLAB est remplacée ici par 1.

**Tableau 6.** Les 7 travaux cités (GA-ANN 96,50 % ; SMO 97,70 % ; PSO 92,98 % ; MA+SVM 97,88 % ; APSO-NN 98,24 % ; KNN 97,51 % ; SV-NB-3-MetaClassifier 98,07 %) utilisent chacun leur propre protocole. Ils ne peuvent pas être relancés : ils sont seulement cités.

## 4. Pourquoi l'écart avec l'article

1. **Le hasard de MATLAB n'est pas publié.** Le découpage et l'initialisation diffèrent forcément, et un seul cas mal classé sur 170 représente 0,6 point.
2. **Les valeurs du tableau 3 sont surprenantes.** Avec 170 cas, une exactitude ne peut valoir que k/170 : 98,24 %, 98,82 %, 99,41 %, etc. Les valeurs 98,7 %, 98,5 %, 99,2 %, 98,6 % du tableau 3 ne correspondent à aucun k. Elles ne correspondent pas non plus à 60 cas (k/60). L'article ne précise pas sur quel ensemble porte sa colonne « test ».
3. **La dispersion de l'article est très faible.** Ses 30 exactitudes de test ont un écart-type de 0,26 point, contre 1,2 pour nous. Or, si le découpage change à chaque essai, le seul bruit d'échantillonnage sur 170 cas donne déjà environ 1,4 point (loi binomiale à 96,5 %).
4. **Incohérence du tableau 4.** La matrice de la figure 10 (106 / 1 / 1 / 62) donne un F-score de 99,1 %, pas les 98,8 % du tableau.
5. **Le prétraitement n'est pas décrit.** Le « filtrage du bruit » n'est pas défini, donc nous ne l'avons pas appliqué.

Aucune de ces observations ne prouve une erreur des auteurs. Elles montrent seulement que le chiffre de 98,8 % ne peut pas être retrouvé avec le protocole tel qu'il est décrit.

## 5. Explicabilité (ajout, sans modification du modèle)

- **SHAP** (bibliothèque `shap` 0.54.1, `KernelExplainer`). La référence est un résumé des 399 cas d'entraînement en 20 centres k-means. Pour chaque cas saisi, les 30 contributions s'additionnent exactement à la prédiction  : l'écart, de l'ordre de 10⁻¹⁶ sur les exemples vérifiés, est contrôlé par les tests. Sur les 170 cas de test, les mesures les plus influentes sont les points concaves (pire valeur) et le rayon (pire valeur), suivis des points concaves (moyenne), de la texture (pire valeur) et du périmètre (pire valeur).
- **LIME** (bibliothèque officielle `lime` 0.2.0.1, `LimeTabularExplainer`, incluse dans `vendor/` si pip ne l'installe pas) : quartiles, 5 000 voisins, noyau de largeur 0,75·√30, 10 variables, graine 0. Une réimplémentation de secours existe ; un test vérifie qu'elle donne les mêmes poids que la bibliothèque officielle, à 10⁻⁶ près. L'application affiche la fidélité locale (R²). Pour les cas très nets (probabilité proche de 0 ou de 1), le réseau est presque plat et le R² de LIME est faible. C'est une limite connue de LIME, et l'application la signale.
- Les deux méthodes n'appellent que `predict_proba`. Une empreinte SHA-256 des poids est vérifiée après chaque explication.

## 6. Fichiers

| Fichier | Contenu |
|---|---|
| `resultats/tableau3_30_essais.csv` | Les 30 essais (exactitudes, sensibilité, spécificité, F-score, AUC, époques) |
| `resultats/resume_30_essais.json` | Moyennes, écarts-types, minimum et maximum |
| `resultats/tableau2_un_essai.csv`, `tableau2_30_essais.csv` | Nombre de neurones × découpage |
| `resultats/tableau7_cv10.csv` | Validation croisée à 10 plis |
| `resultats/controle_modeles_reference.csv` | Modèles de contrôle |
| `resultats/shap_global.json` | Importance SHAP globale |
| `modele/iann_essai1.json` | Le réseau servi (poids, mise à l'échelle, historique, cas de test) |

## 7. Notre méthodologie (présentation, partie 06)

Elle comprend sept étapes, appliquées aux mêmes 30 découpages. Les 170 cas de test ne servent jamais à choisir un réglage. Code : `nucleo/notre_methodologie.py` ; résultats : `resultats/notre_methodologie/`.

1. **Comprendre.** 569 cas, 30 mesures, aucune valeur manquante. Il y a 62,7 % de bénins : la seule exactitude ne suffit donc pas, d'où le rappel et le F1. Les mesures qui séparent le mieux les classes sont les points concaves (pire valeur), le périmètre (pire valeur), les points concaves (moyenne) et le rayon (pire valeur).

   ![Exploration](../resultats/figures/fig_etape1_exploration.png)

2. **Prétraiter.** Les mesures vont de 0,001 à plus de 4 000 : on normalise. Contrairement à l'article, la normalisation est réglée sur les seuls cas d'entraînement, ce qui évite toute fuite d'information.
3. **Modèle de base.** Un réseau à 10 neurones (défaut MATLAB) obtient 96,5 % ± 1,5, avec 94,1 % de rappel des cancers.
4. **Taguchi et validation croisée.** De 10 à 20 neurones, Taguchi (rapport signal/bruit « plus grand est meilleur » sur 30 répétitions) retient **20 neurones**, et la validation croisée à 5 plis en retient **18**. Toutes les tailles donnent entre 96,4 et 96,8 % en validation croisée : le nombre de neurones compte peu sur WDBC.

   ![Choix des neurones](../resultats/figures/fig_etape4_neurones.png)

5. **Évaluer** (positif = malin), en moyenne sur 30 essais de 170 cas de test :

| Modèle | Exactitude | Précision | Rappel | F1 | AUC | Cancers manqués (30 essais) |
|---|---|---|---|---|---|---|
| Modèle de base (ANN 10 neurones) | 96,5 % | 96,5 % | 94,1 % | 95,2 % | 0,992 | 113 |
| ANN 15 neurones (normalisation sur l'entraînement) | 96,8 % | 96,5 % | 95,1 % | 95,7 % | 0,993 | 95 |
| ANN 20 neurones (notre Taguchi) | 96,3 % | 96,1 % | 94,1 % | 95,0 % | 0,992 | 114 |
| ANN, neurones choisis par validation croisée | 96,6 % | 96,2 % | 94,6 % | 95,3 % | 0,992 | 103 |
| IANN reproduit (article) | 96,5 % | 96,4 % | 94,3 % | 95,2 % | 0,992 | 110 |

6. **Comparer**, sur les mêmes découpages :

| Modèle | Exactitude | Précision | Rappel | F1 | AUC | Cancers manqués |
|---|---|---|---|---|---|---|
| Régression logistique | 97,4 % | 97,8 % | 95,4 % | 96,5 % | 0,995 | 90 |
| SVM (noyau gaussien) | 97,1 % | 97,0 % | 95,1 % | 96,0 % | 0,995 | 94 |
| KNN (k = 5) | 96,5 % | 98,2 % | 92,4 % | 95,2 % | 0,987 | 146 |
| Random Forest | 95,8 % | 94,8 % | 94,0 % | 94,3 % | 0,989 | 116 |
| IANN reproduit (article) | 96,5 % | 96,4 % | 94,3 % | 95,2 % | 0,992 | 110 |

   ![Comparaison des modèles](../resultats/figures/fig_etape6_comparaison.png)

   Le meilleur modèle est la régression logistique (97,4 %). Les réseaux de neurones, la SVM et la régression logistique sont à moins d'un point les uns des autres. Le KNN a la meilleure précision mais manque le plus de cancers.
7. **Expliquer.** SHAP et LIME (bibliothèque officielle) sont intégrés à l'application pour chaque prédiction. Voir la section 5.

**Conclusion de notre méthodologie.** Sur WDBC, choisir le nombre de neurones, par Taguchi ou par validation croisée, change peu le résultat. Régler la normalisation sur l'entraînement seul est plus propre et ne coûte rien. Un modèle simple comme la régression logistique fait au moins aussi bien que le réseau de l'article.
