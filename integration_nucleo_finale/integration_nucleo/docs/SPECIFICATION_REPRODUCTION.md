# Spécification de la reproduction — IANN (Rahman et al., 2021)

**Article de référence :** Rahman M.A., Muniyandi R.C., Albashish D., Rahman M.M., Usman O.L. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer.* PeerJ Computer Science 7:e344. DOI 10.7717/peerj-cs.344. Le modèle y est appelé « Improved-ANN » (IANN).

Ce document fixe, avant tout calcul, ce que l'on reproduit et d'où vient chaque choix.
Légende de la colonne « Source » :

- **[A p.X]** : écrit explicitement dans l'article, page X (numérotation « X/27 » du PDF) ;
- **[M]** : non écrit dans l'article, mais imposé par l'outil que l'article déclare avoir utilisé, *MATLAB R2017b, Neural Network Pattern Recognition Tool, `patternnet`* [A p.10, p.14], avec ses réglages par défaut ;
- **[C]** : choix de notre part, parce que l'article ne tranche pas ; chaque [C] est signalé dans l'application et dans le rapport.

## 1. Données

| Élément | Valeur retenue | Source |
|---|---|---|
| Jeu de données | Wisconsin Diagnostic Breast Cancer (WDBC, UCI) | [A p.1, p.6] |
| Nombre de cas | 569 : 357 « normaux » (bénins), 212 « cancéreux » (malins) | [A p.6] |
| Variables d'entrée | 30 caractéristiques réelles : 10 mesures du noyau (rayon, texture, périmètre, aire, lissage, compacité, concavité, points concaves, symétrie, dimension fractale) × 3 statistiques (moyenne, erreur standard, pire valeur) | [A p.6] |
| Identifiant | Retiré (ce n'est pas une mesure) | [A p.6] liste « 1 ID number » ; [C] |
| Valeurs manquantes | Aucune | [A p.6] |
| Copie utilisée | Copie UCI distribuée avec scikit-learn (`load_breast_cancer`), identique au fichier `wdbc.data` ; un CSV UCI peut être fourni à la place | [C] |

**Écart signalé :** l'article écrit « 31 input neurons » [A p.14]. WDBC n'a que 30 caractéristiques une fois l'identifiant et le diagnostic retirés ; nous utilisons **30 entrées**. Garder l'identifiant comme entrée serait une erreur méthodologique, et rien dans l'article ne le demande.

## 2. Prétraitement

| Élément | Valeur retenue | Source |
|---|---|---|
| « Filtrage du bruit » | **Non appliqué** : l'article le mentionne sans le décrire | [A p.10] ; [C] |
| Retrait des lignes constantes | `removeconstantrows` (aucune des 30 variables n'est constante : sans effet) | [M] |
| Mise à l'échelle | `mapminmax` : chaque variable ramenée sur [−1, 1] avec le min et le max **des 399 cas transmis à l'entraînement** (MATLAB règle la mise à l'échelle sur toutes les données passées à `train`, avant division) | [M] |
| Codage de la cible | 2 sorties « one-hot » : classe 1 = normal (bénin), classe 2 = cancéreux (malin) | [A p.17–18, fig. 8 et 10] |

## 3. Architecture

| Élément | Valeur retenue | Source |
|---|---|---|
| Type | Réseau à propagation avant, une couche cachée (`patternnet`) | [A p.10] |
| Neurones cachés | **15** | [A p.1, p.13, p.14] |
| Activation cachée | Sigmoïde → dans `patternnet`, c'est la sigmoïde tangente hyperbolique **`tansig`** | [A p.10] ; [M] |
| Sortie | 2 neurones, **softmax** | [A p.10–11, fig. 3] |
| Fonction de coût | **Entropie croisée** (`crossentropy`, moyenne sur tous les éléments de sortie) | [A p.14, fig. 5] ; [M] |
| Initialisation | `initnw` : Nguyen-Widrow pour la couche cachée ; uniforme sur [−1, 1] pour la couche softmax (plage active infinie) | [M] |
| Régularisation | Aucune (valeur par défaut 0) | [M] |

## 4. Entraînement

| Élément | Valeur retenue | Source |
|---|---|---|
| Algorithme | « Gradient descent » dans le texte [A p.10] → la fonction d'entraînement par défaut de `patternnet` est **`trainscg`**, une descente de gradient conjugué mis à l'échelle (Møller, 1993) | [A p.10] ; [M] |
| Paramètres `trainscg` | `sigma` = 5·10⁻⁵, `lambda` = 5·10⁻⁷ | [M] |
| Époques maximum | 1 000 | [M] |
| Gradient minimum | 10⁻⁶ | [M] |
| Arrêt anticipé | Après **6 échecs de validation** consécutifs (`max_fail`) ; le réseau rendu est celui de la meilleure époque de validation | [A p.14, fig. 5–6 : meilleur à l'époque 20, arrêt à 26] ; [M] |
| Indice de cohérence | Les 26 époques et les 6 échecs de validation des figures 5–6 sont typiques de `trainscg` ; une descente de gradient simple demanderait des milliers d'époques | [A p.14–15] |

## 5. Découpage et protocole de test

| Élément | Valeur retenue | Source |
|---|---|---|
| Mise de côté | 569 cas divisés **au hasard** : **399** (70 %) pour l'entraînement, **170** (30 %) pour le test final | [A p.14] ; confirmé par la figure 10 (106+1+1+62 = 170) [A p.20] |
| Division interne | Les 399 divisés au hasard (`dividerand`) : **279** entraînement, **60** validation, **60** test interne | [A p.14] |
| Nombre de répétitions | **30** simulations indépendantes (nouveau hasard à chaque fois) | [A p.14, tableau 3] |
| Stratification | Non (le texte dit « au hasard » ; `dividerand` ne stratifie pas) | [A p.14] ; [M] |
| Modèle servi par l'application | Celui de l'**essai n° 1** (graine fixée à l'avance), pas le meilleur des 30 | [C] |

## 6. Métriques

| Élément | Valeur retenue | Source |
|---|---|---|
| Exactitude | (VP+VN)/(VP+VN+FP+FN) × 100 | [A p.11] |
| Classe positive | **normal** (classe 1 de la matrice MATLAB) : la sensibilité du tableau 4 vaut 247/250 = 98,8 % (normaux bien classés) | [A p.17, tableau 4] |
| Sensibilité, spécificité, F-score | Calculées sur la matrice de confusion, classe positive « normal » | [A p.18, tableau 4] |
| Matrices de confusion | Sur les 399 cas (figure 8) et sur les 170 cas mis de côté (figure 10) | [A p.17, p.20] |
| ROC et aire sous la courbe | Sur l'entraînement (fig. 9) et sur le test (fig. 11) | [A p.19, p.21] |

**Incohérence signalée dans l'article :** au tableau 4, le F-score « test » (98,8 %) ne correspond pas à la matrice de la figure 10 (précision 106/107, rappel 106/107 → F = 99,1 %). Nous recalculons nos métriques depuis nos matrices, sans recopier ce chiffre.

## 7. Expériences à reproduire

| Article | Ce que nous faisons | Remarque |
|---|---|---|
| Tableau 3 (30 essais, moyenne test 98,8 %) | 30 essais du protocole §5 ; exactitudes entraînement / validation / test interne / test 170 | Résultat principal |
| Tableau 4 et figures 8, 10 | Matrices et métriques de l'essai n° 1, puis moyenne ± écart-type sur 30 | |
| Figures 5–6 | Courbe d'entropie croisée et suivi de validation de l'essai n° 1 | Époque du meilleur réseau, époque d'arrêt |
| Figures 9, 11 | Courbes ROC entraînement et test | |
| Tableau 2 (10 à 20 neurones × 4 découpages) | Un essai par case, comme l'article ; puis moyenne sur 30 essais par case **(ajout de notre part, signalé)** | Le tableau orthogonal L21(2²⁰) de l'article [A p.7] n'est pas assez décrit pour être rejoué tel quel ; nous rejouons sa grille de résultats |
| Tableau 7 (validation croisée à 10 plis, moyenne test 98,7 %) | 10 plis stratifiés (comme `cvpartition` de MATLAB avec des étiquettes) ; dans chaque pli, `patternnet` 70/15/15 sur les 9 plis d'entraînement | Stratification : [C] |
| Tableau 5 (20 classifieurs de Classification Learner) | Chaque préréglage MATLAB traduit en scikit-learn (`nucleo/comparaison.py`) : arbres à 100 / 20 / 4 divisions ; SVM linéaire, quadratique, cubique ; SVM gaussiens d'échelle √30/4, √30, 4√30 ; KNN à 1, 10, 100 voisins, cosinus, cubique, pondéré ; AdaBoost et RUSBoost (30 arbres, 20 divisions, taux 0,1) ; Bagged Trees (30 arbres) ; sous-espaces discriminant et KNN (30 modèles, 15 variables). Données standardisées pour SVM et KNN, comme Classification Learner | Validation non précisée dans l'article : nous donnons les 30 découpages de l'IANN et la validation croisée à 5 plis (défaut de Classification Learner). Échelle « automatique » des SVM polynomiaux remplacée par 1 [C] |
| Tableau 6 (autres travaux) | Cité tel quel | Méthodes et protocoles d'autres articles : non relançables |

## 8. Ce qui n'est pas reproductible à l'identique

- **Le hasard de MATLAB** (graines de `dividerand` et de `initnw`) n'est pas publié : nos chiffres ne peuvent coïncider au dixième près. Le critère de réussite est que la moyenne de nos 30 essais soit compatible avec la moyenne et la dispersion du tableau 3.
- **Le « filtrage du bruit »** n'est pas décrit : non appliqué.
- **La procédure Taguchi L21(2²⁰)** n'est pas décrite précisément (affectation des 20 facteurs, colonnes, S/N) : nous rejouons sa grille de résultats (tableau 2), pas la procédure.

## 9. Ajouts (après reproduction, sans toucher au modèle)

- **SHAP** (bibliothèque officielle, `KernelExplainer`) : contribution de chaque variable à la probabilité « cancéreux » du cas saisi.
- **LIME** (bibliothèque officielle `LimeTabularExplainer` si elle est installée ; sinon réimplémentation fidèle de son algorithme par défaut) : modèle linéaire local autour du cas saisi.
- Les deux méthodes **ne font qu'interroger** le modèle (`predict_proba`) ; ses poids ne changent jamais.
