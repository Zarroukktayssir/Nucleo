# Guide de démonstration (validation, 5 à 7 minutes)

## Avant la séance (la veille)

1. Lancez `lancer.bat` une première fois, pour que l'installation soit faite.
2. Lancez `python -m pytest -q` : le résultat attendu est **20 passed**. LIME officiel est inclus dans le projet : aucun test n'est sauté.
3. Le jour J, lancez `lancer.bat` cinq minutes avant. Vérifiez que la pastille en haut à droite indique **« serveur connecté »**.

Plan de secours : si le réseau de la salle bloque Google Fonts, l'interface utilise des polices système. Rien d'autre ne dépend d'Internet.

## Déroulé

**1. Le problème (30 s), onglet « Le projet ».**
Le jeu WDBC compte 569 patientes et 30 mesures de noyaux. L'article annonce 98,8 % d'exactitude avec un réseau de 15 neurones choisis par Taguchi. Notre travail consiste à le reproduire, puis à l'expliquer.

**2. La reproduction (1 min 30), onglet « Méthode des auteurs ».**
- Montrez le tableau des réglages et ses étiquettes de source : *article*, *MATLAB*, *choix*. Le message : rien n'est inventé ; ce que l'article ne dit pas vient des réglages par défaut de l'outil qu'il cite.
- Montrez les trois chiffres du haut : 96,5 % ± 1,2 sur le test, contre 98,8 % pour l'article.
- Montrez la figure des 30 essais. Notre dispersion est réaliste : avec 170 cas, une erreur vaut 0,6 point. L'article montre une dispersion très faible, et certaines de ses valeurs sont impossibles avec 170 cas.
- Montrez la courbe d'apprentissage : l'arrêt anticipé se produit vers 25 à 30 époques, comme la figure 5 de l'article.

**2 bis. Notre méthodologie (1 min), onglet « Notre méthodologie ».**
Parcourez les 7 étapes de la présentation. Étape 4 : Taguchi retient 20 neurones et la validation croisée 18, mais toutes les tailles se valent à 0,4 point près. Étape 6 : la régression logistique (97,4 %) et la SVM (97,1 %) font jeu égal avec les réseaux. Montrez aussi le tableau 5 de l'onglet précédent : dans l'article, Boosted Trees et RUSBoost valent 62,7 %, soit exactement « toujours bénin ».

**3. Une prédiction en direct (1 min), onglet « Prédire ».**
- Cliquez sur **« Exemple malin »**. Le réseau répond « Cancéreux », et le bandeau vert confirme que c'est la vraie classe.
- Cliquez sur **« Cas de test au hasard »**. Il s'agit d'un cas jamais vu ; la vraie classe s'affiche après la prédiction.

**4. Les explications (1 min 30).**
- **SHAP** : partez de la prédiction moyenne (32 %). Chaque barre déplace la probabilité, et la somme tombe exactement sur la prédiction. Sur les cas malins, les points concaves et le rayon (pire valeur) dominent.
- **LIME** : il produit des règles lisibles, par exemple « Rayon (pire valeur) > 18,94 ». Montrez le R² : c'est la fidélité du résumé. Sur un cas très net, il est faible, et l'application le signale.
- Sous chaque explication, la ligne « poids du réseau inchangés : oui » montre que les explications ne modifient pas le modèle.

**5. Laisser le professeur manipuler (1 à 2 min).**
Proposez-lui de changer une mesure : onglet « Pire valeur », champ « Aire », puis **« Prédire et expliquer »**. Une valeur hors de la plage d'entraînement est signalée en orange : le réseau extrapole.

## Questions probables

- **« Pourquoi pas 98,8 % ? »** Le hasard de MATLAB n'est pas publié. Plusieurs valeurs du tableau 3 ne peuvent pas être obtenues avec 170 cas. Un réseau scikit-learn équivalent et une régression logistique donnent aussi entre 96 et 97,5 % sur nos mêmes découpages.
- **« Pourquoi recoder MATLAB au lieu d'utiliser Keras ? »** Pour respecter l'algorithme d'entraînement (`trainscg`) et l'arrêt anticipé de l'article. Keras n'a pas `trainscg`.
- **« 31 entrées ? »** WDBC n'a que 30 mesures ; le 31ᵉ champ serait l'identifiant de la patiente, qui n'est pas une mesure.
- **« Taguchi ? »** Le tableau orthogonal de l'article n'est pas décrit assez précisément pour être rejoué. Nous rejouons sa grille de résultats (tableau 2), et 15 neurones ne s'y détache pas.
- **« LIME et SHAP ne disent pas la même chose ? »** SHAP répartit exactement la prédiction ; LIME approxime localement le réseau par une droite. Ils concordent sur les mesures principales.
