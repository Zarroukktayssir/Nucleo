# Nucleo v2 : reproduction de l'IANN (Rahman et al., 2021), avec SHAP et LIME

Projet de Machine Learning avancé, ESPRIT. Réalisé par Fayez Frikha, Nadine Zairi, Mohamed Salim Sassi, Tayssir Zarrouk, Selim Sghaier et Salma Talbi ; encadré par Fares Hasni.

- Reproduction fidèle du réseau de l'article : `patternnet` de MATLAB recodé en Python, avec 15 neurones et l'entraînement `trainscg`.
- Application web : saisie des 30 mesures, prédiction réelle par le serveur Python, explications SHAP et LIME.

## Mode image : classification d'un patch

L'interface propose deux entrées indépendantes : les 30 mesures avec SHAP/LIME, ou une image avec le CNN ResNet18 et Grad-CAM. Le checkpoint entraîné est fourni dans `modele/breast_fnac_resnet18.pt` et ses métriques de test dans `modele/breast_fnac_metrics.json`. Formats acceptés : PNG, JPG et WEBP jusqu'à 10 Mo. Le modèle classe un patch de cellule comparable aux images d'entraînement ; il ne découpe pas ni ne classe une lame entière. Grad-CAM est une visualisation approximative des activations, pas une preuve de raisonnement médical ou un diagnostic.

## Lancer l'application (Windows)

1. Installez **Python 3.10 ou plus récent** depuis python.org, en cochant « Add Python to PATH ».
2. Décompressez `nucleo_v2.zip`.
3. Double-cliquez sur **`lancer.bat`**.

La première fois, l'installation des bibliothèques prend quelques minutes. Le navigateur s'ouvre ensuite sur http://127.0.0.1:5000. Pour arrêter l'application, fermez la fenêtre noire ou appuyez sur Ctrl+C.

Sous macOS ou Linux : `bash lancer.sh`, puis ouvrez http://127.0.0.1:5000.

## Lancer à la main (toutes plateformes)

```bash
python -m venv .venv
# Windows : .venv\Scripts\activate      macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
python -m nucleo.reproduction      # environ 1 min : méthode des auteurs (tableaux 2 à 7, figures, modèle servi)
python -m nucleo.notre_methodologie # environ 30 s : nos 7 étapes (présentation)
python -m pytest -q                # tests
python -m nucleo.api               # serveur sur http://127.0.0.1:5000
```

Le modèle (`modele/iann_essai1.json`) et les résultats (`resultats/`) sont déjà fournis dans le zip. Relancer `python -m nucleo.reproduction` les régénère à l'identique, car les graines sont fixées.

## Organisation

| Chemin | Rôle |
|---|---|
| `nucleo/patternnet.py` | Le réseau de l'article : `mapminmax`, `tansig`, softmax, entropie croisée, `trainscg`, Nguyen-Widrow, arrêt après 6 échecs de validation, `dividerand` |
| `nucleo/reproduction.py` | Rejoue le tableau 3 (30 essais), le tableau 2, le tableau 7 et le contrôle, puis exporte le modèle servi (essai n° 1) |
| `nucleo/comparaison.py` | Tableau 5 : les 20 classifieurs de Classification Learner (arbres, SVM, KNN, ensembles) ; tableau 6 cité |
| `nucleo/notre_methodologie.py` | Nos 7 étapes : exploration, prétraitement, modèle de base, Taguchi contre validation croisée, évaluation, comparaison (SVM, Random Forest, régression logistique, KNN) |
| `nucleo/figures.py` | Figures de comparaison avec l'article |
| `nucleo/modele.py` | Chargement du modèle et prédiction |
| `nucleo/explications.py` | SHAP (`KernelExplainer`) et LIME |
| `vendor/lime/` | Bibliothèque LIME officielle 0.2.0.1 (Ribeiro et al., licence BSD) incluse : LIME fonctionne même si `pip install lime` échoue |
| `nucleo/lime_local.py` | Réimplémentation de LIME, en dernier recours ; un test vérifie qu'elle donne les mêmes poids que la bibliothèque officielle |
| `nucleo/api.py` | Serveur Flask et API |
| `interface/index.html` | Interface en 4 onglets : Prédire, Méthode des auteurs, Notre méthodologie, Le projet |
| `tests/test_nucleo.py` | 20 tests (LIME officiel compris) |
| `docs/` | Spécification, rapport de reproduction, guide de démonstration |

## API

| Requête | Réponse |
|---|---|
| `GET /api/sante` | État du serveur, version de SHAP, LIME officiel ou local |
| `GET /api/info` | Architecture, entraînement, résultats, chiffres de l'article |
| `GET /api/exemples`, `GET /api/cas_test?i=` | Cas réels du test mis de côté (170 cas) |
| `POST /api/predire` `{"valeurs": {...30 mesures...}}` | Classe et probabilités calculées par le réseau |
| `POST /api/expliquer` `{"valeurs": {...}, "methode": "shap" ou "lime"}` | Explication du cas saisi |

Outil pédagogique de reproduction d'un article : il n'établit aucun diagnostic.
