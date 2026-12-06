# Ouvrir et essayer Nucleo dans VS Code

## Une seule fois

1. Installez **Python 3.10 ou plus récent** depuis python.org. Sous Windows, cochez **« Add Python to PATH »**.
2. Installez **VS Code**, puis l'extension **Python** de Microsoft (VS Code la propose à l'ouverture du dossier).
3. Décompressez `nucleo_v2.zip`. Dans VS Code, ouvrez le dossier avec **Fichier → Ouvrir le dossier… → `nucleo_v2`**.
4. Ouvrez un terminal avec **Terminal → Nouveau terminal**, puis tapez :

   **Windows**
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
   **macOS / Linux**
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   L'installation prend quelques minutes.
5. En bas à droite de VS Code, vérifiez que l'interpréteur est bien celui de `.venv`. Sinon : **Ctrl+Maj+P**, puis « Python: Select Interpreter », puis `.venv`.

Si PowerShell refuse `activate` (« l'exécution de scripts est désactivée »), tapez d'abord :
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis répondez O.

## Essayer

Ouvrez l'onglet **Exécuter et déboguer** (Ctrl+Maj+D), choisissez une configuration dans la liste, puis cliquez sur ▶ :

| Configuration | Ce qu'elle fait |
|---|---|
| **1. Lancer l'application** | Démarre le serveur et ouvre http://127.0.0.1:5000 dans le navigateur |
| **2. Refaire la reproduction** | Méthode des auteurs : 30 essais, tableaux 2 à 7 (dont les 20 classifieurs), figures, modèle (environ 1 min) |
| **2b. Refaire notre méthodologie** | Nos 7 étapes : exploration, Taguchi contre validation croisée, comparaison SVM / Random Forest / régression logistique / KNN (environ 30 s) |
| **3. Lancer les tests** | Lance les 16 tests ; on attend « 20 passed » |

Le modèle et les résultats sont déjà dans le dossier : la configuration 1 suffit pour essayer l'application.

Dans le navigateur : onglet **Prédire**, puis **Exemple malin** ou **Cas de test au hasard**. Basculez entre **SHAP** et **LIME** pour voir les explications. Pour arrêter le serveur, cliquez sur le carré rouge ■ de VS Code.

## Sans le débogueur (terminal)

```
python -m nucleo.api            # l'application
python -m nucleo.reproduction   # la reproduction
python -m pytest -q             # les tests
```

## Où regarder dans le code

- `nucleo/patternnet.py` : le réseau de l'article (15 neurones, `trainscg`, arrêt anticipé).
- `nucleo/reproduction.py` : le protocole de l'article (30 essais, 399/170 puis 279/60/60).
- `nucleo/comparaison.py` : les 20 classifieurs du tableau 5.
- `nucleo/notre_methodologie.py` : nos 7 étapes.
- `nucleo/explications.py` : SHAP et LIME.
- `nucleo/api.py` : le serveur ; `interface/index.html` : l'interface.
- `docs/` : la spécification, le rapport de reproduction et le guide de démonstration.
