#!/usr/bin/env bash
# Nucleo : installe, reproduit (si besoin) et lance l'application.
set -e
cd "$(dirname "$0")"
echo "=== Nucleo : reproduction de l'IANN (Rahman et al., 2021) ==="
if [ ! -d .venv ]; then
  echo "[1/4] Création de l'environnement Python..."
  python3 -m venv .venv
fi
. .venv/bin/activate
echo "[2/4] Installation des bibliothèques (première fois : quelques minutes)..."
python -m pip install --quiet --no-cache-dir --upgrade pip
python -m pip install --quiet --no-cache-dir -r requirements.txt
if [ ! -f modele/iann_essai1.json ]; then
  echo "[3/4] Entraînement et reproduction des expériences..."
  python -m nucleo.reproduction
else
  echo "[3/4] Modèle déjà présent : modele/iann_essai1.json"
fi
[ -f resultats/notre_methodologie/synthese.json ] || python -m nucleo.notre_methodologie
echo "[4/4] Serveur : ouvrez http://127.0.0.1:5000"
python -m nucleo.api
