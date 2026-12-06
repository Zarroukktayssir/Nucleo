@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === Nucleo : reproduction de l'IANN (Rahman et al., 2021) ===
if not exist .venv (
  echo [1/4] Creation de l'environnement Python...
  python -m venv .venv || (echo Python introuvable : installez Python 3.10 ou plus recent. & pause & exit /b 1)
)
call .venv\Scripts\activate.bat
echo [2/4] Installation des bibliotheques (premiere fois : quelques minutes)...
python -m pip install --quiet --no-cache-dir --upgrade pip
python -m pip install --quiet --no-cache-dir -r requirements.txt
if not exist modele\iann_essai1.json (
  echo [3/4] Entrainement et reproduction des experiences...
  python -m nucleo.reproduction
) else (
  echo [3/4] Modele deja present : modele\iann_essai1.json
)
if not exist resultats\notre_methodologie\synthese.json python -m nucleo.notre_methodologie
echo [4/4] Demarrage du serveur : ouvrez http://127.0.0.1:5000
set NUCLEO_NAVIGATEUR=1
python -m nucleo.api
pause
