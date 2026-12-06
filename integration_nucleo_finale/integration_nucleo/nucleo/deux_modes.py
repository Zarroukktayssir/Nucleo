# Extension : « Mode médecin / Mode patiente » (explications SHAP adaptées au lecteur).
"""Module autonome : il ne dépend d'aucun autre fichier du projet.

Une même prédiction du réseau IANN reproduit (essai n° 1), une même explication
SHAP, racontées de deux façons :

- Mode médecin : probabilité, contributions SHAP chiffrées (additivité vérifiée),
  stabilité de la prédiction face à de petites erreurs de mesure, synthèse.
- Mode patiente : les 30 contributions SHAP sont regroupées en 3 familles
  compréhensibles (taille des noyaux, forme du contour, aspect intérieur), puis
  traduites en phrases simples, sans jargon et sans chiffre inutile.

Rien n'est inventé : chaque phrase du mode patiente vient du signe et de la
taille des contributions SHAP. Le texte rappelle toujours que ce n'est pas un
diagnostic.

Intégration dans le serveur Flask existant (api.py), deux lignes :

    from .deux_modes import bp as modes_bp
    app.register_blueprint(modes_bp)

Puis ouvrir http://127.0.0.1:5000/deux-modes
Lancement seul : py -m nucleo.deux_modes   (port 5003)
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Blueprint, Response, jsonify, request, send_from_directory

ICI = Path(__file__).resolve().parent
CHEMIN_MODELE = ICI.parent / "modele" / "iann_essai1.json"   # le modèle servi par api.py
GRAINE_SHAP = 0
K_FOND_SHAP = 20
N_STABILITE = 200          # nombre de prédictions perturbées
BRUIT_STABILITE = 0.05     # ±5 % sur chaque mesure (erreur de mesure plausible)
SEUIL_FAMILLE = 0.05       # 5 points de probabilité : en dessous, effet jugé faible

# Les 3 familles du mode patiente (chaque mesure WDBC existe en moyenne, erreur standard, pire valeur)
FAMILLES = {
    "taille": {"titre": "Taille des noyaux", "mesures": ("rayon", "perimetre", "aire"),
               "haut": "Les noyaux des cellules sont plus grands que d'habitude.",
               "bas": "Les noyaux des cellules ont une taille habituelle.",
               "neutre": "La taille des noyaux n'a presque pas compté dans le résultat."},
    "forme": {"titre": "Forme du contour",
              "mesures": ("concavite", "points_concaves", "compacite", "lissage", "symetrie", "dimension_fractale"),
              "haut": "Le contour des noyaux est irrégulier, avec des creux.",
              "bas": "Le contour des noyaux est plutôt régulier.",
              "neutre": "La forme du contour n'a presque pas compté dans le résultat."},
    "aspect": {"titre": "Aspect intérieur", "mesures": ("texture",),
               "haut": "L'intérieur des noyaux est plus hétérogène que d'habitude.",
               "bas": "L'intérieur des noyaux a un aspect habituel.",
               "neutre": "L'aspect intérieur n'a presque pas compté dans le résultat."},
}


# --------------------------------------------------------------------------
# Le réseau (lecture seule)
# --------------------------------------------------------------------------
class Reseau:
    def __init__(self, paquet: dict):
        r = paquet["reseau"]
        self.colonnes, self.libelles, self.classes = paquet["colonnes"], paquet["libelles"], paquet["classes"]
        self.cas_test = paquet["cas_test"]
        self.xmin, self.xmax = np.array(r["xmin"]), np.array(r["xmax"])
        self.garder = np.array(r["garder"], dtype=bool)
        self.W1, self.b1 = np.array(r["W1"]), np.array(r["b1"])
        self.W2, self.b2 = np.array(r["W2"]), np.array(r["b2"])
        self.X_ref = np.array(paquet["donnees_entrainement"]["X"])
        self.y_ref = np.array(paquet["donnees_entrainement"]["y"])
        self.med_benin = np.median(self.X_ref[self.y_ref == 0], axis=0)
        self.med_malin = np.median(self.X_ref[self.y_ref == 1], axis=0)

    def _normaliser(self, X):
        g = self.garder
        return 2 * (X[:, g] - self.xmin[g]) / (self.xmax[g] - self.xmin[g]) - 1

    def predict_proba(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        a = np.tanh(self._normaliser(X) @ self.W1.T + self.b1)
        z = a @ self.W2.T + self.b2
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def famille(self, colonne: str) -> str:
        base = colonne.rsplit("_", 1)[0]          # rayon_pire -> rayon
        return next(f for f, d in FAMILLES.items() if base in d["mesures"])


@lru_cache(maxsize=1)
def reseau() -> Reseau:
    if not CHEMIN_MODELE.exists():
        raise FileNotFoundError(f"Fichier du modèle introuvable : {CHEMIN_MODELE}")
    return Reseau(json.loads(CHEMIN_MODELE.read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def _explicateur_shap():
    import shap
    m = reseau()
    return shap.KernelExplainer(lambda X: m.predict_proba(X)[:, 1], shap.kmeans(m.X_ref, K_FOND_SHAP))


def contributions(x: np.ndarray) -> tuple[str, float, np.ndarray]:
    """(méthode, valeur de base, 30 contributions) pour la probabilité « malin »."""
    m = reseau()
    try:
        exp = _explicateur_shap()
        np.random.seed(GRAINE_SHAP)
        phi = np.asarray(exp.shap_values(x[None, :], silent=True)).reshape(-1)
        base = float(np.atleast_1d(exp.expected_value)[0])
        return "SHAP (KernelExplainer)", base, phi
    except ImportError:
        # Repli sans shap : gradient x écart, remis à l'échelle pour garder l'additivité
        xs = m._normaliser(x[None, :])[0]
        xs_ref = m._normaliser(m.X_ref.mean(axis=0)[None, :])[0]
        a = np.tanh(m.W1 @ xs + m.b1)
        g = (m.W1.T @ ((m.W2[1] - m.W2[0]) * (1 - a ** 2))) * (xs - xs_ref)
        base = float(m.predict_proba(m.X_ref.mean(axis=0))[0, 1])
        ecart = float(m.predict_proba(x)[0, 1]) - base
        phi = g * (ecart / g.sum()) if abs(g.sum()) > 1e-12 else np.zeros_like(g)
        return "gradients (shap non installé)", base, phi


def stabilite(x: np.ndarray, n: int = N_STABILITE, bruit: float = BRUIT_STABILITE) -> dict:
    """Part des n prédictions perturbées (±bruit sur chaque mesure) qui gardent la même classe."""
    m = reseau()
    rng = np.random.default_rng(0)
    X = x * (1 + rng.uniform(-bruit, bruit, size=(n, x.size)))
    classe = int(m.predict_proba(x)[0].argmax())
    pareil = float(np.mean(m.predict_proba(X).argmax(axis=1) == classe))
    return {"n": n, "bruit": bruit, "part_identique": pareil,
            "niveau": "solide" if pareil >= 0.95 else "à confirmer" if pareil >= 0.80 else "fragile"}


# --------------------------------------------------------------------------
# Les deux récits
# --------------------------------------------------------------------------
def expliquer(x: np.ndarray) -> dict:
    m = reseau()
    p = float(m.predict_proba(x)[0, 1])
    classe = int(p >= 0.5)
    methode, base, phi = contributions(x)
    stab = stabilite(x)
    ordre = np.argsort(-np.abs(phi))

    # ---- mode médecin
    top = [{"colonne": m.colonnes[j], "libelle": m.libelles[j], "valeur": float(x[j]),
            "mediane_benin": float(m.med_benin[j]), "mediane_malin": float(m.med_malin[j]),
            "contribution": float(phi[j])} for j in ordre]
    t1, t2 = top[0], top[1]
    def fr(v, d=1):                      # 12.5 -> « 12,5 »
        return f"{v:.{d}f}".replace(".", ",")

    def nb(v):                           # 4 chiffres significatifs, virgule décimale
        return f"{v:.4g}".replace(".", ",")

    def effet(t):
        return f"{'+' if t['contribution'] >= 0 else '−'}{fr(abs(100 * t['contribution']))} points"

    synthese = (f"Probabilité de malignité estimée à {fr(100 * p)} % (référence : {fr(100 * base)} %). "
                f"Facteurs principaux : {t1['libelle'].lower()} = {nb(t1['valeur'])} ({effet(t1)}) et "
                f"{t2['libelle'].lower()} = {nb(t2['valeur'])} ({effet(t2)}). "
                f"Prédiction {stab['niveau']} : même classe dans {fr(100 * stab['part_identique'], 0)} % "
                f"des {stab['n']} essais avec ±{fr(100 * stab['bruit'], 0)} % d'erreur de mesure.")
    medecin = {"probabilite": p, "classe": classe, "libelle_classe": m.classes[classe],
               "valeur_de_base": base, "somme_contributions": float(phi.sum()),
               "ecart_additivite": abs(base + float(phi.sum()) - p),
               "contributions": top, "stabilite": stab, "synthese": synthese, "methode": methode}

    # ---- mode patiente : les 30 contributions regroupées en 3 familles
    familles = []
    for f, d in FAMILLES.items():
        s = float(sum(phi[j] for j, c in enumerate(m.colonnes) if m.famille(c) == f))
        etat = "haut" if s > SEUIL_FAMILLE else "bas" if s < -SEUIL_FAMILLE else "neutre"
        familles.append({"famille": f, "titre": d["titre"], "effet": s, "etat": etat, "phrase": d[etat]})
    familles.sort(key=lambda t: -abs(t["effet"]))

    if p >= 0.7:
        niveau, titre = "eleve", "Des caractéristiques qui demandent des examens complémentaires"
        resume = ("L'analyse informatique a trouvé dans vos cellules des caractéristiques qui ressemblent "
                  "à celles des tumeurs malignes.")
        suite = ("Ce résultat n'est pas un diagnostic. Votre médecin va vous proposer des examens "
                 "complémentaires, par exemple une biopsie, pour savoir avec certitude de quoi il s'agit.")
    elif p > 0.3:
        niveau, titre = "incertain", "Un résultat qui reste incertain"
        resume = ("L'analyse informatique ne permet pas de trancher : vos cellules ont à la fois des "
                  "caractéristiques habituelles et d'autres moins habituelles.")
        suite = ("Ce résultat n'est pas un diagnostic. Votre médecin s'appuiera sur d'autres examens "
                 "pour conclure.")
    else:
        niveau, titre = "faible", "Des caractéristiques plutôt rassurantes"
        resume = ("L'analyse informatique a trouvé dans vos cellules des caractéristiques qui ressemblent "
                  "à celles des tumeurs bénignes, c'est-à-dire non cancéreuses.")
        suite = ("Ce résultat n'est pas un diagnostic. Votre médecin vous dira si un suivi ou d'autres "
                 "examens sont utiles.")
    if stab["niveau"] != "solide":
        suite += (" De petites différences de mesure pourraient changer ce résultat : "
                  "il est conseillé de le vérifier.")
    raisons = [t["phrase"] for t in familles if t["etat"] != "neutre"]
    patiente = {"niveau": niveau, "titre": titre, "resume": resume,
                "pourquoi": raisons or ["Aucune caractéristique ne se distingue nettement."],
                "familles": familles, "suite": suite,
                "questions": ["Que signifie ce résultat dans mon cas ?",
                              "Quels examens dois-je faire maintenant, et quand ?",
                              "Quand aurai-je une réponse définitive ?"],
                "avertissement": ("Cet outil est un projet étudiant d'aide à la décision. "
                                  "Il ne remplace jamais l'avis d'un médecin.")}
    return {"medecin": medecin, "patiente": patiente}


def vecteur(valeurs) -> np.ndarray:
    m = reseau()
    if isinstance(valeurs, dict):
        manquantes = [c for c in m.colonnes if c not in valeurs]
        if manquantes:
            raise ValueError(f"Valeurs manquantes : {', '.join(manquantes[:5])}")
        valeurs = [valeurs[c] for c in m.colonnes]
    if not isinstance(valeurs, (list, tuple)) or len(valeurs) != len(m.colonnes):
        raise ValueError(f"{len(m.colonnes)} valeurs attendues.")
    try:
        x = np.array([float(v) for v in valeurs])
    except (TypeError, ValueError):
        raise ValueError("Toutes les valeurs doivent être des nombres.")
    if not np.all(np.isfinite(x)) or np.any(x < 0):
        raise ValueError("Les mesures doivent être des nombres positifs ou nuls.")
    return x


# --------------------------------------------------------------------------
# Voix : le SERVEUR fabrique un fichier audio (WAV), la page le joue.
# Ne dépend pas du navigateur. Sous Windows, rien à installer :
# on utilise la synthèse vocale intégrée de Windows (System.Speech).
# --------------------------------------------------------------------------
MAX_TEXTE_VOIX = 2000
_cache_voix: dict[str, bytes] = {}

_SCRIPT_WINDOWS = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$fr = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'fr*' } | Select-Object -First 1
if ($fr) { $s.SelectVoice($fr.VoiceInfo.Name) }
$s.Rate = 0
$s.SetOutputToWaveFile($env:NUCLEO_WAV)
$s.Speak([System.IO.File]::ReadAllText($env:NUCLEO_TEXTE, [System.Text.Encoding]::UTF8))
$s.Dispose()
"""


def _voix_windows(texte: str, wav: Path) -> bool:
    if sys.platform != "win32":
        return False
    exe = shutil.which("powershell") or shutil.which("pwsh")
    if not exe:
        return False
    fichier_texte = wav.with_suffix(".txt")
    fichier_texte.write_text(texte, encoding="utf-8")      # le texte passe par un fichier, jamais par la commande
    env = {**os.environ, "NUCLEO_WAV": str(wav), "NUCLEO_TEXTE": str(fichier_texte)}
    import base64
    script = base64.b64encode(_SCRIPT_WINDOWS.encode("utf-16-le")).decode("ascii")   # forme sûre pour PowerShell
    subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", script],
                   env=env, capture_output=True, timeout=60, check=False)
    return wav.exists() and wav.stat().st_size > 1000


def _voix_pyttsx3(texte: str, wav: Path) -> bool:
    try:
        import pyttsx3
    except ImportError:
        return False
    moteur = pyttsx3.init()
    for v in moteur.getProperty("voices"):
        if "fr" in (str(getattr(v, "languages", "")) + v.id + v.name).lower():
            moteur.setProperty("voice", v.id)
            break
    moteur.save_to_file(texte, str(wav))
    moteur.runAndWait()
    return wav.exists() and wav.stat().st_size > 1000


def _voix_espeak(texte: str, wav: Path) -> bool:
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if not exe:
        return False
    subprocess.run([exe, "-v", "fr", "-w", str(wav), texte], capture_output=True, timeout=60, check=False)
    return wav.exists() and wav.stat().st_size > 1000


MOTEURS_VOIX = [("Windows (System.Speech)", _voix_windows), ("pyttsx3", _voix_pyttsx3), ("espeak", _voix_espeak)]


def fabriquer_voix(texte: str) -> tuple[str, bytes]:
    """Renvoie (moteur utilisé, contenu WAV). Lève RuntimeError si aucun moteur ne marche."""
    texte = " ".join(str(texte).split())[:MAX_TEXTE_VOIX]
    if not texte:
        raise ValueError("Texte vide.")
    cle = hashlib.sha256(texte.encode("utf-8")).hexdigest()
    if cle in _cache_voix:
        return "cache", _cache_voix[cle]
    with tempfile.TemporaryDirectory() as d:
        wav = Path(d) / "voix.wav"
        for nom, moteur in MOTEURS_VOIX:
            try:
                if moteur(texte, wav):
                    data = wav.read_bytes()
                    _cache_voix[cle] = data
                    return nom, data
            except Exception:
                continue
    raise RuntimeError("Aucune voix disponible sur ce serveur. Sous Windows, vérifiez que PowerShell est présent ; "
                       "sinon : py -m pip install pyttsx3")


# --------------------------------------------------------------------------
# Routes Flask (Blueprint)
# --------------------------------------------------------------------------
bp = Blueprint("deux_modes", __name__)


@bp.get("/deux-modes")
def page():
    return send_from_directory(ICI, "deux_modes.html")


@bp.get("/api/deux-modes/cas")
def cas():
    """Une patiente de test : type = benin, malin ou hasard."""
    m = reseau()
    t = request.args.get("type", "hasard")
    if t in ("benin", "malin"):
        cible = 0 if t == "benin" else 1
        i = next(k for k, c in enumerate(m.cas_test) if c["realite"] == cible)
    elif t == "hasard":
        i = random.SystemRandom().randrange(len(m.cas_test))
    else:
        return jsonify({"erreur": "type doit valoir benin, malin ou hasard"}), 400
    c = m.cas_test[i]
    return jsonify({"i": i, "indice_wdbc": c["indice_wdbc"], "realite": c["realite"],
                    "colonnes": m.colonnes, "libelles": m.libelles, "valeurs": c["valeurs"]})


@bp.post("/api/deux-modes/expliquer")
def route_expliquer():
    d = request.get_json(silent=True) or {}
    try:
        return jsonify(expliquer(vecteur(d.get("valeurs"))))
    except ValueError as e:
        return jsonify({"erreur": str(e)}), 400
    except FileNotFoundError as e:
        return jsonify({"erreur": str(e)}), 503


@bp.post("/api/deux-modes/voix")
def route_voix():
    d = request.get_json(silent=True) or {}
    try:
        moteur, data = fabriquer_voix(d.get("texte", ""))
    except ValueError as e:
        return jsonify({"erreur": str(e)}), 400
    except RuntimeError as e:
        return jsonify({"erreur": str(e)}), 503
    return Response(data, mimetype="audio/wav", headers={"X-Moteur-Voix": moteur, "Cache-Control": "no-store"})


if __name__ == "__main__":
    from flask import Flask
    app = Flask(__name__)
    app.json.ensure_ascii = False
    app.register_blueprint(bp)
    print("Mode médecin / patiente : ouvrez http://127.0.0.1:5003/deux-modes")
    app.run(port=5003)
