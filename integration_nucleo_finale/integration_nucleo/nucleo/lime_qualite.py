# Extension : « Contrôle qualité de LIME » (stabilité, fidélité, preuve par le réseau).
"""Pour une patiente, dit si l'explication LIME est digne de confiance.

1. Stabilité : LIME relancé N_RELANCES fois avec des graines différentes ; une
   règle est stable si elle revient au moins SEUIL_STABLE fois, toujours dans le
   même sens.
2. Fidélité : le R² local de LIME (le petit modèle imite-t-il bien le réseau ?).
3. Preuve par le réseau : pour les règles principales, on remet la mesure à sa
   valeur typique (médiane d'entraînement) et on regarde si le score du vrai
   réseau bouge dans le sens annoncé par LIME. Le score est le logit
   log(p_malin / p_bénin), c'est-à-dire l'écart des sorties avant softmax :
   la probabilité, elle, reste bloquée à 0 % ou 100 % quand le réseau est sûr.

Rien n'est réécrit : on réutilise le LIME du projet (explications.py :
bibliothèque officielle, sinon la réimplémentation de lime_local.py) et le
modèle servi (modele.py), en lecture seule. La graine 0 redonne exactement
l'explication LIME de la page Prédire.

Les seuils ci-dessous sont des choix du projet, pas ceux de l'article.

Intégration dans api.py, deux lignes :
    from .lime_qualite import bp as lime_qualite_bp
    app.register_blueprint(lime_qualite_bp)
Puis ouvrir http://127.0.0.1:5000/lime-qualite
"""
from __future__ import annotations

import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from flask import Blueprint, jsonify, request, send_from_directory

from . import explications
from .modele import ModeleIndisponible, charger

ICI = Path(__file__).resolve().parent
N_RELANCES = 10        # LIME relancé avec les graines 0 à 9
SEUIL_STABLE = 9       # une règle est stable si elle revient >= 9 fois sur 10, même signe
N_PRINCIPALES = 3      # règles vérifiées par le réseau
R2_BON, R2_MOYEN = 0.5, 0.2
SEUIL_LOGIT = 0.5      # écart de score minimal pour « confirmé » ou « contredit »


class _LimeGraine(explications.ExplicateurLIMEServi):
    """Le LIME de explications.py, mêmes réglages, mais avec la graine voulue."""

    def __init__(self, m, graine: int):
        super().__init__(m)
        self.graine = graine

    def _explicateur(self):
        if self.impl == "officielle":
            from lime.lime_tabular import LimeTabularExplainer
            return LimeTabularExplainer(self.m.X_ref, feature_names=self.m.colonnes,
                                        class_names=["normal", "cancereux"],
                                        discretize_continuous=True, discretizer="quartile",
                                        random_state=self.graine)
        from .lime_local import ExplicateurLIME
        return ExplicateurLIME(self.m.X_ref, self.m.colonnes, ["normal", "cancereux"],
                               random_state=self.graine)


def score(m, X) -> np.ndarray:
    """Score « malin » du réseau : log(p_malin / p_bénin) = écart des logits avant softmax."""
    p = m.predict_proba(np.atleast_2d(X))
    return np.log(np.clip(p[:, 1], 1e-300, None)) - np.log(np.clip(p[:, 0], 1e-300, None))


def _signe(w: float) -> int:
    return 1 if w >= 0 else -1


def _verdict(delta: float, attendu: int) -> str:
    v = delta * attendu
    return "confirmé" if v >= SEUIL_LOGIT else "contredit" if v <= -SEUIL_LOGIT else "sans effet"


def controle(x: np.ndarray) -> dict:
    return _controle(tuple(float(v) for v in x))


@lru_cache(maxsize=64)
def _controle(xt: tuple) -> dict:
    m = charger()
    x = np.array(xt)
    t = time.time()
    relances = [_LimeGraine(m, g).expliquer(x) for g in range(N_RELANCES)]
    for r in relances:
        r["conditions"].sort(key=lambda c: -abs(c["poids"]))
    ref = relances[0]

    # 1. stabilité
    vues = [{(c["condition"], _signe(c["poids"])) for c in r["conditions"]} for r in relances]
    regles = []
    for c in ref["conditions"]:
        n = sum((c["condition"], _signe(c["poids"])) in v for v in vues)
        regles.append({**c, "retours": n, "stable": n >= SEUIL_STABLE})
    top = regles[:N_PRINCIPALES]
    n_stables = sum(r["stable"] for r in top)
    top_ref = {r["condition"] for r in top}
    memes_top = sum({c["condition"] for c in r["conditions"][:N_PRINCIPALES]} == top_ref for r in relances)
    r2s = [r["r2_local"] for r in relances]

    # 2. fidélité
    r2 = ref["r2_local"]
    fidelite = "bon" if r2 >= R2_BON else "moyen" if r2 >= R2_MOYEN else "faible"

    # 3. preuve par le réseau
    typique = np.median(m.X_ref, axis=0)
    s0 = float(score(m, x)[0])
    p0 = float(m.predict_proba(x[None, :])[0, 1])

    def essai(x2, attendu, **info):
        s = float(score(m, x2)[0])
        return {**info, "score_avant": s0, "score_apres": s, "ecart": s - s0,
                "proba_avant": p0, "proba_apres": float(m.predict_proba(x2[None, :])[0, 1]),
                "attendu": attendu, "verdict": _verdict(s - s0, attendu)}

    preuves, x_tous = [], x.copy()
    for r in top:
        j = m.colonnes.index(r["colonne"])
        x2 = x.copy()
        x2[j] = x_tous[j] = typique[j]
        # retirer une règle qui pousse vers « malin » doit faire baisser le score
        preuves.append(essai(x2, -_signe(r["poids"]), libelle=r["libelle"], colonne=r["colonne"],
                             valeur=float(x[j]), typique=float(typique[j])))
    ensemble = essai(x_tous, -_signe(sum(r["poids"] for r in top)), libelle=f"Les {len(top)} mesures ensemble")

    # note globale
    n_conf = sum(p["verdict"] == "confirmé" for p in preuves)
    contredit = any(p["verdict"] == "contredit" for p in preuves) or ensemble["verdict"] == "contredit"
    if contredit or n_stables <= 1:
        note = "peu_fiable"
    elif (n_stables == len(top) and fidelite != "faible" and ensemble["verdict"] == "confirmé"
          and n_conf >= 2):
        note = "fiable"
    else:
        note = "prudence"

    phrases = [
        f"Stabilité : {n_stables} des {len(top)} règles principales sont stables "
        f"(au moins {SEUIL_STABLE} fois sur {N_RELANCES} relances de LIME).",
        {"bon": "Fidélité : bonne, le petit modèle de LIME imite bien le réseau autour de cette patiente.",
         "moyen": "Fidélité : moyenne, le petit modèle de LIME imite le réseau de façon approximative.",
         "faible": "Fidélité : faible, le petit modèle de LIME imite mal le réseau ici : fiez-vous "
                   "plutôt aux directions qu'aux chiffres, et comparez avec SHAP."}[fidelite],
    ]
    if contredit:
        phrases.append("Preuve par le réseau : au moins une mesure fait bouger le vrai réseau dans le sens "
                       "contraire de ce qu'annonce LIME.")
    elif n_conf == len(top):
        phrases.append("Preuve par le réseau : modifier les mesures citées par LIME fait bien bouger le vrai "
                       "réseau dans le sens annoncé.")
    elif ensemble["verdict"] == "confirmé":
        qui = "ces mesures" if n_conf == 0 else f"{len(top) - n_conf} de ces mesures"
        phrases.append(f"Preuve par le réseau : une par une, {qui} changent peu le score du réseau ; "
                       "ensemble, elles le font bouger dans le sens annoncé par LIME.")
    else:
        phrases.append("Preuve par le réseau : même ensemble, ces mesures changent peu le score du réseau.")

    return {
        "note": note,
        "titre": {"fiable": "Explication fiable", "prudence": "Explication à prendre avec prudence",
                  "peu_fiable": "Explication peu fiable"}[note],
        "phrases": phrases,
        "prediction": {"proba_malin": p0, "classe": int(p0 >= 0.5),
                       "libelle": m.paquet["classes"][int(p0 >= 0.5)]},
        "stabilite": {"regles": regles, "n_principales": len(top), "n_stables": n_stables,
                      "memes_principales": memes_top, "n_relances": N_RELANCES, "seuil": SEUIL_STABLE,
                      "r2_min": min(r2s), "r2_max": max(r2s)},
        "fidelite": {"r2": r2, "niveau": fidelite, "seuils": {"moyen": R2_MOYEN, "bon": R2_BON},
                     "prediction_locale": ref["prediction_locale"], "prediction_reseau": ref["prediction"]},
        "preuve": {"mesures": preuves, "ensemble": ensemble, "seuil_logit": SEUIL_LOGIT},
        "bibliotheque": ref["bibliotheque"],
        "reglages": {"voisines": explications.N_VOISINS_LIME, "regles": explications.N_FEATURES_LIME,
                     "relances": N_RELANCES},
        "poids_inchanges": m._empreinte() == m.empreinte,
        "duree_s": round(time.time() - t, 1),
    }


# --------------------------------------------------------------------------
# Routes Flask (Blueprint)
# --------------------------------------------------------------------------
bp = Blueprint("lime_qualite", __name__)


@bp.get("/lime-qualite")
def page():
    return send_from_directory(ICI, "lime_qualite.html")


@bp.get("/api/lime-qualite/cas")
def cas():
    """Une patiente de test : type = benin, malin ou hasard."""
    try:
        m = charger()
    except ModeleIndisponible as e:
        return jsonify({"erreur": str(e)}), 503
    liste = m.paquet["cas_test"]
    t = request.args.get("type", "hasard")
    if t in ("benin", "malin"):
        i = next(k for k, c in enumerate(liste) if c["realite"] == (t == "malin"))
    elif t == "hasard":
        i = random.SystemRandom().randrange(len(liste))
    else:
        return jsonify({"erreur": "type doit valoir benin, malin ou hasard"}), 400
    c = liste[i]
    return jsonify({"i": i, "indice_wdbc": c["indice_wdbc"], "realite": c["realite"],
                    "colonnes": m.colonnes, "libelles": m.libelles, "valeurs": c["valeurs"]})


@bp.post("/api/lime-qualite")
def route_controle():
    d = request.get_json(silent=True) or {}
    try:
        m = charger()
        return jsonify(controle(m.vecteur(d.get("valeurs") or [])))
    except ValueError as e:
        return jsonify({"erreur": str(e)}), 400
    except ModeleIndisponible as e:
        return jsonify({"erreur": str(e)}), 503
