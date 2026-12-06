"""Serveur Flask de Nucleo : l'interface et l'API du modèle reproduit.

    python -m nucleo.api            # http://127.0.0.1:5000

Routes
    GET  /                     interface (3 onglets)
    GET  /api/sante            état du serveur et du modèle
    GET  /api/info             architecture, entraînement, résultats, comparaison avec l'article
    GET  /api/exemples         deux cas de test (un bénin, un malin)
    GET  /api/cas_test?i=N     un des 170 cas mis de côté (au hasard sans i), avec sa vraie classe
    POST /api/predire          {"valeurs": {colonne: nombre, ...}} -> prédiction réelle du réseau
    POST /api/expliquer        {"valeurs": ..., "methode": "shap" | "lime"} -> explication
    GET  /figures/<fichier>    figures de la reproduction
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_from_directory

from . import explications
from . import image_model
from .deux_modes import bp as modes_bp
from .lime_qualite import bp as lime_qualite_bp
from .modele import ModeleIndisponible, charger

RACINE = Path(__file__).resolve().parent.parent
INTERFACE = RACINE / "interface"
RESULTATS = RACINE / "resultats"

# Chiffres publiés, recopiés de l'article (pour comparaison uniquement)
ARTICLE = {
    "tableau3_moyennes": {"entrainement": 98.5, "validation": 98.3, "test": 98.8, "erreur": 1.2},
    "tableau4": {"entrainement": {"exactitude": 98.5, "sensibilite": 98.8, "specificite": 98.0, "f_score": 98.4},
                 "test": {"exactitude": 98.8, "sensibilite": 99.1, "specificite": 98.4, "f_score": 98.8}},
    "tableau7_moyennes": {"entrainement": 98.5, "test": 98.7},
    "figure5": {"meilleure_epoque": 20, "epoques": 26, "entropie_croisee": 0.031613},
    "tableau2_validation_15_neurones": {"50/25/25": 93.9, "60/20/20": 96.2, "70/15/15": 98.3, "80/10/10": 93.8},
}

app = Flask(__name__, static_folder=None)
app.json.ensure_ascii = False
app.config["MAX_CONTENT_LENGTH"] = image_model.MAX_IMAGE_BYTES + 64 * 1024
app.register_blueprint(modes_bp)  # /deux-modes : mode médecin / mode patiente
app.register_blueprint(lime_qualite_bp)  # /lime-qualite : contrôle qualité de LIME


@app.after_request
def _cors(rep):
    # permet d'ouvrir interface/index.html directement (file://) avec le serveur local
    rep.headers["Access-Control-Allow-Origin"] = "*"
    rep.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return rep


@app.route("/api/<path:_>", methods=["OPTIONS"])
def _options(_):
    return ("", 204)


def _modele():
    try:
        return charger()
    except ModeleIndisponible as e:
        abort(503, description=str(e))


def _corps():
    d = request.get_json(silent=True)
    if not isinstance(d, dict) or "valeurs" not in d:
        abort(400, description="Corps JSON attendu : {\"valeurs\": {...}}")
    return d


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(503)
@app.errorhandler(413)
def _erreur(e):
    return jsonify({"erreur": getattr(e, "description", str(e))}), e.code


@app.errorhandler(ValueError)
def _erreur_valeur(e):
    return jsonify({"erreur": str(e)}), 400


@app.get("/")
def accueil():
    return send_from_directory(INTERFACE, "index.html")


@app.get("/figures/<path:nom>")
def figures(nom):
    return send_from_directory(RESULTATS / "figures", nom)


@app.get("/api/sante")
def sante():
    try:
        m = charger()
        ok, msg = True, m.paquet["description"]
    except ModeleIndisponible as e:
        ok, msg = False, str(e)
    return jsonify({"ok": ok, "modele": msg, "image_model": image_model.etat(), "lime": explications.implementation_lime(),
                    "shap": explications.version_shap()}), (200 if ok else 503)


def _lire_csv(nom):
    import pandas as pd
    p = RESULTATS / nom
    return pd.read_csv(p) if p.exists() else None


@app.get("/api/info")
def info():
    m = _modele()
    d = m.info()
    d["article"] = ARTICLE
    d["explications"] = {"lime": explications.implementation_lime(), "shap": explications.version_shap()}
    t3 = _lire_csv("tableau3_30_essais.csv")
    if t3 is not None:
        d["tableau3"] = t3[["essai", "acc_entrainement", "acc_validation", "acc_test_interne",
                            "acc_test_170", "epoques", "meilleure_epoque"]].round(2).to_dict("records")
    t2 = _lire_csv("tableau2_30_essais.csv")
    if t2 is not None:
        g = t2.groupby(["decoupage", "neurones"]).acc_validation.agg(["mean", "std"]).reset_index()
        d["tableau2"] = g.round(2).to_dict("records")
    t7 = _lire_csv("tableau7_cv10.csv")
    if t7 is not None:
        d["tableau7"] = t7.round(2).to_dict("records")
    t5 = _lire_csv("tableau5_comparaison.csv")
    if t5 is not None:
        d["tableau5"] = json.loads(t5.round(2).to_json(orient="records"))
    from .comparaison import ARTICLE_T6
    d["tableau6"] = [{"auteurs": a, "methode": m, "exactitude": x} for a, m, x in ARTICLE_T6]
    notre = RESULTATS / "notre_methodologie"
    if (notre / "synthese.json").exists():
        n = json.loads((notre / "synthese.json").read_text(encoding="utf-8"))
        r4 = _lire_csv("notre_methodologie/etape4_neurones_resume.csv")
        r56 = _lire_csv("notre_methodologie/etape5_6_resume.csv")
        r1 = _lire_csv("notre_methodologie/etape1_statistiques.csv")
        n["etape4"] = json.loads(r4.round(5).to_json(orient="records")) if r4 is not None else []
        n["etape56"] = json.loads(r56.round(3).to_json(orient="records")) if r56 is not None else []
        if r1 is not None:
            r1 = r1.reindex(r1.ecart_standardise.abs().sort_values(ascending=False).index)
            n["etape1"] = json.loads(r1.head(10).round(4).to_json(orient="records"))
        d["notre"] = n
    c = _lire_csv("controle_modeles_reference.csv")
    if c is not None:
        d["controle"] = {"logistique": float(c.logistique.mean()), "mlp_scikit": float(c.mlp_tanh15_lbfgs.mean())}
    p = RESULTATS / "shap_global.json"
    if p.exists():
        d["shap_global"] = json.loads(p.read_text(encoding="utf-8"))
    d["figures"] = sorted(f.name for f in (RESULTATS / "figures").glob("*.png"))
    return jsonify(d)


@app.get("/api/exemples")
def exemples():
    m = _modele()
    return jsonify([{**e, "valeurs": dict(zip(m.colonnes, e["valeurs"]))} for e in m.paquet["exemples"]])


@app.get("/api/cas_test")
def cas_test():
    m = _modele()
    cas = m.paquet["cas_test"]
    i = request.args.get("i", type=int)
    if i is None:
        i = random.randrange(len(cas))
    if not 0 <= i < len(cas):
        abort(400, description=f"i doit être entre 0 et {len(cas) - 1}")
    c = cas[i]
    return jsonify({"i": i, "n": len(cas), "indice_wdbc": c["indice_wdbc"], "realite": c["realite"],
                    "valeurs": dict(zip(m.colonnes, c["valeurs"]))})


@app.post("/api/predire")
def predire():
    m = _modele()
    return jsonify(m.predire(_corps()["valeurs"]))


@app.post("/api/predire_image")
def predire_image():
    fichier = request.files.get("image")
    if fichier is None:
        abort(400, description="Choisissez une image avant de lancer la prédiction.")
    try:
        return jsonify(image_model.predire(fichier.read(image_model.MAX_IMAGE_BYTES + 1)))
    except image_model.ModeleImageIndisponible as e:
        abort(503, description=str(e))
    except ValueError as e:
        abort(400, description=str(e))


@app.post("/api/expliquer")
def expliquer():
    m = _modele()
    d = _corps()
    x = m.vecteur(d["valeurs"])
    methode = str(d.get("methode", "shap")).lower()
    if methode == "shap":
        if explications.version_shap() is None:
            abort(503, description="La bibliothèque shap n'est pas installée (pip install shap).")
        r = explications.shap_pour(m).expliquer(x)
    elif methode == "lime":
        r = explications.lime_pour(m).expliquer(x)
    else:
        abort(400, description="methode doit valoir « shap » ou « lime »")
    r["poids_inchanges"] = (m._empreinte() == m.empreinte)
    return jsonify(r)


def main():
    hote = os.environ.get("NUCLEO_HOTE", "127.0.0.1")
    port = int(os.environ.get("NUCLEO_PORT", "5000"))
    m = charger()
    print(f"Modèle chargé : {m.paquet['description']}")
    print(f"LIME : {explications.implementation_lime()} | SHAP : {explications.version_shap() or 'absent'}")
    print(f"Ouvrez http://{hote}:{port} dans votre navigateur (Ctrl+C pour arrêter).")
    if os.environ.get("NUCLEO_NAVIGATEUR") == "1":
        import threading
        import webbrowser
        threading.Timer(1.5, lambda: webbrowser.open(f"http://{hote}:{port}")).start()
    app.run(host=hote, port=port, debug=False)


if __name__ == "__main__":
    main()
