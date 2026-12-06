"""Tests de Nucleo v2.   Lancer :  python -m pytest -q

Les tests du serveur et des explications demandent le modèle exporté
(python -m nucleo.reproduction).
"""
import json

import numpy as np
import pytest

from nucleo import donnees, metriques
from nucleo.patternnet import MapMinMax, PatternNet, dividerand, init_nguyen_widrow, mise_de_cote, one_hot


@pytest.fixture(scope="module")
def wdbc():
    X, y = donnees.charger_wdbc()
    return X.to_numpy(), y


# ---------------------------------------------------------------- données
def test_wdbc_conforme_a_l_article(wdbc):
    X, y = wdbc
    assert X.shape == (569, 30)
    assert (y == 0).sum() == 357 and (y == 1).sum() == 212


# ---------------------------------------------------------------- réseau
def test_mapminmax_sur_moins_un_un(wdbc):
    X, _ = wdbc
    Z = MapMinMax().fit(X).transform(X)
    assert np.allclose(Z.min(0), -1) and np.allclose(Z.max(0), 1)


def test_dividerand_effectifs_de_l_article():
    tr, va, te = dividerand(399, np.random.default_rng(0))
    assert (len(tr), len(va), len(te)) == (279, 60, 60)
    assert len(set(tr) | set(va) | set(te)) == 399
    a, b = mise_de_cote(569, 170, np.random.default_rng(0))
    assert (len(a), len(b)) == (399, 170) and not set(a) & set(b)


def test_gradient_exact(wdbc):
    X, y = wdbc
    rng = np.random.default_rng(3)
    net = PatternNet(15)
    net.echelle.fit(X)
    Xs, T = net.echelle.transform(X[:80]), one_hot(y[:80])
    net.W1, net.b1 = init_nguyen_widrow(rng, 15, 30)
    net.W2, net.b2 = rng.uniform(-1, 1, (2, 15)), rng.uniform(-1, 1, 2)
    v = net._vers_vecteur()
    assert len(v) == 497                      # 30*15 + 15 + 15*2 + 2
    _, g = net._perf_grad(v, Xs, T)
    h = 1e-6
    for i in rng.choice(len(v), 40, replace=False):
        e = np.zeros_like(v); e[i] = h
        gn = (net._perf(v + e, Xs, T) - net._perf(v - e, Xs, T)) / (2 * h)
        assert abs(gn - g[i]) < 1e-7 + 1e-5 * abs(gn)


def test_trainscg_et_arret_anticipe(wdbc):
    X, y = wdbc
    rng = np.random.default_rng(1)
    tr, va, te = dividerand(len(y), rng)
    net = PatternNet(15, graine=1).fit(X, y, tr, va, te)
    h = net.historique
    pt = np.array(h.perf_train)
    assert np.all(np.diff(pt) <= 1e-12), "trainscg ne doit jamais faire remonter le coût"
    if h.arret.startswith("6 échecs"):
        assert h.epoques[-1] == h.meilleure_epoque + 6
    # le réseau rendu est celui de la meilleure validation
    from nucleo.patternnet import entropie_croisee
    perf_val = entropie_croisee(net.predict_proba(X[va]), one_hot(y[va]))
    assert perf_val == pytest.approx(min(h.perf_val), rel=1e-9)


def test_essai_deterministe(wdbc):
    from nucleo.reproduction import essai
    X, y = wdbc
    a, b = essai(X, y, 5), essai(X, y, 5)
    assert a["acc_test_170"] == b["acc_test_170"] and a["epoques"] == b["epoques"]


# ---------------------------------------------------------------- métriques
def test_metriques_figure_10_de_l_article():
    # matrice de la figure 10 : 106 / 1 / 1 / 62
    y_vrai = [0] * 107 + [1] * 63
    y_pred = [0] * 106 + [1] + [0] + [1] * 62
    s = metriques.scores(y_vrai, y_pred)
    assert round(s["exactitude"], 1) == 98.8
    assert round(s["sensibilite"], 1) == 99.1 and round(s["specificite"], 1) == 98.4


# ---------------------------------------------------------------- modèle servi
@pytest.fixture(scope="module")
def modele():
    from nucleo.modele import CHEMIN_DEFAUT, charger
    if not CHEMIN_DEFAUT.exists():
        pytest.skip("modèle non exporté : python -m nucleo.reproduction")
    return charger()


def test_modele_servi_recalcule(modele, wdbc):
    X, y = wdbc
    p = modele.paquet
    assert p["entrainement"]["essai"] == 1
    cas = np.array([c["valeurs"] for c in p["cas_test"]])
    vrai = np.array([c["realite"] for c in p["cas_test"]])
    acc = 100 * (modele.net.predict(cas) == vrai).mean()
    assert acc == pytest.approx(p["indicateurs_essai1"]["acc_test_170"])
    P = modele.predict_proba(cas)
    assert np.allclose(P.sum(1), 1)


def test_validation_des_entrees(modele):
    with pytest.raises(ValueError):
        modele.vecteur({"rayon_moy": 12})
    with pytest.raises(ValueError):
        modele.vecteur([1.0] * 29)
    with pytest.raises(ValueError):
        modele.vecteur(["a"] * 30)


# ---------------------------------------------------------------- serveur
@pytest.fixture(scope="module")
def client(modele):
    from nucleo.api import app
    return app.test_client()


def _ex(client, k):
    return client.get("/api/exemples").get_json()[k]["valeurs"]


def test_api_sante_info(client):
    assert client.get("/api/sante").get_json()["ok"] is True
    d = client.get("/api/info").get_json()
    assert d["architecture"]["neurones_caches"] == 15 and d["architecture"]["entrees"] == 30
    assert "resume_30_essais" in d and "article" in d


def test_api_prediction_reelle(client, modele):
    for k, classe in ((0, 0), (1, 1)):
        v = _ex(client, k)
        r = client.post("/api/predire", json={"valeurs": v}).get_json()
        attendu = modele.predict_proba(np.array([[v[c] for c in modele.colonnes]]))[0, 1]
        assert r["proba_cancereux"] == pytest.approx(attendu)
        assert r["classe"] == classe
    # une saisie modifiée change la prédiction
    v = _ex(client, 0)
    v2 = dict(v, aire_pire=v["aire_pire"] * 3, points_concaves_pire=0.25, rayon_pire=v["rayon_pire"] * 1.8)
    r1 = client.post("/api/predire", json={"valeurs": v}).get_json()
    r2 = client.post("/api/predire", json={"valeurs": v2}).get_json()
    assert r2["proba_cancereux"] > r1["proba_cancereux"]
    r3 = client.post("/api/predire", json={"valeurs": dict(v, aire_pire=1e5)}).get_json()
    assert [h["colonne"] for h in r3["hors_plage"]] == ["aire_pire"]


def test_api_erreurs(client):
    assert client.post("/api/predire", json={"valeurs": {"rayon_moy": 1}}).status_code == 400
    assert client.post("/api/predire", data="x").status_code == 400
    assert client.post("/api/expliquer", json={"valeurs": _ex(client, 0), "methode": "x"}).status_code == 400
    assert client.get("/api/cas_test?i=999").status_code == 400
    c = client.get("/api/cas_test?i=0").get_json()
    assert c["realite"] in (0, 1) and len(c["valeurs"]) == 30


# ---------------------------------------------------------------- SHAP / LIME
def test_shap_additivite_et_modele_intact(client, modele):
    pytest.importorskip("shap")
    avant = modele._empreinte()
    for k in (0, 1):
        r = client.post("/api/expliquer", json={"valeurs": _ex(client, k), "methode": "shap"}).get_json()
        assert len(r["contributions"]) == 30
        assert r["valeur_de_base"] + r["somme_contributions"] == pytest.approx(r["prediction"], abs=1e-6)
        assert r["poids_inchanges"] is True
    assert modele._empreinte() == avant


def test_shap_reproductible_et_dynamique(client):
    pytest.importorskip("shap")
    v = _ex(client, 1)
    a = client.post("/api/expliquer", json={"valeurs": v, "methode": "shap"}).get_json()
    b = client.post("/api/expliquer", json={"valeurs": v, "methode": "shap"}).get_json()
    assert a["contributions"] == b["contributions"]
    c = client.post("/api/expliquer", json={"valeurs": _ex(client, 0), "methode": "shap"}).get_json()
    assert c["contributions"] != a["contributions"]


def test_lime_explication(client):
    v = _ex(client, 1)
    r = client.post("/api/expliquer", json={"valeurs": v, "methode": "lime"}).get_json()
    assert len(r["conditions"]) == 10
    assert r["poids_inchanges"] is True
    assert -1 <= r["r2_local"] <= 1
    r2 = client.post("/api/expliquer", json={"valeurs": v, "methode": "lime"}).get_json()
    assert r["conditions"] == r2["conditions"]          # graine fixe


def test_lime_local_identique_a_l_officielle(modele):
    """Compare la réimplémentation à la bibliothèque officielle (pip ou copie de vendor/)."""
    from nucleo.explications import implementation_lime
    assert implementation_lime() == "officielle"
    import lime.lime_tabular as lt
    from nucleo.lime_local import ExplicateurLIME
    x = np.array(modele.paquet["exemples"][1]["valeurs"])
    off = lt.LimeTabularExplainer(modele.X_ref, feature_names=modele.colonnes, discretize_continuous=True,
                                  discretizer="quartile", random_state=0)
    e = off.explain_instance(x, modele.predict_proba, labels=(1,), num_features=10, num_samples=5000)
    loc = ExplicateurLIME(modele.X_ref, modele.colonnes, random_state=0).explain_instance(
        x, modele.predict_proba, labels=(1,), num_features=10, num_samples=5000)[1]
    w_off = dict(e.as_map()[1])
    w_loc = {i: w for _, w, i in loc["liste"]}
    assert set(w_off) == set(w_loc)
    for i in w_off:
        assert w_loc[i] == pytest.approx(w_off[i], abs=1e-6)
    assert loc["score"] == pytest.approx(e.score, abs=1e-6)


# ---------------------------------------------------------------- tableau 5 et notre méthodologie
def test_tableau5_vingt_modeles(wdbc):
    from nucleo import comparaison
    X, y = wdbc
    m = comparaison.modeles(0)
    assert len(m) == 20 and set(m) | {"1.21 Proposed IANN"} == set(comparaison.ARTICLE_T5)
    a, b = mise_de_cote(569, 170, np.random.default_rng(0))
    df = comparaison.comparer(X, y, [(a, b)])
    assert len(df) == 20 and df.acc_test_170.between(50, 100).all()


def test_rusboost_equilibre(wdbc):
    from nucleo.comparaison import RUSBoost
    X, y = wdbc
    r = RUSBoost(random_state=0).fit(X[:400], y[:400])
    assert (r.predict(X[400:]) == y[400:]).mean() > 0.85


def test_rapport_signal_bruit_taguchi():
    from nucleo.notre_methodologie import rapport_sn_plus_grand
    assert rapport_sn_plus_grand([1.0, 1.0]) == pytest.approx(0.0)
    assert rapport_sn_plus_grand([0.9, 0.9]) == pytest.approx(-10 * np.log10(1 / 0.81))
    # plus de dispersion -> S/N plus faible à moyenne égale
    assert rapport_sn_plus_grand([0.95, 0.95]) > rapport_sn_plus_grand([0.90, 1.0])


def test_notre_methodologie_sans_fuite(wdbc):
    """La normalisation de notre réseau est réglée sur les seuls cas d'entraînement."""
    from nucleo.notre_methodologie import entrainer_reseau
    X, y = wdbc
    a, b = mise_de_cote(569, 170, np.random.default_rng(0))
    net, tr, va = entrainer_reseau(X, y, a, b, 15, 1)
    assert np.allclose(net.echelle.xmin, X[a][tr].min(0)) and np.allclose(net.echelle.xmax, X[a][tr].max(0))
