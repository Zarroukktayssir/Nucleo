"""Tests du contrôle qualité de LIME.   Lancer :  py -m pytest -q tests/test_lime_qualite.py"""
import numpy as np
import pytest
from flask import Flask

from nucleo import explications
from nucleo import lime_qualite as lq
from nucleo.modele import charger


@pytest.fixture(scope="module")
def client():
    app = Flask(__name__)
    app.register_blueprint(lq.bp)
    return app.test_client()


def _cas(client, t):
    return client.get(f"/api/lime-qualite/cas?type={t}").get_json()


def test_page_et_cas(client):
    assert client.get("/lime-qualite").status_code == 200
    assert _cas(client, "benin")["realite"] == 0
    assert _cas(client, "malin")["realite"] == 1
    assert len(_cas(client, "hasard")["valeurs"]) == 30
    assert client.get("/api/lime-qualite/cas?type=autre").status_code == 400


def test_graine_0_identique_a_la_page_predire(client):
    """L'explication contrôlée est exactement celle que montre la page Prédire."""
    m = charger()
    x = np.array(_cas(client, "malin")["valeurs"])
    ref = explications.lime_pour(m).expliquer(x)
    r = client.post("/api/lime-qualite", json={"valeurs": list(x)}).get_json()
    attendu = sorted(ref["conditions"], key=lambda c: -abs(c["poids"]))
    assert [c["condition"] for c in r["stabilite"]["regles"]] == [c["condition"] for c in attendu]
    assert [c["poids"] for c in r["stabilite"]["regles"]] == pytest.approx([c["poids"] for c in attendu])
    assert r["fidelite"]["r2"] == pytest.approx(ref["r2_local"])


def test_structure_et_reseau_intact(client):
    for t in ("benin", "malin"):
        r = client.post("/api/lime-qualite", json={"valeurs": _cas(client, t)["valeurs"]}).get_json()
        s = r["stabilite"]
        assert len(s["regles"]) == 10 and all(0 <= g["retours"] <= 10 for g in s["regles"])
        assert s["regles"][0]["retours"] >= 1                     # la graine 0 compte toujours
        assert all(g["stable"] == (g["retours"] >= lq.SEUIL_STABLE) for g in s["regles"])
        assert len(r["preuve"]["mesures"]) == 3
        assert r["note"] in ("fiable", "prudence", "peu_fiable")
        assert r["fidelite"]["niveau"] in ("bon", "moyen", "faible")
        assert r["poids_inchanges"] is True


def test_preuve_recalculee_a_la_main(client):
    """Le verdict découle du vrai réseau : on refait le calcul pour chaque mesure."""
    m = charger()
    c = _cas(client, "malin")
    x = np.array(c["valeurs"], dtype=float)
    r = client.post("/api/lime-qualite", json={"valeurs": c["valeurs"]}).get_json()
    med = np.median(m.X_ref, axis=0)
    for p, g in zip(r["preuve"]["mesures"], r["stabilite"]["regles"]):
        j = m.colonnes.index(p["colonne"])
        x2 = x.copy(); x2[j] = med[j]
        prob = m.predict_proba(np.vstack([x, x2]))
        logit = np.log(prob[:, 1]) - np.log(prob[:, 0])
        assert p["ecart"] == pytest.approx(logit[1] - logit[0])
        assert p["attendu"] == (-1 if g["poids"] >= 0 else 1)
        v = p["ecart"] * p["attendu"]
        assert p["verdict"] == ("confirmé" if v >= lq.SEUIL_LOGIT else "contredit" if v <= -lq.SEUIL_LOGIT else "sans effet")


def test_repli_sans_lime_officiel(client, monkeypatch):
    """Sans la bibliothèque officielle, la réimplémentation du projet donne les mêmes règles et le même R²."""
    x = np.array(_cas(client, "benin")["valeurs"])
    officiel = lq.controle(x)
    lq._controle.cache_clear()
    monkeypatch.setattr(explications, "implementation_lime", lambda: "locale")
    try:
        local = lq.controle(x)
    finally:
        lq._controle.cache_clear()
    assert "réimplémentation" in local["bibliotheque"]
    assert [g["condition"] for g in local["stabilite"]["regles"]] == [g["condition"] for g in officiel["stabilite"]["regles"]]
    assert local["fidelite"]["r2"] == pytest.approx(officiel["fidelite"]["r2"])
    assert local["note"] == officiel["note"]


def test_valeurs_invalides(client):
    assert client.post("/api/lime-qualite", json={"valeurs": [1, 2]}).status_code == 400
    assert client.post("/api/lime-qualite", json={"valeurs": ["a"] * 30}).status_code == 400
    assert client.post("/api/lime-qualite", json={"valeurs": [-1] * 30}).status_code == 400
    assert client.post("/api/lime-qualite", json={}).status_code == 400
