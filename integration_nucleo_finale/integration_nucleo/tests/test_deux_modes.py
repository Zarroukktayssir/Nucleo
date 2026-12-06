"""Tests du mode médecin / mode patiente.   Lancer :  py -m pytest -q tests/test_deux_modes.py"""
import numpy as np
import pytest
from flask import Flask

from nucleo import deux_modes as dm


@pytest.fixture(scope="module")
def client():
    app = Flask(__name__)
    app.register_blueprint(dm.bp)
    return app.test_client()


def _cas(client, t):
    return client.get(f"/api/deux-modes/cas?type={t}").get_json()


def test_page(client):
    assert client.get("/deux-modes").status_code == 200


def test_cas_benin_et_malin(client):
    assert _cas(client, "benin")["realite"] == 0
    assert _cas(client, "malin")["realite"] == 1
    assert len(_cas(client, "hasard")["valeurs"]) == 30
    assert client.get("/api/deux-modes/cas?type=autre").status_code == 400


def test_mode_medecin_additif_et_coherent(client):
    m = dm.reseau()
    for t in ("benin", "malin"):
        c = _cas(client, t)
        r = client.post("/api/deux-modes/expliquer", json={"valeurs": c["valeurs"]}).get_json()["medecin"]
        p = float(m.predict_proba(c["valeurs"])[0, 1])
        assert r["probabilite"] == pytest.approx(p)
        assert r["valeur_de_base"] + r["somme_contributions"] == pytest.approx(p, abs=1e-6)  # additivité
        assert len(r["contributions"]) == 30
        assert 0 <= r["stabilite"]["part_identique"] <= 1


def test_mode_patiente_suit_shap(client):
    """Chaque phrase du mode patiente découle du signe des contributions SHAP regroupées."""
    for t, attendu in (("benin", "bas"), ("malin", "haut")):
        c = _cas(client, t)
        r = client.post("/api/deux-modes/expliquer", json={"valeurs": c["valeurs"]}).get_json()
        med, pat = r["medecin"], r["patiente"]
        for f in pat["familles"]:
            somme = sum(x["contribution"] for x in med["contributions"]
                        if dm.reseau().famille(x["colonne"]) == f["famille"])
            assert f["effet"] == pytest.approx(somme)
            assert f["etat"] == ("haut" if somme > dm.SEUIL_FAMILLE else "bas" if somme < -dm.SEUIL_FAMILLE else "neutre")
        if med["methode"].startswith("SHAP"):          # le repli sans shap est approximatif
            assert pat["familles"][0]["etat"] == attendu
        assert "pas un diagnostic" in pat["suite"]
        assert pat["niveau"] == ("faible" if t == "benin" else "eleve")


def test_valeurs_invalides(client):
    assert client.post("/api/deux-modes/expliquer", json={"valeurs": [1, 2]}).status_code == 400
    assert client.post("/api/deux-modes/expliquer", json={"valeurs": ["a"] * 30}).status_code == 400
    assert client.post("/api/deux-modes/expliquer", json={"valeurs": [-1] * 30}).status_code == 400
    assert client.post("/api/deux-modes/expliquer", json={}).status_code == 400


def _faux_moteur(texte, wav):
    """Moteur de test : un vrai fichier WAV d'une seconde de silence."""
    import wave
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)
    return True


def test_voix_serveur(client, monkeypatch):
    dm._cache_voix.clear()
    monkeypatch.setattr(dm, "MOTEURS_VOIX", [("test", _faux_moteur)])
    r = client.post("/api/deux-modes/voix", json={"texte": "Des caractéristiques plutôt rassurantes."})
    assert r.status_code == 200 and r.mimetype == "audio/wav"
    assert r.data[:4] == b"RIFF" and r.headers["X-Moteur-Voix"] == "test"
    assert client.post("/api/deux-modes/voix", json={"texte": "   "}).status_code == 400


def test_voix_sans_moteur(client, monkeypatch):
    dm._cache_voix.clear()
    monkeypatch.setattr(dm, "MOTEURS_VOIX", [("aucun", lambda t, w: False)])
    r = client.post("/api/deux-modes/voix", json={"texte": "Bonjour."})
    assert r.status_code == 503 and "voix" in r.get_json()["erreur"].lower()
