"""SHAP et LIME appliqués au modèle reproduit, sans jamais le modifier.

Les deux méthodes n'appellent que `predict_proba` du réseau. La quantité
expliquée est la probabilité « cancéreux (malin) » donnée par la sortie softmax.

    python -m nucleo.explications   # importance SHAP globale sur les 170 cas de test
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .modele import ModeleServi, charger

GRAINE_LIME = 0          # LIME tire des voisins au hasard : graine fixe -> même cas, même explication
N_VOISINS_LIME = 5000    # valeur par défaut de LIME
N_FEATURES_LIME = 10     # valeur par défaut de LIME
GRAINE_SHAP = 0
K_FOND_SHAP = 20         # résumé des 399 cas d'entraînement en 20 centres (shap.kmeans)


def implementation_lime() -> str:
    """Bibliothèque LIME officielle : installée par pip, sinon la copie incluse dans vendor/."""
    try:
        import lime.lime_tabular  # noqa: F401
        return "officielle"
    except Exception:
        pass
    import sys
    vendor = str(Path(__file__).resolve().parent.parent / "vendor")
    if vendor not in sys.path:
        sys.path.append(vendor)
        try:
            import lime.lime_tabular  # noqa: F401
            return "officielle"
        except Exception:
            sys.path.remove(vendor)
    return "locale"


def version_shap() -> str | None:
    try:
        import shap
        return shap.__version__
    except Exception:
        return None


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
class ExplicateurSHAP:
    def __init__(self, m: ModeleServi):
        import shap
        self.m = m
        self.fond = shap.kmeans(m.X_ref, K_FOND_SHAP)
        self.f = lambda X: m.predict_proba(np.atleast_2d(X))[:, 1]
        self.exp = shap.KernelExplainer(self.f, self.fond)
        self.base = float(np.atleast_1d(self.exp.expected_value)[0])

    def expliquer(self, x: np.ndarray, nsamples="auto") -> dict:
        t = time.time()
        np.random.seed(GRAINE_SHAP)   # KernelExplainer tire ses coalitions avec np.random : même cas, même explication
        phi = np.asarray(self.exp.shap_values(x[None, :], nsamples=nsamples, silent=True)).reshape(-1)
        fx = float(self.f(x)[0])
        ordre = np.argsort(-np.abs(phi))
        return {
            "methode": "SHAP",
            "bibliotheque": f"shap {version_shap()} (KernelExplainer)",
            "quantite": "probabilité « cancéreux »",
            "valeur_de_base": self.base,
            "prediction": fx,
            "somme_contributions": float(phi.sum()),
            "ecart_additivite": float(abs(self.base + phi.sum() - fx)),
            "contributions": [
                {"colonne": self.m.colonnes[i], "libelle": self.m.libelles[i],
                 "valeur": float(x[i]), "contribution": float(phi[i])}
                for i in ordre
            ],
            "duree_s": round(time.time() - t, 2),
            "fond": f"{K_FOND_SHAP} centres k-means des 399 cas d'entraînement",
        }


# --------------------------------------------------------------------------
# LIME
# --------------------------------------------------------------------------
class ExplicateurLIMEServi:
    def __init__(self, m: ModeleServi):
        self.m = m
        self.impl = implementation_lime()

    def _explicateur(self):
        # recréé à chaque appel avec la même graine : résultat reproductible
        if self.impl == "officielle":
            from lime.lime_tabular import LimeTabularExplainer
            return LimeTabularExplainer(self.m.X_ref, feature_names=self.m.colonnes,
                                        class_names=["normal", "cancereux"],
                                        discretize_continuous=True, discretizer="quartile",
                                        random_state=GRAINE_LIME)
        from .lime_local import ExplicateurLIME
        return ExplicateurLIME(self.m.X_ref, self.m.colonnes, ["normal", "cancereux"],
                               random_state=GRAINE_LIME)

    def expliquer(self, x: np.ndarray) -> dict:
        t = time.time()
        e = self._explicateur()
        if self.impl == "officielle":
            exp = e.explain_instance(x, self.m.predict_proba, labels=(1,),
                                     num_features=N_FEATURES_LIME, num_samples=N_VOISINS_LIME)
            liste = [(nom, float(w), int(i)) for (nom, w), (i, _) in zip(exp.as_list(label=1), exp.as_map()[1])]
            r = {"intercept": float(exp.intercept[1]), "liste": liste, "score": float(exp.score),
                 "prediction_locale": float(np.ravel(exp.local_pred)[0]),
                 "prediction_modele": float(self.m.predict_proba(x[None, :])[0, 1])}
        else:
            r = e.explain_instance(x, self.m.predict_proba, labels=(1,),
                                   num_features=N_FEATURES_LIME, num_samples=N_VOISINS_LIME)[1]
        return {
            "methode": "LIME",
            "bibliotheque": ("lime (bibliothèque officielle)" if self.impl == "officielle"
                             else "réimplémentation de LimeTabularExplainer (lime non installé)"),
            "quantite": "probabilité « cancéreux »",
            "intercept": r["intercept"],
            "prediction_locale": r["prediction_locale"],
            "prediction": r["prediction_modele"],
            "r2_local": r["score"],
            "conditions": [
                {"condition": _traduire(cond, self.m), "colonne": self.m.colonnes[i],
                 "libelle": self.m.libelles[i], "valeur": float(x[i]), "poids": w}
                for cond, w, i in r["liste"]
            ],
            "reglages": f"{N_VOISINS_LIME} voisins, quartiles, {N_FEATURES_LIME} variables, graine {GRAINE_LIME}",
            "duree_s": round(time.time() - t, 2),
        }


def _traduire(cond: str, m: ModeleServi) -> str:
    """'aire_pire > 1084.00' -> 'Aire (pire valeur) > 1084,00'."""
    for c, l in sorted(zip(m.colonnes, m.libelles), key=lambda t: -len(t[0])):
        if c in cond:
            cond = cond.replace(c, l)
            break
    return cond.replace(".", ",").replace("<=", "≤")


# --------------------------------------------------------------------------
# Accès partagé
# --------------------------------------------------------------------------
_cache: dict = {}


def shap_pour(m: ModeleServi) -> ExplicateurSHAP:
    if "shap" not in _cache:
        _cache["shap"] = ExplicateurSHAP(m)
    return _cache["shap"]


def lime_pour(m: ModeleServi) -> ExplicateurLIMEServi:
    if "lime" not in _cache:
        _cache["lime"] = ExplicateurLIMEServi(m)
    return _cache["lime"]


def shap_global(m: ModeleServi, nsamples: int = 500) -> dict:
    """Moyenne des |SHAP| sur les 170 cas de test mis de côté."""
    ex = shap_pour(m)
    X = np.array([c["valeurs"] for c in m.paquet["cas_test"]])
    t = time.time()
    np.random.seed(GRAINE_SHAP)
    phi = np.asarray(ex.exp.shap_values(X, nsamples=nsamples, silent=True))
    phi = phi.reshape(len(X), -1)
    moy = np.abs(phi).mean(axis=0)
    ordre = np.argsort(-moy)
    return {"n_cas": len(X), "nsamples": nsamples, "duree_s": round(time.time() - t, 1),
            "importance": [{"colonne": m.colonnes[i], "libelle": m.libelles[i],
                            "moyenne_abs": float(moy[i])} for i in ordre]}


if __name__ == "__main__":
    m = charger()
    sortie = Path(__file__).resolve().parent.parent / "resultats" / "shap_global.json"
    g = shap_global(m)
    sortie.write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SHAP global :", g["n_cas"], "cas en", g["duree_s"], "s ->", sortie)
