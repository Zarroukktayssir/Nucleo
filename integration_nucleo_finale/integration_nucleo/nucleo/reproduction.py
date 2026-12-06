"""Rejoue les expériences de l'article avec la réimplémentation de `patternnet`.

    python -m nucleo.reproduction            # tout : tableaux 3/4, 2, 7, modèle servi
    python -m nucleo.reproduction --rapide   # tableau 2 sans les 30 répétitions

Écrit les résultats dans resultats/ et le modèle servi (essai n° 1) dans modele/.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import donnees, metriques
from .patternnet import PatternNet, dividerand, mise_de_cote

RACINE = Path(__file__).resolve().parent.parent
RESULTATS = RACINE / "resultats"
MODELE = RACINE / "modele" / "iann_essai1.json"

NEURONES = 15                 # article, p. 13-14
N_TEST_FINAL = 170            # article, p. 14 et figure 10
N_ESSAIS = 30                 # article, tableau 3
RATIOS = (0.70, 0.15, 0.15)   # article, p. 13-14
ESSAI_SERVI = 1               # fixé avant de voir les résultats


def _generateurs(graine: int):
    """Deux flux aléatoires indépendants : découpage et initialisation."""
    a, b = np.random.SeedSequence(graine).spawn(2)
    return np.random.default_rng(a), int(b.generate_state(1)[0])


# --------------------------------------------------------------------------
# Tableaux 3 et 4 : 30 essais, 170 cas mis de côté, 279/60/60 sur les 399
# --------------------------------------------------------------------------
def essai(X: np.ndarray, y: np.ndarray, graine: int, neurones: int = NEURONES) -> dict:
    rng, graine_init = _generateurs(graine)
    i399, i170 = mise_de_cote(len(y), N_TEST_FINAL, rng)
    tr, va, te = dividerand(len(i399), rng, RATIOS)
    X399, y399 = X[i399], y[i399]
    net = PatternNet(neurones, graine=graine_init).fit(X399, y399, tr, va, te)

    pred399 = net.predict(X399)
    pred170 = net.predict(X[i170])
    p170 = net.predict_proba(X[i170])[:, 1]
    p399 = net.predict_proba(X399)[:, 1]
    acc = lambda idx: 100 * float((pred399[idx] == y399[idx]).mean())
    h = net.historique
    return {
        "essai": graine,
        "acc_entrainement": acc(tr),
        "acc_validation": acc(va),
        "acc_test_interne": acc(te),
        "acc_test_170": 100 * float((pred170 == y[i170]).mean()),
        "erreur_test_170": 100 * float((pred170 != y[i170]).mean()),
        "auc_399": metriques.auc(y399, p399),
        "auc_170": metriques.auc(y[i170], p170),
        "epoques": h.epoques[-1],
        "meilleure_epoque": h.meilleure_epoque,
        "ce_val_meilleure": h.perf_val[h.meilleure_epoque],
        "arret": h.arret,
        "scores_399": metriques.scores(y399, pred399),
        "scores_170": metriques.scores(y[i170], pred170),
        # pour les figures et le modèle servi
        "_net": net, "_i399": i399, "_i170": i170, "_tr": tr, "_va": va, "_te": te,
        "_p399": p399, "_p170": p170,
    }


def tableau3(X, y, n=N_ESSAIS):
    essais = [essai(X, y, k) for k in range(1, n + 1)]
    lignes = []
    for e in essais:
        l = {k: v for k, v in e.items() if not k.startswith("_") and not k.startswith("scores")}
        for nom, s in (("399", e["scores_399"]), ("170", e["scores_170"])):
            for m in ("sensibilite", "specificite", "precision", "f_score"):
                l[f"{m}_{nom}"] = s[m]
        lignes.append(l)
    return pd.DataFrame(lignes), essais


# --------------------------------------------------------------------------
# Tableau 2 : 10 à 20 neurones x 4 découpages
# --------------------------------------------------------------------------
DECOUPAGES = [(0.50, 0.25, 0.25), (0.60, 0.20, 0.20), (0.70, 0.15, 0.15), (0.80, 0.10, 0.10)]


def tableau2(X, y, repetitions: int = 1, graine0: int = 1000):
    lignes = []
    for d, ratios in enumerate(DECOUPAGES):
        for s in range(10, 21):
            for r in range(repetitions):
                rng, g_init = _generateurs(graine0 + 10000 * d + 100 * s + r)
                tr, va, te = dividerand(len(y), rng, ratios)
                net = PatternNet(s, graine=g_init).fit(X, y, tr, va, te)
                p = net.predict(X)
                lignes.append({
                    "decoupage": "/".join(str(int(100 * v)) for v in ratios),
                    "neurones": s, "repetition": r + 1,
                    "acc_entrainement": 100 * float((p[tr] == y[tr]).mean()),
                    "acc_validation": 100 * float((p[va] == y[va]).mean()),
                    "acc_test": 100 * float((p[te] == y[te]).mean()),
                    "epoques": net.historique.epoques[-1],
                })
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# Tableau 7 : validation croisée à 10 plis
# --------------------------------------------------------------------------
def tableau7(X, y, graine: int = 7):
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=graine)
    lignes = []
    for k, (i_app, i_test) in enumerate(skf.split(X, y), start=1):
        rng, g_init = _generateurs(graine * 100 + k)
        tr, va, te = dividerand(len(i_app), rng, RATIOS)
        net = PatternNet(NEURONES, graine=g_init).fit(X[i_app], y[i_app], tr, va, te)
        p_app = net.predict(X[i_app])
        p_test = net.predict(X[i_test])
        lignes.append({
            "pli": f"K-{k}",
            "acc_entrainement": 100 * float((p_app[tr] == y[i_app][tr]).mean()),
            "acc_test": 100 * float((p_test == y[i_test]).mean()),
            "n_test": len(i_test),
        })
    return pd.DataFrame(lignes)


# --------------------------------------------------------------------------
# Modèle servi par l'application
# --------------------------------------------------------------------------
def exporter_modele(e: dict, X: pd.DataFrame, y: np.ndarray, resume: dict, chemin=MODELE):
    net: PatternNet = e["_net"]
    Xv = X.to_numpy()
    i399 = e["_i399"]
    exemples = []
    for nom, cible in (("Exemple bénin (test)", 0), ("Exemple malin (test)", 1)):
        # premier cas du test mis de côté de cette classe : jamais vu à l'entraînement
        i = int(next(i for i in e["_i170"] if y[i] == cible))
        exemples.append({"nom": nom, "indice_wdbc": i, "realite": int(y[i]),
                         "valeurs": Xv[i].tolist()})
    cas_test = [{"indice_wdbc": int(i), "realite": int(y[i]), "valeurs": Xv[i].tolist()}
                for i in e["_i170"]]
    import sklearn
    paquet = {
        "format": "nucleo-iann-1",
        "description": "IANN (Rahman et al., 2021) : patternnet(15), trainscg, essai n° 1",
        "date": datetime.now().isoformat(timespec="seconds"),
        "colonnes": list(X.columns),
        "libelles": [donnees.libelle(c) for c in X.columns],
        "classes": donnees.CLASSES,
        "reseau": net.etat(),
        "entrainement": {
            "essai": e["essai"], "epoques": e["epoques"],
            "meilleure_epoque": e["meilleure_epoque"], "arret": e["arret"],
            "historique": {
                "perf_train": net.historique.perf_train,
                "perf_val": net.historique.perf_val,
                "perf_test": net.historique.perf_test,
                "gradient": net.historique.gradient,
                "echecs_val": net.historique.echecs_val,
            },
        },
        "indicateurs_essai1": {k: e[k] for k in (
            "acc_entrainement", "acc_validation", "acc_test_interne", "acc_test_170",
            "auc_399", "auc_170", "scores_399", "scores_170")},
        "resume_30_essais": resume,
        # 399 cas d'entraînement : référence pour SHAP et LIME (jamais le test)
        "donnees_entrainement": {"X": Xv[i399].tolist(), "y": y[i399].tolist()},
        "plages": {"min": Xv[i399].min(0).tolist(), "max": Xv[i399].max(0).tolist()},
        "exemples": exemples,
        "cas_test": cas_test,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__},
    }
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(paquet, ensure_ascii=False), encoding="utf-8")
    return chemin


def controle(X, y, essais) -> pd.DataFrame:
    """Contrôle : modèles de référence scikit-learn sur les mêmes 30 découpages."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    res = {"logistique": [], "mlp_tanh15_lbfgs": []}
    for e in essais:
        a, b = e["_i399"], e["_i170"]
        mods = {"logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                "mlp_tanh15_lbfgs": make_pipeline(StandardScaler(), MLPClassifier(
                    (15,), activation="tanh", solver="lbfgs", max_iter=2000, random_state=e["essai"]))}
        for nom, mod in mods.items():
            mod.fit(X[a], y[a])
            res[nom].append(100 * float((mod.predict(X[b]) == y[b]).mean()))
    df = pd.DataFrame(res)
    df.insert(0, "essai", [e["essai"] for e in essais])
    df["iann"] = [e["acc_test_170"] for e in essais]
    return df


def resumer(df3: pd.DataFrame) -> dict:
    cols = ["acc_entrainement", "acc_validation", "acc_test_interne", "acc_test_170",
            "erreur_test_170", "auc_170", "sensibilite_170", "specificite_170",
            "f_score_170", "epoques", "meilleure_epoque"]
    return {c: {"moyenne": float(df3[c].mean()), "ecart_type": float(df3[c].std(ddof=1)),
                "min": float(df3[c].min()), "max": float(df3[c].max())} for c in cols}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rapide", action="store_true", help="tableau 2 sans 30 répétitions")
    ap.add_argument("--csv", default=None, help="fichier UCI wdbc.data (facultatif)")
    a = ap.parse_args(argv)

    RESULTATS.mkdir(exist_ok=True)
    X, y = donnees.charger_wdbc(a.csv)
    Xv = X.to_numpy()
    t0 = time.time()

    print("[1/5] Tableau 3 : 30 essais ...")
    df3, essais = tableau3(Xv, y)
    df3.to_csv(RESULTATS / "tableau3_30_essais.csv", index=False)
    resume = resumer(df3)
    (RESULTATS / "resume_30_essais.json").write_text(json.dumps(resume, indent=2, ensure_ascii=False), encoding="utf-8")
    print("      test 170 : %.2f %% ± %.2f" % (resume["acc_test_170"]["moyenne"],
                                              resume["acc_test_170"]["ecart_type"]))

    print("[2/5] Tableau 2 : un essai par case ...")
    tableau2(Xv, y, 1).to_csv(RESULTATS / "tableau2_un_essai.csv", index=False)
    if not a.rapide:
        print("      ... puis 30 essais par case (ajout) ...")
        tableau2(Xv, y, 30).to_csv(RESULTATS / "tableau2_30_essais.csv", index=False)

    print("[3/5] Tableau 7 : validation croisée à 10 plis ...")
    tableau7(Xv, y).to_csv(RESULTATS / "tableau7_cv10.csv", index=False)

    print("[4/5] Tableau 5 : 20 classifieurs de comparaison + contrôle ...")
    controle(Xv, y, essais).to_csv(RESULTATS / "controle_modeles_reference.csv", index=False)
    from . import comparaison
    res5 = comparaison.tableau5(Xv, y, essais, RESULTATS)

    print("[5/5] Export du modèle servi (essai n° %d) ..." % ESSAI_SERVI)
    chemin = exporter_modele(essais[ESSAI_SERVI - 1], X, y, resume)
    print("      ->", chemin)
    try:
        from . import explications, modele
        modele.charger.cache_clear()
        explications._cache.clear()
        g = explications.shap_global(modele.charger())
        (RESULTATS / "shap_global.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
        print("      importance SHAP globale ->", RESULTATS / "shap_global.json")
    except ImportError:
        print("      (shap absent : importance globale non calculée)")
    try:
        from . import figures
        figures.tracer(essais, df3, y, RESULTATS / "figures")
        figures.tracer_tableau5(res5, RESULTATS / "figures")
        print("      figures ->", RESULTATS / "figures")
    except ImportError:
        print("      (matplotlib absent : figures non tracées)")
    print("Terminé en %.0f s." % (time.time() - t0))
    return df3, essais


if __name__ == "__main__":
    main()
