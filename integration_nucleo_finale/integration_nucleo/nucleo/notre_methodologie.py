"""Notre méthodologie (présentation, partie 06 « Sept étapes, quatre lots »).

    1 Comprendre    statistiques, distributions, déséquilibre des classes
    2 Prétraiter    valeurs manquantes, normalisation réglée sur l'entraînement seul, découpage
    3 Modèle de base  premier réseau simple (10 neurones, défaut MATLAB)
    4 Taguchi       neurones de 10 à 20 : rapport signal/bruit, comparé à la validation croisée
    5 Évaluer       précision, rappel, F1, matrice de confusion (positif = malin)
    6 Comparer      SVM, Random Forest, régression logistique, KNN
    7 Expliquer     SHAP et LIME (nucleo/explications.py)

Tout est évalué sur les MÊMES 30 découpages que la reproduction (399 / 170),
et l'ensemble de test (170 cas) ne sert jamais à choisir quoi que ce soit.

    python -m nucleo.notre_methodologie
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import donnees, metriques
from .patternnet import PatternNet, dividerand
from .reproduction import RATIOS, RESULTATS, _generateurs, essai

DOSSIER = RESULTATS / "notre_methodologie"
NEURONES = list(range(10, 21))


def _scores_malin(y_vrai, y_pred, p_malin=None) -> dict:
    """Positif = malin (cancéreux) : rappel = cancers détectés."""
    m = metriques.matrice(y_vrai, y_pred)
    vn, fp, fn, vp = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
    prec = vp / (vp + fp) if vp + fp else 0.0
    rap = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * prec * rap / (prec + rap) if prec + rap else 0.0
    d = {"exactitude": 100 * (vp + vn) / m.sum(), "precision": 100 * prec, "rappel": 100 * rap,
         "f1": 100 * f1, "specificite": 100 * vn / (vn + fp), "vp": int(vp), "fn": int(fn),
         "fp": int(fp), "vn": int(vn)}
    if p_malin is not None:
        d["auc"] = metriques.auc(y_vrai, p_malin)
    return d


# --------------------------------------------------------------------------
# 1. Comprendre
# --------------------------------------------------------------------------
def etape1_exploration(X: pd.DataFrame, y: np.ndarray) -> dict:
    stats = X.describe().T[["mean", "std", "min", "max"]]
    stats.columns = ["moyenne", "ecart_type", "min", "max"]
    stats["moyenne_benin"] = X[y == 0].mean()
    stats["moyenne_malin"] = X[y == 1].mean()
    # écart standardisé entre classes (d de Cohen) : quelles mesures séparent le mieux
    sd = np.sqrt((X[y == 0].var() + X[y == 1].var()) / 2)
    stats["ecart_standardise"] = (stats.moyenne_malin - stats.moyenne_benin) / sd
    stats.index.name = "colonne"
    stats.insert(0, "libelle", [donnees.libelle(c) for c in stats.index])
    stats.round(5).to_csv(DOSSIER / "etape1_statistiques.csv")
    return {
        "n_cas": int(len(y)), "n_variables": int(X.shape[1]), "manquantes": int(X.isna().sum().sum()),
        "benins": int((y == 0).sum()), "malins": int((y == 1).sum()),
        "part_benins": float(100 * (y == 0).mean()),
        "rapport_echelles": float(X.max().max() / X[X > 0].min().min()),
        "meilleures_separatrices": stats.ecart_standardise.abs().sort_values(ascending=False).head(6).index.tolist(),
    }


# --------------------------------------------------------------------------
# 2 et 3. Prétraitement + modèle de base / réseau évalué
# --------------------------------------------------------------------------
def entrainer_reseau(X, y, i399, i170, neurones, graine):
    """Réseau patternnet, mise à l'échelle réglée sur les 279 cas d'entraînement SEULS."""
    rng, g_init = _generateurs(graine)
    _ = rng.permutation(len(y))          # même tirage 399/170 que la reproduction (déjà fourni)
    tr, va, te = dividerand(len(i399), rng, RATIOS)
    X399, y399 = X[i399], y[i399]
    net = PatternNet(neurones, graine=g_init).fit(X399, y399, tr, va, te, X_echelle=X399[tr])
    return net, tr, va


# --------------------------------------------------------------------------
# 4. Choix du nombre de neurones : Taguchi (S/N) contre validation croisée
# --------------------------------------------------------------------------
def rapport_sn_plus_grand(y_frac) -> float:
    """Taguchi « plus grand est meilleur » : S/N = -10 log10( moyenne(1 / y²) )."""
    y_frac = np.clip(np.asarray(y_frac, float), 1e-6, None)
    return float(-10 * np.log10(np.mean(1.0 / y_frac ** 2)))


def etape4_neurones(X, y, essais):
    """Pour chaque essai, sur ses 399 cas d'apprentissage uniquement :
    - Taguchi : exactitude de validation (60 cas) pour 10..20 neurones ; S/N sur les 30 répétitions ;
    - validation croisée : exactitude moyenne en 5 plis pour 10..20 neurones.
    """
    lignes = []
    for e in essais:
        k = e["essai"]
        i399 = e["_i399"]
        X399, y399 = X[i399], y[i399]
        skf = StratifiedKFold(5, shuffle=True, random_state=k)
        plis = list(skf.split(X399, y399))
        for s in NEURONES:
            net, tr, va = entrainer_reseau(X, y, i399, e["_i170"], s, 1000 * k + s)
            acc_val = float((net.predict(X399[va]) == y399[va]).mean())
            accs = []
            for j, (a, b) in enumerate(plis):
                rng, g = _generateurs(100000 * k + 100 * s + j)
                tr2, va2, te2 = dividerand(len(a), rng, (0.85, 0.15, 0.0))
                n2 = PatternNet(s, graine=g).fit(X399[a], y399[a], tr2, va2, None, X_echelle=X399[a][tr2])
                accs.append(float((n2.predict(X399[b]) == y399[b]).mean()))
            lignes.append({"essai": k, "neurones": s, "acc_validation": acc_val, "acc_cv5": float(np.mean(accs))})
    df = pd.DataFrame(lignes)
    df.to_csv(DOSSIER / "etape4_neurones_par_essai.csv", index=False)
    resume = df.groupby("neurones").agg(val_moy=("acc_validation", "mean"), val_et=("acc_validation", "std"),
                                         cv_moy=("acc_cv5", "mean"), cv_et=("acc_cv5", "std"))
    resume["sn_taguchi"] = df.groupby("neurones").acc_validation.apply(rapport_sn_plus_grand)
    resume.to_csv(DOSSIER / "etape4_neurones_resume.csv")
    choix_taguchi = int(resume.sn_taguchi.idxmax())
    choix_cv_global = int(resume.cv_moy.idxmax())
    # choix par essai (validation croisée imbriquée) : le plus honnête
    choix_cv_essai = df.loc[df.groupby("essai").acc_cv5.idxmax()].set_index("essai").neurones.astype(int)
    return resume, choix_taguchi, choix_cv_global, choix_cv_essai


# --------------------------------------------------------------------------
# 5 et 6. Évaluer et comparer sur les 170 cas de test
# --------------------------------------------------------------------------
def modeles_comparaison(graine):
    std = lambda m: make_pipeline(StandardScaler(), m)
    return {
        "SVM (noyau gaussien)": std(SVC(kernel="rbf", probability=True, random_state=graine)),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=graine),
        "Régression logistique": std(LogisticRegression(max_iter=5000)),
        "KNN (k = 5)": std(KNeighborsClassifier(5)),
    }


def etape5_6_evaluer(X, y, essais, choix_taguchi, choix_cv_essai):
    lignes = []
    for e in essais:
        k, i399, i170 = e["essai"], e["_i399"], e["_i170"]
        yt = y[i170]
        reseaux = {
            "Modèle de base (ANN 10 neurones)": 10,
            "ANN 15 neurones (article, échelle sur l'entraînement)": 15,
            f"ANN {choix_taguchi} neurones (notre Taguchi)": choix_taguchi,
            "ANN, neurones choisis par validation croisée": int(choix_cv_essai.loc[k]),
        }
        for nom, s in reseaux.items():
            net, _, _ = entrainer_reseau(X, y, i399, i170, s, 7000 * k + s)
            p = net.predict_proba(X[i170])[:, 1]
            lignes.append({"essai": k, "modele": nom, "neurones": s, **_scores_malin(yt, (p >= 0.5).astype(int), p)})
        p_iann = e["_net"].predict_proba(X[i170])[:, 1]
        lignes.append({"essai": k, "modele": "IANN reproduit (article)", "neurones": 15,
                       **_scores_malin(yt, (p_iann >= 0.5).astype(int), p_iann)})
        for nom, m in modeles_comparaison(k).items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[i399], y[i399])
            p = m.predict_proba(X[i170])[:, 1]
            lignes.append({"essai": k, "modele": nom, "neurones": None,
                           **_scores_malin(yt, m.predict(X[i170]), p)})
    df = pd.DataFrame(lignes)
    df.to_csv(DOSSIER / "etape5_6_par_essai.csv", index=False)
    cols = ["exactitude", "precision", "rappel", "f1", "specificite", "auc"]
    resume = df.groupby("modele", sort=False)[cols].agg(["mean", "std"])
    resume.columns = [f"{a}_{'moy' if b == 'mean' else 'et'}" for a, b in resume.columns]
    resume["fn_total_30_essais"] = df.groupby("modele", sort=False).fn.sum()
    resume.to_csv(DOSSIER / "etape5_6_resume.csv")
    return df, resume


def main():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    X, y = donnees.charger_wdbc()
    Xv = X.to_numpy()
    print("[1/4] Étape 1 : exploration ...")
    expl = etape1_exploration(X, y)
    print("[2/4] Reproduction des 30 découpages ...")
    essais = [essai(Xv, y, k) for k in range(1, 31)]
    print("[3/4] Étape 4 : Taguchi contre validation croisée (10 à 20 neurones) ...")
    resume4, ch_t, ch_cv, ch_cv_essai = etape4_neurones(Xv, y, essais)
    print(f"      Taguchi : {ch_t} neurones ; validation croisée : {ch_cv} neurones (global)")
    print("[4/4] Étapes 5 et 6 : évaluation et comparaison sur les 170 cas de test ...")
    df56, resume56 = etape5_6_evaluer(Xv, y, essais, ch_t, ch_cv_essai)
    synthese = {
        "exploration": expl,
        "choix_neurones": {"taguchi": ch_t, "validation_croisee_global": ch_cv,
                           "validation_croisee_par_essai": ch_cv_essai.value_counts().sort_index().to_dict()},
        "duree_s": round(time.time() - t0),
    }
    (DOSSIER / "synthese.json").write_text(json.dumps(synthese, ensure_ascii=False, indent=1, default=int), encoding="utf-8")
    try:
        from . import figures
        figures.tracer_notre(X, y, resume4, df56, DOSSIER.parent / "figures")
    except ImportError:
        pass
    print(resume56[["exactitude_moy", "rappel_moy", "f1_moy", "auc_moy"]].round(2).to_string())
    print("Terminé en %.0f s." % (time.time() - t0))


if __name__ == "__main__":
    main()
