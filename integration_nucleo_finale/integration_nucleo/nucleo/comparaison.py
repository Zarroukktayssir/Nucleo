"""Tableau 5 de l'article : 20 modèles de « Classification Learner » (MATLAB R2017b).

Chaque préréglage MATLAB est traduit par son équivalent scikit-learn, avec les
réglages documentés par MathWorks pour ces préréglages. Les modèles sont
évalués sur les MÊMES 30 découpages que l'IANN (399 cas d'apprentissage,
170 cas de test), puis en validation croisée à 5 plis sur les 569 cas, qui est
la validation par défaut de Classification Learner.

    python -m nucleo.comparaison
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, BaggingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

P = 30                     # nombre de variables
K_SCALE = np.sqrt(P)       # « kernel scale » MATLAB des SVM gaussiens moyens


# ---------------------------------------------------------------------------
# RUSBoost (Seiffert et al., 2010) : AdaBoost.M1 avec sous-échantillonnage
# aléatoire de la classe majoritaire à chaque itération (imbalanced-learn absent)
# ---------------------------------------------------------------------------
class RUSBoost(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=30, learning_rate=0.1, max_leaf_nodes=21, random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_leaf_nodes = max_leaf_nodes
        self.random_state = random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        X, y = np.asarray(X), np.asarray(y)
        self.classes_ = np.unique(y)
        n = len(y)
        w = np.full(n, 1.0 / n)
        idx_c = [np.where(y == c)[0] for c in self.classes_]
        n_min = min(len(i) for i in idx_c)
        self.arbres_, self.alphas_ = [], []
        for _ in range(self.n_estimators):
            sel = np.concatenate([rng.choice(i, n_min, replace=False) for i in idx_c])
            arbre = DecisionTreeClassifier(max_leaf_nodes=self.max_leaf_nodes,
                                           random_state=int(rng.integers(1 << 31)))
            arbre.fit(X[sel], y[sel], sample_weight=w[sel] / w[sel].sum())
            faux = arbre.predict(X) != y
            err = np.clip(w[faux].sum() / w.sum(), 1e-10, None)
            if err >= 0.5:
                break
            alpha = self.learning_rate * np.log((1 - err) / err)
            w = w * np.exp(alpha * faux)
            w /= w.sum()
            self.arbres_.append(arbre)
            self.alphas_.append(alpha)
        return self

    def predict(self, X):
        votes = np.zeros((len(X), len(self.classes_)))
        for a, arbre in zip(self.alphas_, self.arbres_):
            votes[np.arange(len(X)), np.searchsorted(self.classes_, arbre.predict(X))] += a
        return self.classes_[votes.argmax(1)]


def _std(m):
    """Classification Learner standardise les données des SVM et des KNN."""
    return make_pipeline(StandardScaler(), m)


def _poids_carre_inverse(d):
    with np.errstate(divide="ignore"):
        w = 1.0 / d ** 2
    w[~np.isfinite(w)] = 1e12
    return w


def modeles(graine: int = 0, standardiser: bool = True) -> dict:
    """Les 20 préréglages du tableau 5 (numérotation de l'article)."""
    s = _std if standardiser else (lambda m: m)
    arbre = lambda splits: DecisionTreeClassifier(max_leaf_nodes=splits + 1, random_state=graine)
    return {
        "1.1 Fine Tree": arbre(100),
        "1.2 Medium Tree": arbre(20),
        "1.3 Coarse Tree": arbre(4),
        "1.4 Linear SVM": s(SVC(kernel="linear", C=1)),
        "1.5 Quadratic SVM": s(SVC(kernel="poly", degree=2, gamma=1, coef0=1, C=1)),
        "1.6 Cubic SVM": s(SVC(kernel="poly", degree=3, gamma=1, coef0=1, C=1)),
        "1.7 Fine Gaussian SVM": s(SVC(kernel="rbf", gamma=1 / (K_SCALE / 4) ** 2, C=1)),
        "1.8 Medium Gaussian SVM": s(SVC(kernel="rbf", gamma=1 / K_SCALE ** 2, C=1)),
        "1.9 Coarse Gaussian SVM": s(SVC(kernel="rbf", gamma=1 / (4 * K_SCALE) ** 2, C=1)),
        "1.10 Fine KNN": s(KNeighborsClassifier(1)),
        "1.11 Medium KNN": s(KNeighborsClassifier(10)),
        "1.12 Coarse KNN": s(KNeighborsClassifier(100)),
        "1.13 Cosine KNN": s(KNeighborsClassifier(10, metric="cosine", algorithm="brute")),
        "1.14 Cubic KNN": s(KNeighborsClassifier(10, metric="minkowski", p=3)),
        "1.15 Weighted KNN": s(KNeighborsClassifier(10, weights=_poids_carre_inverse)),
        "1.16 Boosted Trees": AdaBoostClassifier(DecisionTreeClassifier(max_leaf_nodes=21), n_estimators=30,
                                                 learning_rate=0.1, random_state=graine),
        "1.17 Bagged Trees": BaggingClassifier(DecisionTreeClassifier(), n_estimators=30, random_state=graine),
        "1.18 Subspace Discriminant": BaggingClassifier(LinearDiscriminantAnalysis(), n_estimators=30,
                                                        max_features=P // 2, bootstrap=False, random_state=graine),
        "1.19 Subspace KNN": s(BaggingClassifier(KNeighborsClassifier(1), n_estimators=30, max_features=P // 2,
                                                 bootstrap=False, random_state=graine)),
        "1.20 RUSBoosted Trees": RUSBoost(30, 0.1, 21, random_state=graine),
    }


# Tableau 5 de l'article (p. 22)
ARTICLE_T5 = {
    "1.1 Fine Tree": 97.2, "1.2 Medium Tree": 96.9, "1.3 Coarse Tree": 97.5, "1.4 Linear SVM": 98.0,
    "1.5 Quadratic SVM": 97.7, "1.6 Cubic SVM": 97.0, "1.7 Fine Gaussian SVM": 80.7,
    "1.8 Medium Gaussian SVM": 97.9, "1.9 Coarse Gaussian SVM": 98.1, "1.10 Fine KNN": 79.8,
    "1.11 Medium KNN": 97.8, "1.12 Coarse KNN": 96.3, "1.13 Cosine KNN": 97.1, "1.14 Cubic KNN": 97.6,
    "1.15 Weighted KNN": 97.8, "1.16 Boosted Trees": 62.7, "1.17 Bagged Trees": 97.3,
    "1.18 Subspace Discriminant": 95.8, "1.19 Subspace KNN": 85.4, "1.20 RUSBoosted Trees": 62.7,
    "1.21 Proposed IANN": 98.8,
}

# Tableau 6 de l'article (p. 22) : autres travaux, cités seulement
ARTICLE_T6 = [
    ("Aalaei et al. (2016)", "GA-Based ANN", 96.50), ("Salama & Abdelhalim (2012)", "SMO", 97.70),
    ("Xue, Zhang & Browne (2014)", "PSO", 92.98), ("Nekkaa & Boughaci (2015)", "MA+SVM", 97.88),
    ("Quy et al. (2020)", "APSO-NN", 98.24), ("Amrane et al. (2018)", "KNN", 97.51),
    ("Abdar et al. (2020)", "SV-NB-3-MetaClassifier", 98.07),
]


# Sans standardisation, les SVM linéaire et polynomiaux ne convergent pas en un temps
# raisonnable (valeurs de 0,001 à 4 000) : la variante « brute » ne garde que ceux-ci.
SANS_STD = ["1.7 Fine Gaussian SVM", "1.8 Medium Gaussian SVM", "1.9 Coarse Gaussian SVM",
            "1.10 Fine KNN", "1.11 Medium KNN", "1.12 Coarse KNN", "1.13 Cosine KNN",
            "1.14 Cubic KNN", "1.15 Weighted KNN", "1.19 Subspace KNN"]


def comparer(X, y, decoupages, standardiser=True):
    """Exactitude (%) sur les 170 cas de test de chaque découpage."""
    lignes = []
    for k, (i_app, i_test) in enumerate(decoupages, start=1):
        for nom, m in modeles(graine=k, standardiser=standardiser).items():
            if not standardiser and nom not in SANS_STD:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[i_app], y[i_app])
                acc = 100 * float((m.predict(X[i_test]) == y[i_test]).mean())
            lignes.append({"essai": k, "modele": nom, "acc_test_170": acc})
    return pd.DataFrame(lignes)


def cv5(X, y, standardiser=True, graine=0):
    """Validation croisée à 5 plis sur les 569 cas (défaut de Classification Learner)."""
    skf = StratifiedKFold(5, shuffle=True, random_state=graine)
    res = {}
    for nom in modeles():
        pred = np.empty_like(y)
        for i_app, i_test in skf.split(X, y):
            m = modeles(graine, standardiser)[nom]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X[i_app], y[i_app])
                pred[i_test] = m.predict(X[i_test])
        res[nom] = 100 * float((pred == y).mean())
    return res


def tableau5(X, y, essais, dossier):
    """Écrit tableau5_comparaison.csv et tableau5_30_essais.csv ; renvoie le résumé."""
    t = time.time()
    decoupages = [(e["_i399"], e["_i170"]) for e in essais]
    brut = comparer(X, y, decoupages)
    brut.to_csv(dossier / "tableau5_30_essais.csv", index=False)
    sans = comparer(X, y, decoupages, standardiser=False).groupby("modele").acc_test_170.mean()
    cv = cv5(X, y)
    g = brut.groupby("modele").acc_test_170
    res = pd.DataFrame({"moyenne": g.mean(), "ecart_type": g.std(ddof=1), "min": g.min(), "max": g.max()})
    res["cv5_569"] = pd.Series(cv)
    res["sans_standardisation"] = sans
    res["article"] = pd.Series(ARTICLE_T5)
    iann = [e["acc_test_170"] for e in essais]
    res.loc["1.21 Proposed IANN"] = [np.mean(iann), np.std(iann, ddof=1), np.min(iann), np.max(iann),
                                     np.nan, np.nan, 98.8]
    res = res.reindex(list(ARTICLE_T5))
    res.index.name = "modele"
    res.reset_index().to_csv(dossier / "tableau5_comparaison.csv", index=False)
    print("      tableau 5 en %.0f s" % (time.time() - t))
    return res


if __name__ == "__main__":
    from pathlib import Path

    from . import donnees, reproduction
    X, y = donnees.charger_wdbc()
    Xv = X.to_numpy()
    essais = [reproduction.essai(Xv, y, k) for k in range(1, reproduction.N_ESSAIS + 1)]
    r = tableau5(Xv, y, essais, Path(reproduction.RESULTATS))
    from . import figures
    figures.tracer_tableau5(r, Path(reproduction.RESULTATS) / "figures")
    print(r.round(1).to_string())
