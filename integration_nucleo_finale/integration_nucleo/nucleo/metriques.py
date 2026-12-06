"""Métriques de l'article, classe positive = « normal » (classe 0), comme au tableau 4."""
from __future__ import annotations

import numpy as np


def matrice(y_vrai, y_pred) -> np.ndarray:
    """Matrice 2 x 2 au format de l'article : lignes = vraie classe (normal, cancéreux)."""
    m = np.zeros((2, 2), dtype=int)
    for a, b in zip(np.asarray(y_vrai, int), np.asarray(y_pred, int)):
        m[a, b] += 1
    return m


def scores(y_vrai, y_pred) -> dict:
    """Exactitude, sensibilité, spécificité, précision, F-score (en %), positif = normal."""
    m = matrice(y_vrai, y_pred)
    vp, fn = m[0, 0], m[0, 1]       # normaux bien / mal classés
    fp, vn = m[1, 0], m[1, 1]       # cancéreux classés normaux / bien classés
    n = m.sum()
    sens = vp / (vp + fn) if vp + fn else np.nan
    spec = vn / (vn + fp) if vn + fp else np.nan
    prec = vp / (vp + fp) if vp + fp else np.nan
    f = 2 * prec * sens / (prec + sens) if prec + sens else np.nan
    return {
        "exactitude": 100 * (vp + vn) / n,
        "sensibilite": 100 * sens,
        "specificite": 100 * spec,
        "precision": 100 * prec,
        "f_score": 100 * f,
        "vp": int(vp), "fn": int(fn), "fp": int(fp), "vn": int(vn),
    }


def auc(y_vrai, score_malin) -> float:
    """Aire sous la courbe ROC (statistique de Mann-Whitney), score = P(cancéreux)."""
    y = np.asarray(y_vrai, int)
    s = np.asarray(score_malin, float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    comp = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(comp / (len(pos) * len(neg)))


def roc(y_vrai, score_malin):
    """Points (taux de faux positifs, taux de vrais positifs) pour P(cancéreux)."""
    y = np.asarray(y_vrai, int)
    s = np.asarray(score_malin, float)
    seuils = np.r_[np.inf, np.sort(np.unique(s))[::-1]]
    fpr = [((s >= t) & (y == 0)).sum() / max((y == 0).sum(), 1) for t in seuils]
    tpr = [((s >= t) & (y == 1)).sum() / max((y == 1).sum(), 1) for t in seuils]
    return np.array(fpr), np.array(tpr)
