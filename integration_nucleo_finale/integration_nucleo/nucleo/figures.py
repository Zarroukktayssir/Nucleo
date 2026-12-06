"""Figures de la reproduction (lancées à la fin de `python -m nucleo.reproduction`)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import metriques

NOUS, ART, GRIS = "#1f6f8b", "#c2571a", "#8a8a8a"

# Tableau 3 de l'article (p. 15), recopié tel quel pour la comparaison
ARTICLE_T3 = {
    "entrainement": [97.7, 98.5, 98.9, 98.2, 97.7, 98.6, 98.8, 98.4, 98.7, 98.5, 98.2, 98.8, 98.3, 98.5, 98.3,
                     98.5, 98.6, 98.8, 98.9, 98.8, 98.2, 98.5, 98.9, 98.6, 98.5, 98.4, 98.9, 98.6, 98.2, 98.6],
    "validation": [96.5, 98.7, 97.9, 98.7, 97.2, 98.6, 98.5, 98.2, 98.7, 98.5, 98.2, 98.8, 98.0, 98.3, 98.5,
                   98.5, 98.5, 98.5, 98.7, 98.5, 98.2, 98.5, 98.8, 98.5, 98.5, 98.4, 98.5, 98.1, 98.3, 97.5],
    "test": [98.7, 98.8, 99.2, 98.5, 98.6, 98.8, 99.2, 98.4, 99.2, 98.8, 98.8, 99.2, 98.6, 98.8, 98.7,
             98.9, 99.2, 99.2, 98.8, 98.9, 98.5, 98.7, 98.8, 98.3, 98.8, 99.0, 99.1, 98.4, 98.9, 98.6],
}


def _style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })


def tracer(essais, df3: pd.DataFrame, y: np.ndarray, dossier):
    _style()
    dossier.mkdir(parents=True, exist_ok=True)
    e1 = essais[0]
    h = e1["_net"].historique
    ep = np.array(h.epoques)

    # Courbe d'apprentissage (figure 5 de l'article)
    fig, ax = plt.subplots(figsize=(3.2, 2.6))
    for vals, lab, c in ((h.perf_train, "Entraînement", NOUS), (h.perf_val, "Validation", ART),
                         (h.perf_test, "Test interne", GRIS)):
        ax.plot(ep, vals, color=c, lw=1.4)
        ax.text(ep[-1] + 0.6, vals[-1], lab, color=c, fontsize=7, va="center")
    ax.axvline(h.meilleure_epoque, color="0.3", lw=0.8, ls=":")
    ax.text(h.meilleure_epoque, 0.5, f" meilleur réseau\n époque {h.meilleure_epoque}", fontsize=7,
            color="0.3", va="top")
    ax.set_yscale("log"); ax.set_xlabel("Époque"); ax.set_ylabel("Entropie croisée")
    ax.set_title(f"Arrêt à l'époque {ep[-1]} (essai n° 1)"); ax.set_xlim(0, ep[-1] + 12)
    fig.savefig(dossier / "fig_apprentissage.png"); plt.close(fig)

    # Matrices de confusion (figures 8 et 10)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9))
    for ax, (nom, s, n) in zip(axs, (("Entraînement (399 cas)", e1["scores_399"], 399),
                                     ("Test mis de côté (170 cas)", e1["scores_170"], 170))):
        M = np.array([[s["vp"], s["fn"]], [s["fp"], s["vn"]]])
        ax.imshow(np.eye(2), cmap="Greys", vmin=0, vmax=4)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]}\n{100 * M[i, j] / n:.1f} %", ha="center", va="center", fontsize=9)
        ax.set_xticks([0, 1], ["normal", "cancéreux"]); ax.set_yticks([0, 1], ["normal", "cancéreux"])
        ax.set_xlabel("Classe prédite"); ax.set_title(f"{nom} : {s['exactitude']:.1f} % exacts")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axs[0].set_ylabel("Vraie classe")
    for ax, l in zip(axs, "ab"):
        ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(dossier / "fig_matrices.png"); plt.close(fig)

    # ROC (figures 9 et 11)
    fig, ax = plt.subplots(figsize=(3.25, 3.0))
    for yy, pp, lab, c in ((y[e1["_i399"]], e1["_p399"], f"Entraînement 399 (AUC {e1['auc_399']:.3f})", NOUS),
                           (y[e1["_i170"]], e1["_p170"], f"Test 170 (AUC {e1['auc_170']:.3f})", ART)):
        f_, t_ = metriques.roc(yy, pp)
        ax.plot(f_, t_, color=c, lw=1.4, label=lab, drawstyle="steps-post")
    ax.plot([0, 1], [0, 1], color="0.7", lw=0.8, ls="--")
    ax.set_xlabel("Taux de faux positifs"); ax.set_ylabel("Taux de vrais positifs")
    ax.set_title("Courbes ROC, essai n° 1"); ax.legend(loc="lower right", fontsize=7); ax.margins(0.02)
    fig.savefig(dossier / "fig_roc.png"); plt.close(fig)

    # 30 essais : article contre reproduction (tableau 3)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    rng = np.random.default_rng(0)
    groupes = [(df3.acc_entrainement, ARTICLE_T3["entrainement"]), (df3.acc_validation, ARTICLE_T3["validation"]),
               (df3.acc_test_170, ARTICLE_T3["test"])]
    for g, (nous, art) in enumerate(groupes):
        for vals, c, dx in ((art, ART, -0.18), (nous, NOUS, 0.18)):
            xs = g + dx + rng.uniform(-0.07, 0.07, len(vals))
            ax.scatter(xs, vals, s=10, color=c, alpha=0.6, lw=0)
            ax.plot([g + dx - 0.12, g + dx + 0.12], [np.median(vals)] * 2, color=c, lw=2.2)
    ax.set_xticks(range(3), ["Entraînement\n(279 cas)", "Validation\n(60 cas)", "Test mis de côté\n(170 cas)"])
    ax.set_ylabel("Exactitude (%)"); ax.set_xlim(-0.6, 3.1)
    ax.text(2.42, np.median(ARTICLE_T3["test"]), "article", color=ART, fontsize=8, va="center")
    ax.text(2.42, np.median(df3.acc_test_170), "notre\nreproduction", color=NOUS, fontsize=8, va="center")
    ax.set_title(f"Test : {df3.acc_test_170.mean():.1f} % (nous) contre 98,8 % (article), 30 essais chacun")
    ax.margins(y=0.04)
    fig.savefig(dossier / "fig_30_essais.png"); plt.close(fig)


# ---------------------------------------------------------------------------
# Tableau 5 (méthodologie des auteurs) et notre méthodologie
# ---------------------------------------------------------------------------
def tracer_tableau5(res: pd.DataFrame, dossier):
    """res : sortie de comparaison.tableau5 (index = modèle)."""
    _style()
    r = res.copy()
    noms = [i.split(" ", 1)[1] for i in r.index]
    ypos = np.arange(len(r))[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.errorbar(r["moyenne"], ypos + 0.15, xerr=r["ecart_type"], fmt="o", color=NOUS, ms=4, lw=1,
                label="Notre reproduction (moyenne ± écart-type, 30 essais)")
    ax.scatter(r["article"], ypos - 0.15, marker="D", s=16, color=ART, label="Article (tableau 5)", zorder=3)
    ax.axvline(357 / 569 * 100, color="0.6", lw=0.8, ls=":")
    ax.text(357 / 569 * 100 + 0.4, ypos[0] + 0.6, "toujours « bénin »\n= 62,7 %", fontsize=7, color="0.4", va="top")
    ax.set_yticks(ypos, noms)
    ax.set_xlabel("Exactitude sur le test (%)")
    ax.set_title("Tableau 5 : 20 classifieurs et l'IANN, sur les mêmes 30 découpages")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_xlim(55, 101)
    fig.savefig(dossier / "fig_tableau5.png"); plt.close(fig)


def tracer_notre(X, y, resume4: pd.DataFrame, df56: pd.DataFrame, dossier):
    _style()
    dossier.mkdir(parents=True, exist_ok=True)
    # Étape 1 : six mesures qui séparent le mieux les classes
    Z = (X - X.mean()) / X.std()
    sd = np.sqrt((X[y == 0].var() + X[y == 1].var()) / 2)
    d = ((X[y == 1].mean() - X[y == 0].mean()) / sd).abs().sort_values(ascending=False)
    cols = list(d.index[:6])
    from .donnees import libelle
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for j, c in enumerate(cols):
        for cl, col, dx in ((0, "#0b8a6e", -0.17), (1, "#e0356f", 0.17)):
            b = ax.boxplot(Z[c][y == cl], positions=[j + dx], widths=0.28, patch_artist=True,
                           showfliers=False, medianprops=dict(color="white", lw=1.5))
            for p in b["boxes"]:
                p.set(facecolor=col, edgecolor=col)
            for w in b["whiskers"] + b["caps"]:
                w.set(color=col)
    ax.set_xticks(range(6), [libelle(c).replace(" (", "\n(") for c in cols], fontsize=7)
    ax.set_ylabel("Valeur standardisée")
    haut = ax.get_ylim()[1]
    ax.set_ylim(top=haut + 0.9)
    ax.text(4.55, haut + 0.5, "■ bénin", color="#0b8a6e", fontsize=8, ha="right")
    ax.text(5.45, haut + 0.5, "■ malin", color="#e0356f", fontsize=8, ha="right")
    ax.set_title("Étape 1 : les 6 mesures qui séparent le mieux bénin et malin")
    fig.savefig(dossier / "fig_etape1_exploration.png"); plt.close(fig)

    # Étape 4 : Taguchi (S/N) et validation croisée
    n = resume4.index.values
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.7))
    axs[0].plot(n, resume4.sn_taguchi, "o-", color=NOUS, ms=4)
    i = resume4.sn_taguchi.idxmax()
    axs[0].plot([i], [resume4.sn_taguchi.max()], "o", ms=9, mfc="none", mec=ART)
    axs[0].set_xlabel("Neurones cachés"); axs[0].set_ylabel("Rapport S/N (dB)")
    axs[0].set_title(f"Taguchi : maximum à {i} neurones")
    se = resume4.cv_et / np.sqrt(30)
    axs[1].errorbar(n, 100 * resume4.cv_moy, yerr=100 * se, fmt="o-", color=NOUS, ms=4, lw=1)
    j = resume4.cv_moy.idxmax()
    axs[1].plot([j], [100 * resume4.cv_moy.max()], "o", ms=9, mfc="none", mec=ART)
    axs[1].set_xlabel("Neurones cachés"); axs[1].set_ylabel("Exactitude CV 5 plis (%)")
    axs[1].set_title(f"Validation croisée : maximum à {j}")
    for ax, l in zip(axs, "ab"):
        ax.set_xticks(n[::2]); ax.text(-0.22, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10)
    fig.tight_layout(); fig.savefig(dossier / "fig_etape4_neurones.png"); plt.close(fig)

    # Étapes 5-6 : comparaison des modèles (exactitude et rappel des cancers)
    ordre = list(df56.groupby("modele", sort=False).exactitude.mean().sort_values().index)
    fig, axs = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, m, tit in ((axs[0], "exactitude", "Exactitude (%)"), (axs[1], "rappel", "Rappel des cancers (%)")):
        for k, nom in enumerate(ordre):
            v = df56.loc[df56.modele == nom, m].values
            c = ART if "IANN" in nom or "ANN" in nom else NOUS
            ax.scatter(v, k + rng.uniform(-0.18, 0.18, len(v)), s=7, color=c, alpha=0.45, lw=0)
            ax.plot([np.mean(v)] * 2, [k - 0.3, k + 0.3], color=c, lw=2.2)
        ax.set_xlabel(tit)
    axs[0].set_yticks(range(len(ordre)), [o.replace(" (article, échelle sur l'entraînement)", " (échelle entr.)") for o in ordre], fontsize=7)
    axs[0].set_title("Étapes 5-6 : 170 cas de test, 30 essais (trait = moyenne)")
    fig.tight_layout(); fig.savefig(dossier / "fig_etape6_comparaison.png"); plt.close(fig)
