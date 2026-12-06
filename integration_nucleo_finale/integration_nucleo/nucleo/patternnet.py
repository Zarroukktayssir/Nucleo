"""Réimplémentation en numpy du réseau `patternnet` de MATLAB R2017b.

C'est le modèle de l'article (Rahman et al., 2021, PeerJ Comput. Sci. 7:e344) :
« Neural Network Pattern Recognition Tool » de MATLAB, 15 neurones cachés.
Chaque réglage reprend la valeur par défaut de MATLAB, sauf le nombre de
neurones, fixé par l'article. Voir docs/SPECIFICATION_REPRODUCTION.md.

    entrées (30) -> mapminmax [-1, 1] -> 15 x tansig -> 2 x softmax
    coût : entropie croisée ; entraînement : trainscg (Møller, 1993)
    arrêt : 6 échecs de validation (max_fail), 1000 époques, min_grad 1e-6

Convention : une ligne = un cas (MATLAB met les cas en colonnes).
Classe 0 = « normal » (bénin), classe 1 = « cancéreux » (malin).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------
# Prétraitement : removeconstantrows + mapminmax (réglages par défaut)
# --------------------------------------------------------------------------
@dataclass
class MapMinMax:
    """`mapminmax` de MATLAB : chaque variable est ramenée sur [ymin, ymax]."""

    ymin: float = -1.0
    ymax: float = 1.0
    xmin: np.ndarray | None = None
    xmax: np.ndarray | None = None
    garder: np.ndarray | None = None  # colonnes non constantes (removeconstantrows)

    def fit(self, X: np.ndarray) -> "MapMinMax":
        X = np.asarray(X, dtype=float)
        self.xmin = X.min(axis=0)
        self.xmax = X.max(axis=0)
        self.garder = self.xmax > self.xmin
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        g = self.garder
        etendue = self.xmax[g] - self.xmin[g]
        return (self.ymax - self.ymin) * (X[:, g] - self.xmin[g]) / etendue + self.ymin


# --------------------------------------------------------------------------
# Fonctions de transfert et coût
# --------------------------------------------------------------------------
def tansig(n: np.ndarray) -> np.ndarray:
    """tansig(n) = 2 / (1 + exp(-2n)) - 1, identique à tanh(n)."""
    return np.tanh(n)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def entropie_croisee(Y: np.ndarray, T: np.ndarray) -> float:
    """`crossentropy` de MATLAB : moyenne de -t·log(y) sur tous les éléments."""
    return float(-(T * np.log(np.clip(Y, 1e-300, None))).sum() / T.size)


def one_hot(y: np.ndarray, k: int = 2) -> np.ndarray:
    T = np.zeros((len(y), k))
    T[np.arange(len(y)), np.asarray(y, dtype=int)] = 1.0
    return T


# --------------------------------------------------------------------------
# Initialisation : initnw (Nguyen-Widrow) pour tansig, rands pour softmax
# --------------------------------------------------------------------------
def _rands(rng: np.random.Generator, *shape) -> np.ndarray:
    """`rands` : uniforme sur [-1, 1]."""
    return rng.uniform(-1.0, 1.0, size=shape)


def init_nguyen_widrow(rng: np.random.Generator, s: int, r: int,
                       plage_active=(-2.0, 2.0)) -> tuple[np.ndarray, np.ndarray]:
    """Calcul `calcnw` de MATLAB pour s neurones et r entrées dans [-1, 1].

    plage_active : plage d'entrée utile de la fonction de transfert
    (tansig : [-2, 2]).
    """
    w_mag = 0.7 * s ** (1.0 / r)
    w_dir = _rands(rng, s, r)
    w_dir = w_dir / np.sqrt((w_dir ** 2).sum(axis=1, keepdims=True))  # randnr
    w = w_mag * w_dir
    if s == 1:
        b = np.zeros(1)
    else:
        b = w_mag * np.linspace(-1.0, 1.0, s) * np.sign(w[:, 0])
    # Conversion des entrées nettes [-1, 1] vers la plage active
    x = 0.5 * (plage_active[1] - plage_active[0])
    y = 0.5 * (plage_active[1] + plage_active[0])
    w = x * w
    b = x * b + y
    # Les entrées sont déjà dans [-1, 1] (mapminmax) : pas d'autre conversion.
    return w, b


# --------------------------------------------------------------------------
# Le réseau
# --------------------------------------------------------------------------
@dataclass
class Historique:
    epoques: list[int] = field(default_factory=list)
    perf_train: list[float] = field(default_factory=list)
    perf_val: list[float] = field(default_factory=list)
    perf_test: list[float] = field(default_factory=list)
    gradient: list[float] = field(default_factory=list)
    echecs_val: list[int] = field(default_factory=list)
    meilleure_epoque: int = 0
    arret: str = ""


class PatternNet:
    """Réseau `patternnet(15)` entraîné par `trainscg`, réglages MATLAB par défaut."""

    # Réglages par défaut de trainscg (MATLAB R2017b)
    EPOQUES = 1000
    MIN_GRAD = 1e-6
    MAX_FAIL = 6
    SIGMA = 5.0e-5
    LAMBDA = 5.0e-7
    BUT = 0.0

    def __init__(self, neurones: int = 15, graine: int | None = None):
        self.neurones = neurones
        self.graine = graine
        self.echelle = MapMinMax()
        self.W1 = self.b1 = self.W2 = self.b2 = None
        self.historique = Historique()

    # ---- paramètres <-> vecteur (getwb / setwb) ---------------------------
    def _vers_vecteur(self) -> np.ndarray:
        return np.concatenate([self.b1, self.W1.ravel(), self.b2, self.W2.ravel()])

    def _depuis_vecteur(self, v: np.ndarray, r: int):
        s, k = self.neurones, 2
        i = 0
        b1 = v[i:i + s]; i += s
        W1 = v[i:i + s * r].reshape(s, r); i += s * r
        b2 = v[i:i + k]; i += k
        W2 = v[i:i + k * s].reshape(k, s)
        return W1, b1, W2, b2

    # ---- calculs ----------------------------------------------------------
    @staticmethod
    def _propager(Xs, W1, b1, W2, b2):
        A1 = tansig(Xs @ W1.T + b1)
        Y = softmax(A1 @ W2.T + b2)
        return A1, Y

    def _perf_grad(self, v, Xs, T):
        """Entropie croisée et son gradient par rapport au vecteur des poids."""
        W1, b1, W2, b2 = self._depuis_vecteur(v, Xs.shape[1])
        A1, Y = self._propager(Xs, W1, b1, W2, b2)
        perf = entropie_croisee(Y, T)
        dZ = (Y - T) / T.size                 # softmax + entropie croisée
        gW2 = dZ.T @ A1
        gb2 = dZ.sum(axis=0)
        dN1 = (dZ @ W2) * (1.0 - A1 ** 2)     # dérivée de tansig
        gW1 = dN1.T @ Xs
        gb1 = dN1.sum(axis=0)
        g = np.concatenate([gb1, gW1.ravel(), gb2, gW2.ravel()])
        return perf, g

    def _perf(self, v, Xs, T):
        W1, b1, W2, b2 = self._depuis_vecteur(v, Xs.shape[1])
        _, Y = self._propager(Xs, W1, b1, W2, b2)
        return entropie_croisee(Y, T)

    # ---- entraînement -----------------------------------------------------
    def fit(self, X, y, idx_train, idx_val, idx_test=None, X_echelle=None):
        """Entraîne comme `train(net, X, T)` après `dividerand`.

        X, y      : toutes les données passées à `train` (ex. les 399 cas).
        idx_*     : indices des ensembles d'entraînement, validation, test interne.
        X_echelle : données servant à régler mapminmax ; par défaut X entier,
                    comme MATLAB (réglage avant la division).
        """
        rng = np.random.default_rng(self.graine)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.echelle.fit(X if X_echelle is None else X_echelle)
        Xs = self.echelle.transform(X)
        T = one_hot(y)
        r = Xs.shape[1]

        W1, b1 = init_nguyen_widrow(rng, self.neurones, r)
        W2 = _rands(rng, 2, self.neurones)   # softmax : plage active infinie -> rands
        b2 = _rands(rng, 2)
        self.W1, self.b1, self.W2, self.b2 = W1, b1, W2, b2

        Xtr, Ttr = Xs[idx_train], T[idx_train]
        Xva, Tva = Xs[idx_val], T[idx_val]
        a_test = idx_test is not None and len(idx_test) > 0
        if a_test:
            Xte, Tte = Xs[idx_test], T[idx_test]

        v = self._vers_vecteur()
        n_x = len(v)
        perf, gX = self._perf_grad(v, Xtr, Ttr)
        vperf = self._perf(v, Xva, Tva)
        meilleur_v, meilleure_vperf, meilleure_ep = v.copy(), vperf, 0
        echecs = 0

        h = Historique()

        def noter(ep):
            h.epoques.append(ep)
            h.perf_train.append(perf)
            h.perf_val.append(vperf)
            h.perf_test.append(self._perf(v, Xte, Tte) if a_test else float("nan"))
            h.gradient.append(float(np.sqrt(gX @ gX)))
            h.echecs_val.append(echecs)

        # Initialisation de trainscg
        dX = -gX
        nrm2 = dX @ dX
        norme = np.sqrt(nrm2)
        succes = True
        lambdab = 0.0
        lambdak = self.LAMBDA
        deltak = 0.0

        ep = 0
        while True:
            noter(ep)
            gradient = np.sqrt(gX @ gX)
            if perf <= self.BUT:
                h.arret = "Objectif de performance atteint"; break
            if gradient <= self.MIN_GRAD:
                h.arret = "Gradient minimum atteint"; break
            if echecs >= self.MAX_FAIL:
                h.arret = "6 échecs de validation (arrêt anticipé)"; break
            if ep == self.EPOQUES:
                h.arret = "Nombre maximal d'époques atteint"; break
            ep += 1

            # Information du second ordre si le pas précédent a réussi
            if succes:
                sigmak = self.SIGMA / norme
                _, g_tmp = self._perf_grad(v + sigmak * dX, Xtr, Ttr)
                sk = (g_tmp - gX) / sigmak
                deltak = dX @ sk
            # Mise à l'échelle de deltak
            deltak = deltak + (lambdak - lambdab) * nrm2
            # Rendre la hessienne définie positive si besoin
            if deltak <= 0:
                lambdab = 2.0 * (lambdak - deltak / nrm2)
                deltak = -deltak + lambdak * nrm2
                lambdak = lambdab
            # Taille du pas
            muk = -dX @ gX
            alphak = muk / deltak
            # Paramètre de comparaison
            v_tmp = v + alphak * dX
            perf_tmp = self._perf(v_tmp, Xtr, Ttr)
            difk = 2.0 * deltak * (perf - perf_tmp) / (muk ** 2)

            if difk >= 0:
                g_ancien = gX
                v = v_tmp
                perf, gX = self._perf_grad(v, Xtr, Ttr)
                lambdab = 0.0
                succes = True
                # Redémarrage toutes les n_x itérations
                if ep % n_x == 0:
                    dX = -gX
                else:
                    betak = (gX @ gX - gX @ g_ancien) / muk
                    dX = -gX + betak * dX
                nrm2 = dX @ dX
                norme = np.sqrt(nrm2)
                if difk >= 0.75:
                    lambdak = 0.25 * lambdak
            else:
                lambdab = lambdak
                succes = False
            if difk < 0.25:
                lambdak = lambdak + deltak * (1.0 - difk) / nrm2

            # Suivi de la validation (arrêt anticipé)
            vperf = self._perf(v, Xva, Tva)
            if vperf < meilleure_vperf:
                meilleure_vperf, meilleur_v, meilleure_ep = vperf, v.copy(), ep
                echecs = 0
            elif vperf > meilleure_vperf:
                echecs += 1

        h.meilleure_epoque = meilleure_ep
        self.historique = h
        # MATLAB rend le réseau de la meilleure époque de validation
        self.W1, self.b1, self.W2, self.b2 = self._depuis_vecteur(meilleur_v, r)
        return self

    # ---- prédiction -------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        Xs = self.echelle.transform(np.atleast_2d(np.asarray(X, dtype=float)))
        _, Y = self._propager(Xs, self.W1, self.b1, self.W2, self.b2)
        return Y

    def predict(self, X) -> np.ndarray:
        """Classe de la sortie maximale (vec2ind), comme MATLAB."""
        return self.predict_proba(X).argmax(axis=1)

    # ---- sauvegarde (numpy pur, indépendant des versions de scikit-learn) --
    def etat(self) -> dict:
        return {
            "neurones": self.neurones,
            "xmin": self.echelle.xmin.tolist(),
            "xmax": self.echelle.xmax.tolist(),
            "garder": self.echelle.garder.tolist(),
            "W1": self.W1.tolist(), "b1": self.b1.tolist(),
            "W2": self.W2.tolist(), "b2": self.b2.tolist(),
        }

    @classmethod
    def depuis_etat(cls, e: dict) -> "PatternNet":
        net = cls(neurones=e["neurones"])
        net.echelle.xmin = np.array(e["xmin"])
        net.echelle.xmax = np.array(e["xmax"])
        net.echelle.garder = np.array(e["garder"], dtype=bool)
        net.W1, net.b1 = np.array(e["W1"]), np.array(e["b1"])
        net.W2, net.b2 = np.array(e["W2"]), np.array(e["b2"])
        return net


# --------------------------------------------------------------------------
# Découpages
# --------------------------------------------------------------------------
def dividerand(q: int, rng: np.random.Generator, ratios=(0.70, 0.15, 0.15)):
    """`dividerand` de MATLAB : permutation aléatoire, puis découpe.

    Effectifs : test = round(q·ratio_test), validation = round(q·ratio_val),
    entraînement = le reste. Pour q = 399 : 279 / 60 / 60.
    """
    tr, va, te = ratios
    total = tr + va + te
    n_val = int(round(q * va / total))
    n_test = int(round(q * te / total))
    n_train = q - n_val - n_test
    perm = rng.permutation(q)
    return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]


def mise_de_cote(n: int, n_test: int, rng: np.random.Generator):
    """Division aléatoire (non stratifiée) en n - n_test cas et n_test cas."""
    perm = rng.permutation(n)
    return perm[n_test:], perm[:n_test]
