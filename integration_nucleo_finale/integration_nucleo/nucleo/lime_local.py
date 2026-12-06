"""Réimplémentation de `lime.lime_tabular.LimeTabularExplainer` (réglages par défaut).

Utilisée seulement si la bibliothèque officielle `lime` (Ribeiro et al., 2016)
n'est pas installée. Elle suit le code de lime 0.2.0.1, étape par étape :

1. discrétisation par quartiles (QuartileDiscretizer) sur les données d'entraînement ;
2. 5 000 voisins : pour chaque variable, un quartile tiré selon sa fréquence
   d'entraînement, puis une valeur tirée dans ce quartile (loi normale tronquée) ;
3. représentation binaire : 1 si le voisin tombe dans le même quartile que le cas ;
4. noyau exponentiel de largeur 0,75·√30 sur la distance euclidienne binaire ;
5. sélection des 10 variables de plus fort coefficient (Ridge alpha = 0,01, « auto ») ;
6. modèle local : Ridge (alpha = 1) pondéré ; ses coefficients sont l'explication.

Le test tests/test_explications.py compare cette version à la bibliothèque
officielle quand celle-ci est installée.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import scipy.stats
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances


class DiscretiseurQuartiles:
    def __init__(self, data, noms, random_state):
        self.random_state = random_state
        self.noms = {}
        self.qts, self.means, self.stds, self.mins, self.maxs = {}, {}, {}, {}, {}
        for f in range(data.shape[1]):
            qts = np.array(np.percentile(data[:, f], [25, 50, 75]))
            bornes = np.min(data[:, f]), np.max(data[:, f])
            nom = noms[f]
            n_bins = len(qts)
            libs = ["%s <= %.2f" % (nom, qts[0])]
            for i in range(n_bins - 1):
                libs.append("%.2f < %s <= %.2f" % (qts[i], nom, qts[i + 1]))
            libs.append("%s > %.2f" % (nom, qts[n_bins - 1]))
            self.noms[f] = libs
            self.qts[f] = qts
            disc = np.searchsorted(qts, data[:, f])
            self.means[f], self.stds[f] = [], []
            for x in range(n_bins + 1):
                sel = data[disc == x, f]
                self.means[f].append(0 if len(sel) == 0 else np.mean(sel))
                self.stds[f].append((0 if len(sel) == 0 else np.std(sel)) + 1e-11)
            self.mins[f] = [bornes[0]] + qts.tolist()
            self.maxs[f] = qts.tolist() + [bornes[1]]

    def discretiser(self, data):
        ret = np.array(data, dtype=float, copy=True)
        if ret.ndim == 1:
            for f, q in self.qts.items():
                ret[f] = int(np.searchsorted(q, ret[f]))
        else:
            for f, q in self.qts.items():
                ret[:, f] = np.searchsorted(q, ret[:, f]).astype(int)
        return ret

    def _valeurs(self, f, values):
        mins = np.array(self.mins[f])[values]
        maxs = np.array(self.maxs[f])[values]
        means = np.array(self.means[f])[values]
        stds = np.array(self.stds[f])[values]
        minz = (mins - means) / stds
        maxz = (maxs - means) / stds
        diff = minz != maxz
        ret = minz
        ret[np.where(diff)] = scipy.stats.truncnorm.rvs(
            minz[diff], maxz[diff], loc=means[diff], scale=stds[diff],
            random_state=self.random_state)
        return ret

    def dediscretiser(self, data):
        ret = data.copy()
        for f in self.means:
            ret[:, f] = self._valeurs(f, ret[:, f].astype(int))
        return ret


class ExplicateurLIME:
    """Mêmes réglages par défaut que LimeTabularExplainer(mode='classification')."""

    def __init__(self, training_data, feature_names, class_names=None,
                 kernel_width=None, random_state=None):
        training_data = np.asarray(training_data, dtype=float)
        self.random_state = np.random.RandomState(random_state) \
            if not isinstance(random_state, np.random.RandomState) else random_state
        self.noms = list(feature_names)
        self.class_names = class_names
        d = training_data.shape[1]
        self.kernel_width = kernel_width if kernel_width is not None else np.sqrt(d) * 0.75
        self.disc = DiscretiseurQuartiles(training_data, self.noms, self.random_state)
        disc_data = self.disc.discretiser(training_data)
        self.valeurs, self.frequences = {}, {}
        for f in range(d):
            compte = Counter(disc_data[:, f])
            v, fr = map(list, zip(*(sorted(compte.items()))))
            self.valeurs[f] = v
            self.frequences[f] = np.array(fr) / float(sum(fr))

    def _noyau(self, d):
        return np.sqrt(np.exp(-(d ** 2) / self.kernel_width ** 2))

    def _voisinage(self, x, n):
        d = len(x)
        data = np.zeros((n, d))
        premiere = self.disc.discretiser(x)
        data[0] = x.copy()
        inverse = data.copy()
        for c in range(d):
            inv_col = self.random_state.choice(self.valeurs[c], size=n, replace=True,
                                               p=self.frequences[c])
            bin_col = (inv_col == premiere[c]).astype(int)
            bin_col[0] = 1
            inv_col[0] = data[0, c]
            data[:, c] = bin_col
            inverse[:, c] = inv_col
        inverse[1:] = self.disc.dediscretiser(inverse[1:])
        inverse[0] = x
        return data, inverse

    def explain_instance(self, data_row, classifier_fn, labels=(1,), num_features=10,
                         num_samples=5000):
        x = np.asarray(data_row, dtype=float)
        data, inverse = self._voisinage(x, num_samples)
        distances = pairwise_distances(data, data[0].reshape(1, -1), metric="euclidean").ravel()
        yss = classifier_fn(inverse)
        poids = self._noyau(distances)
        disc_x = self.disc.discretiser(x).astype(int)
        res = {}
        for label in labels:
            cible = yss[:, label]
            # sélection « auto » : num_features > 6 -> highest_weights
            if num_features <= 6:
                raise NotImplementedError("forward_selection non reproduite (non utilisée ici)")
            clf = Ridge(alpha=0.01, fit_intercept=True, random_state=self.random_state)
            clf.fit(data, cible, sample_weight=poids)
            ponderes = clf.coef_ * data[0]
            ordre = sorted(zip(range(data.shape[1]), ponderes), key=lambda t: np.abs(t[1]), reverse=True)
            utilises = np.array([i for i, _ in ordre[:num_features]])
            modele = Ridge(alpha=1, fit_intercept=True, random_state=self.random_state)
            modele.fit(data[:, utilises], cible, sample_weight=poids)
            score = modele.score(data[:, utilises], cible, sample_weight=poids)
            local = modele.predict(data[0, utilises].reshape(1, -1))
            coefs = sorted(zip(utilises, modele.coef_), key=lambda t: np.abs(t[1]), reverse=True)
            res[label] = {
                "intercept": float(modele.intercept_),
                "liste": [(self.disc.noms[int(i)][disc_x[int(i)]], float(w), int(i)) for i, w in coefs],
                "score": float(score),
                "prediction_locale": float(local[0]),
                "prediction_modele": float(yss[0, label]),
            }
        return res
