"""Jeu de données WDBC (Wisconsin Diagnostic Breast Cancer, UCI).

569 cas, 30 caractéristiques (10 mesures du noyau x moyenne, erreur standard,
pire valeur). Comme dans l'article : classe 0 = « normal » (bénin, 357 cas),
classe 1 = « cancéreux » (malin, 212 cas).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MESURES = {
    "radius": "rayon", "texture": "texture", "perimeter": "perimetre", "area": "aire",
    "smoothness": "lissage", "compactness": "compacite", "concavity": "concavite",
    "concave points": "points_concaves", "symmetry": "symetrie",
    "fractal dimension": "dimension_fractale",
}
LIBELLES = {
    "rayon": "Rayon", "texture": "Texture", "perimetre": "Périmètre", "aire": "Aire",
    "lissage": "Lissage", "compacite": "Compacité", "concavite": "Concavité",
    "points_concaves": "Points concaves", "symetrie": "Symétrie",
    "dimension_fractale": "Dimension fractale",
}
LIBELLES_STAT = {"moy": "moyenne", "es": "erreur standard", "pire": "pire valeur"}
CLASSES = ["normal (bénin)", "cancéreux (malin)"]


def colonnes_wdbc() -> list[str]:
    """Les 30 colonnes dans l'ordre du fichier UCI : 10 moyennes, 10 e.s., 10 pires."""
    return [f"{m}_{s}" for s in ("moy", "es", "pire") for m in MESURES.values()]


def libelle(colonne: str) -> str:
    """'aire_pire' -> 'Aire (pire valeur)'."""
    mesure, stat = colonne.rsplit("_", 1)
    return f"{LIBELLES[mesure]} ({LIBELLES_STAT[stat]})"


def _nom_francais(nom_anglais: str) -> str:
    nom = nom_anglais.strip()
    if nom.endswith(" error"):
        stat, mesure = "es", nom[: -len(" error")]
    elif nom.startswith("mean "):
        stat, mesure = "moy", nom[len("mean "):]
    elif nom.startswith("worst "):
        stat, mesure = "pire", nom[len("worst "):]
    else:
        raise ValueError(f"Nom de colonne inattendu : {nom_anglais}")
    return f"{MESURES[mesure]}_{stat}"


def charger_wdbc(csv: str | Path | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Renvoie (X, y) : X = 569 x 30 (noms français), y = 0 normal / 1 cancéreux.

    csv : fichier UCI « wdbc.data » (sans en-tête : id, diagnostic, 30 valeurs).
          Sans fichier, on prend la copie de scikit-learn, identique au fichier UCI.
    """
    if csv is not None:
        df = pd.read_csv(csv, header=None)
        y = (df[1].astype(str).str.strip().str.upper() == "M").astype(int).to_numpy()
        X = df.iloc[:, 2:].astype(float)            # l'identifiant (colonne 0) est retiré
        X.columns = colonnes_wdbc()
    else:
        from sklearn.datasets import load_breast_cancer
        brut = load_breast_cancer()
        X = pd.DataFrame(brut.data, columns=[_nom_francais(c) for c in brut.feature_names])
        X = X[colonnes_wdbc()]
        y = (1 - brut.target).astype(int)           # scikit-learn : 1 = bénin -> on inverse
    if X.isna().any().any():
        raise ValueError("Le jeu contient des valeurs manquantes.")
    if X.shape != (569, 30):
        raise ValueError(f"WDBC doit faire 569 x 30, reçu {X.shape}.")
    if int(y.sum()) != 212:
        raise ValueError("WDBC doit compter 212 cas malins.")
    return X.reset_index(drop=True), np.asarray(y)
