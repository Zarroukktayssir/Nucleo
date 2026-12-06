"""Chargement du modèle servi (essai n° 1) et prédiction."""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .patternnet import PatternNet

RACINE = Path(__file__).resolve().parent.parent
CHEMIN_DEFAUT = RACINE / "modele" / "iann_essai1.json"


class ModeleIndisponible(RuntimeError):
    pass


class ModeleServi:
    """Le réseau reproduit et ce qu'il faut pour l'expliquer. Lecture seule."""

    def __init__(self, paquet: dict):
        if paquet.get("format") != "nucleo-iann-1":
            raise ModeleIndisponible("Format de modèle inconnu.")
        self.paquet = paquet
        self.net = PatternNet.depuis_etat(paquet["reseau"])
        self.colonnes: list[str] = paquet["colonnes"]
        self.libelles: list[str] = paquet["libelles"]
        self.X_ref = np.array(paquet["donnees_entrainement"]["X"])
        self.y_ref = np.array(paquet["donnees_entrainement"]["y"])
        self.pmin = np.array(paquet["plages"]["min"])
        self.pmax = np.array(paquet["plages"]["max"])
        # Empreinte des poids : permet de vérifier qu'une explication ne les modifie pas
        self.empreinte = self._empreinte()

    def _empreinte(self) -> str:
        import hashlib
        h = hashlib.sha256()
        for a in (self.net.W1, self.net.b1, self.net.W2, self.net.b2):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    # --- entrées ------------------------------------------------------------
    def vecteur(self, valeurs) -> np.ndarray:
        """Accepte un dict {colonne: valeur} (les 30) ou une liste de 30 nombres."""
        if isinstance(valeurs, dict):
            manquantes = [c for c in self.colonnes if c not in valeurs]
            if manquantes:
                raise ValueError(f"Valeurs manquantes : {', '.join(manquantes[:5])}"
                                 + (" ..." if len(manquantes) > 5 else ""))
            x = [valeurs[c] for c in self.colonnes]
        else:
            x = list(valeurs)
            if len(x) != len(self.colonnes):
                raise ValueError(f"{len(self.colonnes)} valeurs attendues, {len(x)} reçues.")
        try:
            x = np.array([float(v) for v in x])
        except (TypeError, ValueError):
            raise ValueError("Toutes les valeurs doivent être des nombres.")
        if not np.all(np.isfinite(x)):
            raise ValueError("Valeur non finie.")
        if np.any(x < 0):
            raise ValueError("Les mesures WDBC sont toutes positives ou nulles.")
        return x

    def hors_plage(self, x: np.ndarray) -> list[dict]:
        out = []
        for i, c in enumerate(self.colonnes):
            if x[i] < self.pmin[i] or x[i] > self.pmax[i]:
                out.append({"colonne": c, "libelle": self.libelles[i], "valeur": float(x[i]),
                            "min": float(self.pmin[i]), "max": float(self.pmax[i])})
        return out

    # --- prédiction ------------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        return self.net.predict_proba(X)

    def predire(self, valeurs) -> dict:
        x = self.vecteur(valeurs)
        p = self.predict_proba(x[None, :])[0]
        classe = int(p.argmax())                      # vec2ind, comme MATLAB
        return {
            "classe": classe,
            "libelle": self.paquet["classes"][classe],
            "proba_normal": float(p[0]),
            "proba_cancereux": float(p[1]),
            "hors_plage": self.hors_plage(x),
        }

    def info(self) -> dict:
        p = self.paquet
        r = p["reseau"]
        return {
            "description": p["description"],
            "date": p["date"],
            "architecture": {"entrees": len(self.colonnes), "neurones_caches": r["neurones"],
                             "sorties": 2, "activation_cachee": "tansig",
                             "activation_sortie": "softmax",
                             "nb_poids": int(np.size(r["W1"]) + np.size(r["b1"]) + np.size(r["W2"]) + np.size(r["b2"]))},
            "entrainement": {k: v for k, v in p["entrainement"].items() if k != "historique"},
            "historique": p["entrainement"]["historique"],
            "indicateurs_essai1": p["indicateurs_essai1"],
            "resume_30_essais": p["resume_30_essais"],
            "colonnes": self.colonnes,
            "libelles": self.libelles,
            "plages": p["plages"],
            "versions": p["versions"],
            "empreinte_poids": self.empreinte,
        }


@lru_cache(maxsize=2)
def charger(chemin: str | None = None) -> ModeleServi:
    chemin = Path(chemin or os.environ.get("NUCLEO_MODELE") or CHEMIN_DEFAUT)
    if not chemin.exists():
        raise ModeleIndisponible(
            f"Modèle introuvable ({chemin.name}). Lancez d'abord : python -m nucleo.reproduction")
    return ModeleServi(json.loads(chemin.read_text(encoding="utf-8")))
