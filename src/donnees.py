"""Chargement, nettoyage et prétraitement d'UNSW-NB15."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RACINE = Path(__file__).resolve().parents[1]
CATEGORIELLES = ["proto", "service", "state"]
CIBLES = ["id", "label", "attack_cat"]
# Artefacts du banc d'essai : valeurs de TTL liées aux machines génératrices, pas aux attaques.
TTL = ["sttl", "dttl", "ct_state_ttl"]
# Numéros de séquence TCP initiaux : aléatoires par conception.
ALEATOIRES = ["stcpb", "dtcpb"]

# Familles utilisables pour régler les modèles ; les six autres sont les « zero-day ».
FAMILLES_DEV = ["DoS", "Exploits", "Reconnaissance"]
FAMILLES_ZERO_DAY = ["Analysis", "Backdoor", "Fuzzers", "Generic", "Shellcode", "Worms"]


def charger(dossier=RACINE / "data"):
    """Renvoie (train, test) officiels.

    Selon la source de téléchargement, les noms des deux CSV sont inversés. On se fie
    donc à la taille : le train officiel a 175 341 lignes, le test 82 332.
    """
    a = pd.read_csv(Path(dossier) / "UNSW_NB15_training-set.csv")
    b = pd.read_csv(Path(dossier) / "UNSW_NB15_testing-set.csv")
    train, test = (a, b) if len(a) > len(b) else (b, a)
    assert (len(train), len(test)) == (175_341, 82_332), "Fichiers inattendus"
    return train, test


def nettoyer(train, test):
    """Retire les doublons, puis du test toute ligne déjà présente dans le train.

    La comparaison ignore les colonnes non utilisées par les modèles, sinon deux flux
    identiques à un numéro de séquence près passeraient pour différents.
    """
    cles = [c for c in train.columns if c not in CIBLES + TTL + ALEATOIRES]
    train_net = train.drop_duplicates(cles + ["label"]).reset_index(drop=True)
    test_net = test.drop_duplicates(cles + ["label"])
    vus = pd.MultiIndex.from_frame(train_net[cles])
    test_net = test_net[~pd.MultiIndex.from_frame(test_net[cles]).isin(vus)]
    return train_net, test_net.reset_index(drop=True)


def selectionner(normal, garder_ttl=False, seuil_corr=0.95, seuil_dominance=0.995):
    """Sélection non supervisée, calculée uniquement sur du trafic normal.

    Renvoie (variables numériques gardées, journal des variables écartées).
    """
    ecartees = {c: "aléatoire par conception" for c in ALEATOIRES}
    if not garder_ttl:
        ecartees.update({c: "artefact du banc d'essai (TTL)" for c in TTL})
    candidates = [c for c in normal.columns if c not in CIBLES + CATEGORIELLES + list(ecartees)]
    for c in candidates:
        if normal[c].value_counts(normalize=True).iloc[0] > seuil_dominance:
            ecartees[c] = f"quasi constante (> {seuil_dominance:.1%} d'une même valeur)"
    candidates = [c for c in candidates if c not in ecartees]
    corr = normal[candidates].corr(method="spearman").abs()
    gardees = []
    for c in candidates:
        proche = next((g for g in gardees if corr.loc[c, g] > seuil_corr), None)
        if proche:
            ecartees[c] = f"redondante avec {proche} (|rho| = {corr.loc[c, proche]:.2f})"
        else:
            gardees.append(c)
    return gardees, ecartees


def pretraitement(numeriques):
    """log1p + standardisation ; one-hot où toute modalité rare ou inconnue tombe dans « rare »."""
    return ColumnTransformer([
        ("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("std", StandardScaler())]), numeriques),
        ("cat", OneHotEncoder(min_frequency=0.005, handle_unknown="infrequent_if_exist",
                              sparse_output=False), CATEGORIELLES),
    ])
