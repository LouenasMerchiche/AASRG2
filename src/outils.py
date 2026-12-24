"""Fonctions communes : données, modèles, seuil et métriques."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import OneClassSVM

RACINE = Path(__file__).resolve().parents[1]
RESULTATS = RACINE / "resultats"

CIBLES = ["id", "label", "attack_cat"]
CATEGORIES = ["proto", "service", "state"]
TTL = ["sttl", "dttl", "ct_state_ttl"]
SEQUENCES = ["stcpb", "dtcpb"]  # numéros de séquence TCP, tirés au hasard

REGLAGE = ["DoS", "Exploits", "Reconnaissance"]  # attaques utilisées pour régler les modèles
ZERO_DAY = ["Analysis", "Backdoor", "Fuzzers", "Generic", "Shellcode", "Worms"]  # vues au test seulement


def charger():
    """Les noms des deux fichiers sont parfois inversés : le train est le plus grand."""
    a, b = (pd.read_csv(RACINE / "data" / f"UNSW_NB15_{n}-set.csv") for n in ("training", "testing"))
    return (a, b) if len(a) > len(b) else (b, a)


def nettoyer(train, test, quasi=False):
    """Enlève les doublons, puis les lignes du test déjà vues dans le train.

    Avec quasi=True, deux flux qui ne diffèrent que par les compteurs ct_* sont aussi des doublons."""
    cles = [c for c in train if c not in CIBLES + TTL + SEQUENCES and not (quasi and c.startswith("ct_"))]
    train, test = (d.drop_duplicates(cles + ["label"]) for d in (train, test))
    deja_vu = pd.MultiIndex.from_frame(test[cles]).isin(pd.MultiIndex.from_frame(train[cles]))
    return train.reset_index(drop=True), test[~deja_vu].reset_index(drop=True)


def choisir_variables(normal, avec_ttl=False):
    """Garde une seule variable par groupe corrélé à plus de 0,95. Ne regarde que le trafic normal."""
    exclues = CIBLES + CATEGORIES + SEQUENCES + ([] if avec_ttl else TTL)
    correlation = normal.drop(columns=exclues).corr(method="spearman").abs()
    gardees = []
    for c in correlation:
        if not (correlation.loc[c, gardees] > 0.95).any():
            gardees.append(c)
    return gardees


def pretraitement(variables):
    """Nombres : logarithme puis standardisation. Catégories : one-hot, les valeurs rares ensemble."""
    return ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), variables),
        ("cat", OneHotEncoder(min_frequency=0.005, handle_unknown="infrequent_if_exist", sparse_output=False), CATEGORIES)])


MODELES = {
    "Autoencodeur": lambda g, p: MLPRegressor(early_stopping=True, n_iter_no_change=5, max_iter=60, batch_size=256, random_state=g, **p),
    "LOF": lambda g, p: LocalOutlierFactor(novelty=True, n_jobs=-1, **p),
    "K-means": lambda g, p: KMeans(random_state=g, n_init=3, **p),
    "One-Class SVM": lambda g, p: OneClassSVM(**p),
    "Isolation Forest": lambda g, p: IsolationForest(random_state=g, n_jobs=-1, **p)}
LIMITE = {"One-Class SVM": 10_000, "LOF": 20_000}  # plus lents si on garde tous les flux


def apprendre(nom, params, X, graine, limite=None):
    limite = limite or LIMITE.get(nom, len(X))
    if len(X) > limite:
        X = X[np.random.default_rng(graine).choice(len(X), limite, replace=False)]
    modele = MODELES[nom](graine, params)
    return modele.fit(X, X) if nom == "Autoencodeur" else modele.fit(X)  # l'autoencodeur recopie son entrée


def score(modele, X):
    """Score d'anomalie : plus il est grand, plus le flux est suspect."""
    if isinstance(modele, MLPRegressor):
        return ((X - modele.predict(X)) ** 2).mean(axis=1)  # erreur de reconstruction
    if isinstance(modele, KMeans):
        return modele.transform(X).min(axis=1)  # distance au groupe le plus proche
    return -modele.score_samples(X)


def seuil(scores_normaux, fpr=0.01):
    """Seuil dépassé par une part `fpr` du trafic normal."""
    return np.quantile(scores_normaux, 1 - fpr)


def metriques(y, scores, limite):
    alerte = scores > limite
    precision, rappel = y[alerte].mean(), alerte[y == 1].mean()
    return dict(pr_auc=average_precision_score(y, scores), roc_auc=roc_auc_score(y, scores), precision=precision,
                rappel=rappel, f1=2 * precision * rappel / (precision + rappel), fpr=alerte[y == 0].mean())


def enregistrer(lignes, nom, groupe=None, stat="mean"):
    """Écrit un tableau dans resultats/. Avec `groupe`, fait la moyenne sur les graines."""
    d = pd.DataFrame(lignes)
    if groupe:
        d = d.groupby(groupe, sort=False).agg(stat).reset_index()
    d.to_csv(RESULTATS / nom, index=False)
    print(f"\n== {nom}\n{d.round(3).to_string(index=False)}", flush=True)
