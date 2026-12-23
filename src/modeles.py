"""Cinq détecteurs avec la même interface : fit(X) et score(X), score élevé = plus anormal."""
import warnings

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore", category=ConvergenceWarning)


class Detecteur:
    max_lignes = None  # plafond d'apprentissage pour les méthodes au coût quadratique

    def __init__(self, graine=0, **params):
        self.graine, self.params = graine, params

    def fit(self, X):
        if self.max_lignes and len(X) > self.max_lignes:
            X = X[np.random.default_rng(self.graine).choice(len(X), self.max_lignes, replace=False)]
        self._fit(X)
        return self


class ForetIsolation(Detecteur):
    def _fit(self, X):
        self.m = IsolationForest(random_state=self.graine, n_jobs=-1, **self.params).fit(X)

    def score(self, X):
        return -self.m.score_samples(X)


class SVMUneClasse(Detecteur):
    max_lignes = 10_000

    def _fit(self, X):
        self.m = OneClassSVM(kernel="rbf", **self.params).fit(X)

    def score(self, X):
        return -self.m.score_samples(X)


class LOF(Detecteur):
    max_lignes = 20_000

    def _fit(self, X):
        self.m = LocalOutlierFactor(novelty=True, n_jobs=-1, **self.params).fit(X)

    def score(self, X):
        return -self.m.score_samples(X)


class KMoyennes(Detecteur):
    def _fit(self, X):
        self.m = KMeans(random_state=self.graine, n_init=3, **self.params).fit(X)

    def score(self, X):
        return self.m.transform(X).min(axis=1)


class Autoencodeur(Detecteur):
    """Perceptron entraîné à reproduire son entrée ; score = erreur de reconstruction."""

    def _fit(self, X):
        self.m = MLPRegressor(activation="relu", early_stopping=True, n_iter_no_change=5,
                              max_iter=60, batch_size=256, random_state=self.graine,
                              **self.params).fit(X, X)

    def score(self, X):
        return ((X - self.m.predict(X)) ** 2).mean(axis=1)


class NormeNaive(Detecteur):
    """Référence sans apprentissage : distance du flux au centre du trafic normal."""

    def _fit(self, X):
        self.c = X.mean(axis=0)

    def score(self, X):
        return np.linalg.norm(X - self.c, axis=1)


MODELES = {
    "Isolation Forest": ForetIsolation,
    "One-Class SVM": SVMUneClasse,
    "LOF": LOF,
    "Autoencodeur": Autoencodeur,
    "K-means": KMoyennes,
    "Référence naïve": NormeNaive,
}

GRILLES = {
    "Isolation Forest": [dict(n_estimators=200, max_samples=n) for n in (256, 1024, 4096)],
    "One-Class SVM": [dict(nu=n, gamma=g) for n in (0.01, 0.05) for g in ("scale", 0.1)],
    "LOF": [dict(n_neighbors=k) for k in (10, 20, 50, 100)],
    "Autoencodeur": [dict(hidden_layer_sizes=h) for h in ((32, 8, 32), (64, 16, 64), (64, 32, 64), (128, 32, 128))],
    "K-means": [dict(n_clusters=k) for k in (8, 20, 50, 100, 200, 400)],
}
