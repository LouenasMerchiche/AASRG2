"""Seuils et métriques orientées sécurité."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score


def seuil_pour_fpr(scores_normaux, fpr):
    """Seuil laissant passer une fraction `fpr` du trafic normal de calibration."""
    return np.quantile(scores_normaux, 1 - fpr)


def metriques(y, scores, seuil):
    pred = scores > seuil
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return dict(precision=p, rappel=r, f1=f1, fpr=pred[y == 0].mean(),
                pr_auc=average_precision_score(y, scores), roc_auc=roc_auc_score(y, scores))


def precision_a_prevalence(rappel, fpr, prevalence):
    """Précision attendue (Bayes) si les attaques ne sont que `prevalence` du trafic."""
    vp, fp = rappel * prevalence, fpr * (1 - prevalence)
    return vp / (vp + fp) if vp + fp else np.nan
