"""Contrôles complémentaires. À lancer après experiences.py."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

from donnees import RACINE, charger, nettoyer, pretraitement, selectionner

R = RACINE / "resultats"


def main():
    # Rappel à taux de faux positifs OBSERVÉ égal (seuil lu sur le test : comparaison, pas exploitation)
    s = pd.read_csv(R / "scores_test.csv.gz")
    y = s.label.to_numpy()
    egal = pd.DataFrame([dict(modele=m, fpr=f, rappel=(s.loc[y == 1, m] > np.quantile(s.loc[y == 0, m], 1 - f)).mean())
                         for m in s.columns.drop(["label", "attack_cat"]) for f in (.01, .05, .10)])
    egal.to_csv(R / "rappel_fpr_egal.csv", index=False)
    print(egal.pivot(index="modele", columns="fpr", values="rappel").round(3))

    # Dérive : un classifieur sait-il distinguer le normal du train de celui du test ? (0,5 = non)
    train, test = nettoyer(*charger())
    a, b = train[train.label == 0], test[test.label == 0]
    nums, _ = selectionner(a)
    prep = pretraitement(nums).fit(a)
    X = np.r_[prep.transform(a), prep.transform(b)]
    d = np.r_[np.zeros(len(a)), np.ones(len(b))]
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, d, cv=5, method="predict_proba")[:, 1]
    auc = roc_auc_score(d, p)
    lignes = [dict(mesure="ROC-AUC train normal contre test normal", train=np.nan, test=np.nan, valeur=auc)]
    for col in ("service", "state", "proto"):
        for v in a[col].value_counts().index[:6]:
            lignes.append(dict(mesure=f"part {col}={v}", train=(a[col] == v).mean(), test=(b[col] == v).mean()))
    for col in nums:
        lignes.append(dict(mesure=f"médiane {col}", train=a[col].median(), test=b[col].median()))
    out = pd.DataFrame(lignes); out.to_csv(R / "derive.csv", index=False)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
