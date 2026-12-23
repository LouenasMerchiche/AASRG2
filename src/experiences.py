"""Lance toutes les expériences et écrit les tableaux dans resultats/.

    python src/experiences.py
"""
import json
import platform
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

from donnees import (FAMILLES_DEV, FAMILLES_ZERO_DAY, RACINE, TTL, charger, nettoyer,
                     pretraitement, selectionner)
from evaluation import metriques, precision_a_prevalence, seuil_pour_fpr
from modeles import GRILLES, MODELES

SORTIE = RACINE / "resultats"
GRAINES = range(5)
FPR_CIBLE = 0.01


def ecrire(lignes, nom):
    df = pd.DataFrame(lignes)
    df.to_csv(SORTIE / nom, index=False)
    print(f"\n== {nom}\n{df.round(3).head(60).to_string(index=False)}", flush=True)
    return df


def validation_croisee(normal, attaques_dev, numeriques):
    """5 plis sur le normal. Attaques de validation : familles DEV seulement, jamais apprises."""
    lignes = []
    for pli, (i_app, i_val) in enumerate(KFold(5, shuffle=True, random_state=0).split(normal)):
        prep = pretraitement(numeriques).fit(normal.iloc[i_app])
        X_app, X_val = prep.transform(normal.iloc[i_app]), prep.transform(normal.iloc[i_val])
        X_att = prep.transform(attaques_dev.sample(len(i_val), random_state=pli))
        y = np.r_[np.zeros(len(X_val)), np.ones(len(X_att))]
        for nom, grille in GRILLES.items():
            for params in grille:
                m = MODELES[nom](graine=pli, **params).fit(X_app)
                sn, sa = m.score(X_val), m.score(X_att)
                s = np.r_[sn, sa]
                lignes.append(dict(modele=nom, params=json.dumps(params), pli=pli,
                                   pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
                                   rappel_fpr1=(sa > np.quantile(sn, .99)).mean()))
    return pd.DataFrame(lignes)


def entrainer(nom, params, normal, numeriques, graine):
    """80 % du normal pour apprendre, 20 % pour calibrer le seuil."""
    app, cal = train_test_split(normal, test_size=0.2, random_state=graine)
    prep = pretraitement(numeriques).fit(app)
    t = time.perf_counter()
    m = MODELES[nom](graine=graine, **params).fit(prep.transform(app))
    return prep, m, m.score(prep.transform(cal)), time.perf_counter() - t


def main():
    SORTIE.mkdir(exist_ok=True)
    train_brut, test_brut = charger()
    train, test = nettoyer(train_brut, test_brut)
    normal = train[train.label == 0].reset_index(drop=True)
    attaques = train[train.label == 1]
    dev = attaques[attaques.attack_cat.isin(FAMILLES_DEV)]
    numeriques, ecartees = selectionner(normal)
    numeriques_ttl, _ = selectionner(normal, garder_ttl=True)
    ecrire([dict(jeu=j, etat=e, lignes=len(d), normal=(d.label == 0).sum(), attaques=(d.label == 1).sum())
            for j, e, d in [("train", "brut", train_brut), ("train", "nettoyé", train),
                            ("test", "brut", test_brut), ("test", "nettoyé", test)]], "tailles.csv")
    ecrire([dict(famille=f, train_brut=(train_brut.attack_cat == f).sum(), train_net=(train.attack_cat == f).sum(),
                 test_brut=(test_brut.attack_cat == f).sum(), test_net=(test.attack_cat == f).sum())
            for f in ["Normal"] + FAMILLES_DEV + FAMILLES_ZERO_DAY], "familles.csv")
    ecrire([dict(variable=v, raison=r) for v, r in ecartees.items()], "variables_ecartees.csv")
    ecrire([dict(variable=v) for v in numeriques], "variables_gardees.csv")

    # 1. Réglage par validation croisée
    cv = validation_croisee(normal, dev, numeriques)
    cv.to_csv(SORTIE / "validation_croisee_plis.csv", index=False)
    resume = cv.groupby(["modele", "params"], sort=False)[["pr_auc", "roc_auc", "rappel_fpr1"]].agg(["mean", "std"])
    resume.columns = ["_".join(c) for c in resume.columns]
    resume = ecrire(resume.reset_index(), "validation_croisee.csv")
    choix = resume.loc[resume.groupby("modele", sort=False).pr_auc_mean.idxmax()].set_index("modele").params
    choix = {k: json.loads(v) for k, v in choix.items()}
    (SORTIE / "hyperparametres.json").write_text(json.dumps(choix, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Test final, 5 graines
    y = test.label.to_numpy()
    perf, familles, seuils, scores_g0 = [], [], [], {}
    for nom, params in [*choix.items(), ("Référence naïve", {})]:
        for g in GRAINES:
            prep, m, s_cal, _ = entrainer(nom, params, normal, numeriques, g)
            s = m.score(prep.transform(test))
            if g == 0:
                scores_g0[nom] = s
            for cible in (0.001, 0.005, 0.01, 0.02, 0.05, 0.10):
                r = metriques(y, s, seuil_pour_fpr(s_cal, cible))
                seuils.append(dict(modele=nom, graine=g, fpr_cible=cible, **r))
            seuil = seuil_pour_fpr(s_cal, FPR_CIBLE)
            r = metriques(y, s, seuil)
            zd = test.attack_cat.isin(FAMILLES_ZERO_DAY).to_numpy()
            r.update(rappel_dev=(s[(y == 1) & ~zd] > seuil).mean(), rappel_zero_day=(s[zd] > seuil).mean(),
                     pr_auc_zero_day=average_precision_score(y[zd | (y == 0)], s[zd | (y == 0)]),
                     precision_1pct=precision_a_prevalence(r["rappel"], r["fpr"], 0.01),
                     precision_01pct=precision_a_prevalence(r["rappel"], r["fpr"], 0.001))
            perf.append(dict(modele=nom, graine=g, **r))
            for f in FAMILLES_DEV + FAMILLES_ZERO_DAY:
                q = (test.attack_cat == f).to_numpy()
                familles.append(dict(modele=nom, graine=g, famille=f, n=q.sum(), rappel=(s[q] > seuil).mean()))
    perf = pd.DataFrame(perf)
    perf.to_csv(SORTIE / "test_graines.csv", index=False)
    for stat in ("mean", "std"):
        ecrire(perf.drop(columns="graine").groupby("modele", sort=False).agg(stat).reset_index(), f"test_{stat}.csv")
    ecrire(pd.DataFrame(familles).groupby(["modele", "famille", "n"], sort=False).rappel.agg(["mean", "std"]).reset_index(),
           "rappel_par_famille.csv")
    ecrire(pd.DataFrame(seuils).drop(columns="graine").groupby(["modele", "fpr_cible"], sort=False).mean().reset_index(),
           "seuils.csv")
    sc = pd.DataFrame(scores_g0)
    sc["label"], sc["attack_cat"] = y, test.attack_cat
    sc.to_csv(SORTIE / "scores_test.csv.gz", index=False)

    # Contrôle : que devine un petit arbre SUPERVISÉ qui ne voit que les trois TTL ?
    ttl = []
    for etat, tr, te in [("brut", train_brut, test_brut), ("nettoyé", train, test)]:
        arbre = DecisionTreeClassifier(max_depth=4, random_state=0).fit(tr[TTL], tr.label)
        ttl.append(dict(donnees=etat, exactitude=arbre.score(te[TTL], te.label),
                        roc_auc=roc_auc_score(te.label, arbre.predict_proba(te[TTL])[:, 1])))
    ecrire(ttl, "controle_ttl.csv")

    # 3. Ablation : que valent les scores « flatteurs » ?
    abl = []
    yb = test_brut.label.to_numpy()
    n_brut = train_brut[train_brut.label == 0]
    for nom, params in choix.items():
        for cfg, tr, te, yy, nums in [("Protocole retenu", normal, test, y, numeriques),
                                     ("Avec TTL", normal, test, y, numeriques_ttl),
                                     ("Test brut", normal, test_brut, yb, numeriques),
                                     ("Brut + TTL", n_brut, test_brut, yb, numeriques_ttl)]:
            prep, m, s_cal, _ = entrainer(nom, params, tr, nums, 0)
            r = metriques(yy, m.score(prep.transform(te)), seuil_pour_fpr(s_cal, FPR_CIBLE))
            abl.append(dict(modele=nom, configuration=cfg, **r))
    ecrire(abl, "ablation.csv")

    # 4. Pollution de l'apprentissage ET de la calibration
    pol = []
    for nom, params in choix.items():
        for taux in (0, 0.01, 0.05, 0.10):
            for g in range(3):
                n_att = int(round(len(normal) * taux / (1 - taux)))
                sale = pd.concat([normal, attaques.sample(n_att, random_state=g)], ignore_index=True)
                prep, m, s_cal, _ = entrainer(nom, params, sale, numeriques, g)
                r = metriques(y, m.score(prep.transform(test)), seuil_pour_fpr(s_cal, FPR_CIBLE))
                pol.append(dict(modele=nom, pollution=taux, graine=g, **r))
    ecrire(pd.DataFrame(pol).drop(columns="graine").groupby(["modele", "pollution"], sort=False).mean().reset_index(),
           "pollution.csv")

    # 5. Temps (prétraitement compris pour l'inférence)
    tps = []
    for nom, params in choix.items():
        prep, m, _, t_app = entrainer(nom, params, normal, numeriques, 0)
        lot = test.sample(10_000, random_state=0)
        m.score(prep.transform(lot))
        mes = []
        for _ in range(5):
            t = time.perf_counter(); m.score(prep.transform(lot)); mes.append(time.perf_counter() - t)
        un = []
        for i in range(50):
            x = lot.iloc[[i]]
            t = time.perf_counter(); m.score(prep.transform(x)); un.append(time.perf_counter() - t)
        tps.append(dict(modele=nom, apprentissage_s=t_app, us_par_flux_lot=np.median(mes) / 1e4 * 1e6,
                        flux_par_s=1e4 / np.median(mes), ms_flux_isole=np.median(un) * 1e3))
    ecrire(tps, "temps.csv")
    (SORTIE / "machine.txt").write_text(f"{platform.platform()} ; Python {platform.python_version()}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
