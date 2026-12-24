"""Toutes les expériences. Chaque fonction écrit ses tableaux dans resultats/."""
import json
import os
import time
import warnings

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from threadpoolctl import threadpool_limits

from outils import *

GRILLES = {
    "Autoencodeur": [dict(hidden_layer_sizes=h) for h in ((64, 16, 64), (128, 8, 128), (128, 16, 128), (128, 32, 128))],
    "LOF": [dict(n_neighbors=k) for k in (10, 20, 50, 100)],
    "K-means": [dict(n_clusters=k) for k in (8, 20, 50, 100, 200, 400)],
    "One-Class SVM": [dict(nu=n, gamma=g) for n in (0.01, 0.05) for g in ("scale", 0.1)],
    "Isolation Forest": [dict(n_estimators=200, max_samples=n) for n in (256, 1024, 4096)]}


def couper(normal, graine):
    """80 % du trafic normal pour apprendre, 20 % pour placer le seuil."""
    return train_test_split(normal, test_size=0.2, random_state=graine)


def noter(nom, params, app, cal, test, variables, graine, limite=None):
    """Apprend sur `app`, puis renvoie les scores de `cal` (pour le seuil) et de `test`."""
    prep = pretraitement(variables).fit(app)
    modele = apprendre(nom, params, prep.transform(app), graine, limite)
    return score(modele, prep.transform(cal)), score(modele, prep.transform(test))


def evaluer(nom, params, app, cal, test, variables, graine, fpr=0.01, limite=None):
    s_cal, s = noter(nom, params, app, cal, test, variables, graine, limite)
    return metriques(test.label.to_numpy(), s, seuil(s_cal, fpr))


def regler(normal, attaques, variables):
    """Validation croisée à 5 plis : garde les paramètres qui ont la meilleure PR-AUC moyenne."""
    lignes = []
    for pli, (i_app, i_val) in enumerate(KFold(5, shuffle=True, random_state=0).split(normal)):
        app, val = normal.iloc[i_app], pd.concat([normal.iloc[i_val], attaques.sample(len(i_val), random_state=pli)])
        for nom, grille in GRILLES.items():
            for params in grille:
                m = evaluer(nom, params, app, val[val.label == 0], val, variables, pli)
                lignes.append(dict(modele=nom, params=json.dumps(params), pr_auc=m["pr_auc"], roc_auc=m["roc_auc"]))
    d = pd.DataFrame(lignes)
    enregistrer(d, "validation_croisee.csv", ["modele", "params"])
    enregistrer(d, "validation_croisee_ecart.csv", ["modele", "params"], "std")
    moyennes = d.groupby(["modele", "params"]).pr_auc.mean()
    choix = {nom: json.loads(moyennes[nom].idxmax()) for nom in GRILLES}
    (RESULTATS / "parametres.json").write_text(json.dumps(choix, indent=2), encoding="utf-8")
    return choix


def tester(choix, normal, test, variables):
    """Test final, 5 graines : performances, familles, choix du seuil, erreurs."""
    y, famille = test.label.to_numpy(), test.attack_cat
    perf, familles, seuils, reglages, erreurs, scores = [], [], [], [], [], {}
    # Référence naïve : distance au centre du trafic normal, donc un K-means à 1 groupe
    for nom, algo, params in [(n, n, p) for n, p in choix.items()] + [("Référence naïve", "K-means", dict(n_clusters=1))]:
        for graine in range(5):
            app, cal = couper(normal, graine)
            s_cal, s = scores[nom, graine] = noter(algo, params, app, cal, test, variables, graine)
            limite = seuil(s_cal)
            alerte = s > limite
            perf.append(dict(modele=nom, **metriques(y, s, limite), zero_day=alerte[famille.isin(ZERO_DAY)].mean(),
                             zero_day_sans_generic=alerte[famille.isin(ZERO_DAY) & (famille != "Generic")].mean(),
                             reglage=alerte[famille.isin(REGLAGE)].mean(),
                             **{f"rappel_a_{f}": (s[y == 1] > seuil(s[y == 0], f / 100)).mean() for f in (1, 5, 10)}))
            familles += [dict(modele=nom, famille=f, flux=(famille == f).sum(), rappel=alerte[famille == f].mean()) for f in REGLAGE + ZERO_DAY]
            seuils += [dict(modele=nom, fpr_vise=f, **metriques(y, s, seuil(s_cal, f))) for f in (0.001, 0.01, 0.02, 0.05, 0.10)]

            # Un seuil par service, si on a au moins 200 flux pour le placer
            par_service = np.full(len(y), limite)
            for service, n in cal.service.value_counts().items():
                if n >= 200:
                    par_service[test.service == service] = seuil(s_cal[cal.service == service])
            reglages += [dict(modele=nom, seuil="par service", **metriques(y, s, par_service))]
            # Seuil refait avec quelques flux normaux du test, retirés de l'évaluation
            local = np.random.default_rng(graine).permutation(np.flatnonzero(y == 0))[:5000]
            reste = np.setdiff1d(np.arange(len(y)), local)
            reglages += [dict(modele=nom, seuil=f"{n} flux locaux", **metriques(y[reste], s[reste], seuil(s[local[:n]]) if n else limite))
                         for n in (0, 200, 1000, 5000)]
            if nom == "Autoencodeur":
                d = test.assign(alerte=alerte, octets_114=test.sbytes == 114)
                erreurs += [dict(label=k, variable=c, valeur=v, flux=len(g), alertes=g.alerte.mean())
                            for c in CATEGORIES + ["octets_114"] for (k, v), g in d.groupby(["label", c]) if len(g) >= 100]
    for graine in range(5):  # somme de trois modèles, après conversion de chaque score en rareté
        rarete = lambda i: sum(-np.log(1.00002 - np.searchsorted(np.sort(scores[m, graine][0]), scores[m, graine][i]) / len(cal))
                               for m in ("Autoencodeur", "LOF", "K-means"))
        s = rarete(1)
        perf.append(dict(modele="Combinaison", **metriques(y, s, seuil(rarete(0))), rappel_a_1=(s[y == 1] > seuil(s[y == 0])).mean()))
    enregistrer(perf, "test.csv", "modele")
    enregistrer(perf, "test_ecart.csv", "modele", "std")
    enregistrer(familles, "familles_rappel.csv", ["modele", "famille", "flux"])
    enregistrer(seuils, "seuils.csv", ["modele", "fpr_vise"])
    enregistrer(reglages, "reglages_seuil.csv", ["modele", "seuil"])
    enregistrer(erreurs, "erreurs.csv", ["label", "variable", "valeur"])
    pd.DataFrame({m: scores[m, 0][1] for m in choix}).assign(label=y).to_csv(RESULTATS / "scores.csv.gz", index=False)


def comparer_hypotheses(choix, brut, net, quasi):
    """Que valent les résultats selon ce qu'on fait des doublons et du TTL ?"""
    lignes = []
    for hypothese, (train, _), (_, test), ttl in [
            ("Sans doublons, sans TTL", net, net, False), ("Sans doublons, avec TTL", net, net, True),
            ("Avec doublons, sans TTL", net, brut, False), ("Avec doublons, avec TTL", brut, brut, True),
            ("Sans quasi-doublons, sans TTL", quasi, quasi, False)]:
        normal, variables = train[train.label == 0], choisir_variables(net[0][net[0].label == 0], ttl)
        for nom, params in choix.items():
            lignes += [dict(hypothese=hypothese, modele=nom, attaques=test.label.mean(),
                            **evaluer(nom, params, *couper(normal, g), test, variables, g)) for g in range(5)]
    enregistrer(lignes, "hypotheses.csv", ["hypothese", "modele"])


def comparer_ailleurs(choix, jeux):
    """Seuil courant dans la littérature (95e centile), et modèle supervisé comme plafond."""
    lignes = []
    for jeu, (train, test), ttl in jeux:
        normal, y = train[train.label == 0], test.label.to_numpy()
        variables = choisir_variables(normal, ttl)
        prep = pretraitement(variables).fit(normal)
        s = HistGradientBoostingClassifier(random_state=0).fit(prep.transform(train), train.label).predict_proba(prep.transform(test))[:, 1]
        for nom, m in [("Autoencodeur", evaluer("Autoencodeur", choix["Autoencodeur"], *couper(normal, 0), test, variables, 0, 0.05)),
                       ("Supervisé", metriques(y, s, 0.5))]:
            exactitude = m["rappel"] * y.mean() + (1 - m["fpr"]) * (1 - y.mean())
            lignes.append(dict(jeu=jeu, modele=nom, exactitude=exactitude, **m))
    enregistrer(lignes, "ailleurs.csv")


def polluer(choix, normal, attaques, test, variables):
    """Cache des attaques dans le trafic dit normal."""
    lignes = []
    for taux in (0, 0.01, 0.05, 0.10):
        for g in range(3):
            melange = pd.concat([normal, attaques.sample(round(len(normal) * taux / (1 - taux)), random_state=g)], ignore_index=True)
            lignes += [dict(pollution=taux, modele=nom, **evaluer(nom, params, *couper(melange, g), test, variables, g)) for nom, params in choix.items()]
    enregistrer(lignes, "pollution.csv", ["pollution", "modele"])


def varier_apprentissage(choix, brut, normal, attaques, test, variables):
    """Quantité, nettoyage, doublons et sous-échantillonnage du trafic appris."""
    lignes, cles = [], variables + CATEGORIES
    communs = pd.MultiIndex.from_frame(normal[cles]).isin(pd.MultiIndex.from_frame(attaques[cles]))
    print("Flux normaux identiques à une attaque :", communs.sum())
    for g in range(3):
        app, cal = couper(normal, g)
        essais = {f"{n} flux": couper(normal.sample(n, random_state=g), g) for n in (500, 2000, 10_000, 25_000)}
        essais |= {"tout": (app, cal), "avec doublons": couper(brut[0][brut[0].label == 0], g),
                   "sans flux communs": (app[~communs[app.index]], cal)}
        for nom in ("Autoencodeur", "LOF"):
            s, _ = noter(nom, choix[nom], app, app, app[:1], variables, g)
            atypiques = {f"sans les {q} % atypiques": (app[s <= seuil(s, q / 100)], cal) for q in (1, 5)}
            lignes += [dict(modele=nom, essai=e, **evaluer(nom, choix[nom], a, c, test, variables, g)) for e, (a, c) in (essais | atypiques).items()]
        lignes += [dict(modele=nom, essai="sans limite", **evaluer(nom, p, app, cal, test, variables, g, limite=len(app)))
                   for nom, p in (("LOF", dict(n_neighbors=100)), ("One-Class SVM", choix["One-Class SVM"]))]
    enregistrer(lignes, "apprentissage.csv", ["modele", "essai"])


def mesurer_derive(normal, test_normal, variables):
    """Un classifieur distingue-t-il le trafic normal des deux fichiers ? 0,5 = non."""
    X = pretraitement(variables).fit(normal).transform(pd.concat([normal, test_normal]))
    y = np.repeat([0, 1], [len(normal), len(test_normal)])
    p = cross_val_predict(HistGradientBoostingClassifier(random_state=0), X, y, cv=5, method="predict_proba")[:, 1]
    enregistrer([dict(roc_auc=roc_auc_score(y, p), debit_train=normal.rate.median(), debit_test=test_normal.rate.median())], "derive.csv")


def chronometrer(choix, normal, test, variables):
    lignes, lot = [], test.sample(10_000, random_state=0)
    prep = pretraitement(variables).fit(normal)
    X = prep.transform(couper(normal, 0)[0])
    for nom, params, limite in [(n, p, None) for n, p in choix.items()] + [(n, choix[n], len(X)) for n in LIMITE]:
        t0 = time.perf_counter()
        modele = apprendre(nom, params, X, 0, limite)
        t1 = time.perf_counter()
        for _ in range(5):
            score(modele, prep.transform(lot))
        par_flux = (time.perf_counter() - t1) / 5 / len(lot)
        lignes.append(dict(modele=nom + (" (tout le trafic)" if limite else ""), apprentissage_s=t1 - t0, us_par_flux=par_flux * 1e6, flux_par_s=1 / par_flux))
    enregistrer(lignes, "temps.csv")


def main():
    warnings.filterwarnings("ignore")
    threadpool_limits(min(4, os.cpu_count()))  # avec trop de threads, les petits calculs ralentissent
    RESULTATS.mkdir(exist_ok=True)
    brut = charger()
    net, quasi = nettoyer(*brut), nettoyer(*brut, quasi=True)
    (train, test), attaques = net, net[0][net[0].label == 1]
    normal = train[train.label == 0].reset_index(drop=True)
    variables = choisir_variables(normal)
    print(len(variables), "variables numériques :", ", ".join(variables))
    enregistrer([dict(famille=f, **{f"{etat}_{jeu}": (d.attack_cat == f).sum() for etat, paire in [("brut", brut), ("net", net), ("quasi", quasi)]
                                    for jeu, d in zip(("train", "test"), paire)}) for f in ["Normal"] + REGLAGE + ZERO_DAY], "effectifs.csv")
    choix = regler(normal, attaques[attaques.attack_cat.isin(REGLAGE)], variables)
    tester(choix, normal, test, variables)
    comparer_hypotheses(choix, brut, net, quasi)
    comparer_ailleurs(choix, [("Avec doublons et TTL", brut, True), ("Sans doublons ni TTL", net, False)])
    polluer(choix, normal, attaques, test, variables)
    varier_apprentissage(choix, brut, normal, attaques, test, variables)
    mesurer_derive(normal, test[test.label == 0], variables)
    chronometrer(choix, normal, test, variables)


if __name__ == "__main__":
    main()
