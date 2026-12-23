"""Trace les figures du rapport à partir de resultats/. À lancer après experiences.py."""
import matplotlib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import precision_recall_curve

from donnees import FAMILLES_DEV, FAMILLES_ZERO_DAY, RACINE, charger, nettoyer

R, F = RACINE / "resultats", RACINE / "figures"
ORDRE = ["Autoencodeur", "LOF", "K-means", "One-Class SVM", "Isolation Forest"]
COUL = dict(zip(ORDRE, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
STYLE = dict(zip(ORDRE, ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1))]))
GRIS, ENCRE = "#b5b5b5", "#191919"
POURCENT = FuncFormatter(lambda v, _: f"{v * 100:g} %".replace(".", ","))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999", "axes.labelcolor": ENCRE, "axes.axisbelow": True,
                     "axes.grid": True, "grid.color": "#e8e8e8", "legend.frameon": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})


def fr(v, n=2):
    return f"{v:.{n}f}".replace(".", ",")


def sauver(fig, nom):
    F.mkdir(exist_ok=True)
    fig.savefig(F / nom)
    plt.close(fig)


def fig_doublons():
    d = pd.read_csv(R / "familles.csv").iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    y = np.arange(len(d))
    ax.barh(y + .2, d.test_brut, .36, color=GRIS, label="Test brut")
    ax.barh(y - .2, d.test_net, .36, color=COUL["Autoencodeur"], label="Test nettoyé")
    for i, (a, b) in enumerate(zip(d.test_brut, d.test_net)):
        ax.text(a + 300, i + .2, f"{a:,}".replace(",", " "), va="center", fontsize=9)
        ax.text(b + 300, i - .2, f"{b:,}".replace(",", " "), va="center", fontsize=9)
    ax.set_yticks(y, d.famille); ax.grid(axis="y", visible=False)
    ax.set_xlabel("Nombre de flux"); ax.legend(loc="lower right")
    sauver(fig, "01_doublons.png")


def fig_ttl(train):
    p = pd.crosstab(train.sttl, train.label)
    top = p.sum(axis=1).nlargest(5).index.sort_values()
    p = p.loc[top]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(p))
    for k, (c, n) in enumerate([(GRIS, "Normal"), (COUL["LOF"], "Attaque")]):
        b = ax.bar(x + (k - .5) * .38, p[k], .35, color=c, label=n)
        ax.bar_label(b, [f"{v:,}".replace(",", " ") for v in p[k]], fontsize=9, padding=2)
    ax.set_xticks(x, p.index); ax.set_xlabel("TTL source (sttl)"); ax.set_ylabel("Flux du train")
    ax.grid(axis="x", visible=False); ax.legend()
    sauver(fig, "02_ttl.png")


def fig_distributions(train):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2))
    noms = dict(dur="Durée (s)", sbytes="Octets source", dbytes="Octets destination",
                rate="Paquets par seconde", smean="Taille moyenne paquets source",
                ct_dst_src_ltm="Connexions récentes même paire")
    for ax, (c, titre) in zip(axes.flat, noms.items()):
        v = np.log10(1 + train[c])
        bins = np.linspace(v.min(), v.max(), 40)
        for k, (col, n) in enumerate([("#666666", "Normal"), (COUL["LOF"], "Attaque")]):
            ax.hist(v[train.label == k], bins, density=True, histtype="step", lw=2, color=col, label=n,
                    ls=["-", "--"][k])
        ax.set_title(titre, fontsize=10); ax.set_yticks([])
    axes[0, 0].legend(fontsize=9)
    fig.supxlabel("log10(1 + valeur)", fontsize=10); fig.tight_layout()
    sauver(fig, "03_distributions.png")


def fig_correlation(train):
    v = pd.read_csv(R / "variables_gardees.csv").variable.tolist()
    c = train.loc[train.label == 0, v].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#f47230"])
    im = ax.imshow(c, cmap=cmap, vmin=-1, vmax=1)
    ax.set_xticks(range(len(v)), v, rotation=90, fontsize=8); ax.set_yticks(range(len(v)), v, fontsize=8)
    ax.grid(False); fig.colorbar(im, shrink=.8, label="Corrélation de Spearman")
    sauver(fig, "04_correlation.png")


def fig_pr():
    s = pd.read_csv(R / "scores_test.csv.gz")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for n in ORDRE:
        p, r, _ = precision_recall_curve(s.label, s[n])
        ax.plot(r[:-50:20], p[:-50:20], color=COUL[n], ls=STYLE[n], lw=2, label=n)
    ax.axhline(s.label.mean(), color="#777", lw=1)
    ax.text(.01, s.label.mean() - .04, f"Hasard ({fr(s.label.mean())})", fontsize=9, color="#555")
    ax.set(xlabel="Rappel", ylabel="Précision", ylim=(.25, 1.01), xlim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    sauver(fig, "05_precision_rappel.png")


def fig_familles():
    d = pd.read_csv(R / "rappel_par_famille.csv")
    d = d[d.modele.isin(ORDRE)].pivot(index="famille", columns="modele", values="mean")[ORDRE]
    n = pd.read_csv(R / "rappel_par_famille.csv").drop_duplicates("famille").set_index("famille").n
    zd = d.loc[FAMILLES_ZERO_DAY].sort_values("Autoencodeur", ascending=False).index.tolist()
    dv = d.loc[FAMILLES_DEV].sort_values("Autoencodeur", ascending=False).index.tolist()
    d = d.loc[dv + zd]
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f3f7fd", "#257de0", "#0d3b73"])
    ax.imshow(d, cmap=cmap, vmin=0, vmax=1, aspect="auto"); ax.grid(False)
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            ax.text(j, i, f"{d.iloc[i, j] * 100:.0f} %", ha="center", va="center",
                    color="white" if d.iloc[i, j] > .4 else ENCRE)
    ax.axhline(len(dv) - .5, color="white", lw=5)
    ax.set_xticks(range(5), ORDRE); ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_yticks(range(len(d)), [f"{f} (n = {n[f]})" + ("" if f in dv else " · zero-day") for f in d.index])
    for sp in ax.spines.values(): sp.set_visible(False)
    sauver(fig, "06_rappel_familles.png")


def fig_seuils():
    d = pd.read_csv(R / "seuils.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for n in ORDRE:
        q = d[d.modele == n]
        a.plot(q.fpr_cible, q.fpr, "o", color=COUL[n], ls=STYLE[n], lw=2, ms=5, label=n)
        b.plot(q.fpr, q.rappel, "o", color=COUL[n], ls=STYLE[n], lw=2, ms=5, label=n)
    a.plot([0, .1], [0, .1], color="#777", lw=1); a.text(.068, .052, "promesse tenue", rotation=27, fontsize=9, color="#555")
    a.set(xlabel="Faux positifs visés (calibration)", ylabel="Faux positifs observés (test)")
    b.set(xlabel="Faux positifs observés (test)", ylabel="Rappel")
    for ax in (a, b): ax.xaxis.set_major_formatter(POURCENT); ax.yaxis.set_major_formatter(POURCENT)
    a.legend(fontsize=9); fig.tight_layout()
    sauver(fig, "07_seuils.png")


def fig_ablation():
    d = pd.read_csv(R / "ablation.csv").pivot(index="modele", columns="configuration", values="pr_auc").loc[ORDRE[::-1]]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for i, (m, r) in enumerate(d.iterrows()):
        ax.plot([r["Protocole retenu"], r["Test brut"]], [i, i], color=GRIS, lw=3, zorder=1)
        ax.text(r["Protocole retenu"] - .008, i, fr(r["Protocole retenu"]), ha="right", va="center", fontsize=9)
        ax.text(r["Test brut"] + .008, i, fr(r["Test brut"]), va="center", fontsize=9)
    ax.scatter(d["Protocole retenu"], range(5), s=80, color=COUL["Autoencodeur"], label="Test nettoyé", zorder=2)
    ax.scatter(d["Test brut"], range(5), s=80, color=COUL["LOF"], marker="D", label="Test brut (doublons)", zorder=2)
    ax.set_yticks(range(5), d.index); ax.set(xlabel="PR-AUC", xlim=(.5, 1)); ax.set_ylim(-.6, 4.6)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.17), ncol=2)
    sauver(fig, "08_effet_doublons.png")


def fig_pollution():
    d = pd.read_csv(R / "pollution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, c, t in zip(axes, ["pr_auc", "rappel"], ["PR-AUC", "Rappel au seuil calibré à 1 %"]):
        for n in ORDRE:
            q = d[d.modele == n]
            ax.plot(q.pollution, q[c], "o", color=COUL[n], ls=STYLE[n], lw=2, ms=5, label=n)
        ax.set(xlabel="Part d'attaques cachées dans l'apprentissage", ylabel=t, ylim=(0, None))
        ax.xaxis.set_major_formatter(POURCENT)
    axes[0].legend(fontsize=9, loc="lower left"); fig.tight_layout()
    sauver(fig, "09_pollution.png")


def fig_architecture():
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set(xlim=(0, 100), ylim=(0, 42)); ax.axis("off")

    def boite(x, y, titre, texte, fort=False):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x, y), 16, 11, boxstyle="round,pad=0,rounding_size=1", lw=2 if fort else 1.2,
            fc="#e4effb" if fort else "white", ec=COUL["Autoencodeur"] if fort else "#888"))
        ax.text(x + 8, y + 7.6, titre, ha="center", va="center", weight="bold", fontsize=10)
        ax.text(x + 8, y + 3.6, texte, ha="center", va="center", fontsize=8.5, color="#444")

    def fleche(a, b, style="-", courbe="arc3"):
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#666", lw=1.4, ls=style, connectionstyle=courbe))

    boite(0, 24, "Réseau", "port miroir,\ncopie passive")
    boite(21, 24, "Extraction", "Zeek ou Argus :\nflux et variables")
    boite(42, 24, "Autoencodeur", "score par lot,\nseuil calibré", True)
    boite(63, 24, "SIEM", "regroupement\npar machine")
    boite(84, 24, "Analyste", "tri, verdict,\nréponse")
    boite(42, 4, "Réapprentissage", "trafic récent filtré,\nsuivi de la dérive")
    boite(21, 4, "IDS à signatures", "attaques connues\n(Suricata)")
    for x in (16, 37, 58, 79):
        fleche((x, 29.5), (x + 5, 29.5))
    ax.plot([8, 8], [24, 9.5], color="#666", lw=1.4); fleche((8, 9.5), (21, 9.5))
    fleche((37, 9.5), (42, 9.5), "--")
    ax.text(39.5, 11, "filtre", ha="center", fontsize=8.5, color="#444")
    fleche((50, 15), (50, 24))
    ax.plot([29, 29, 71], [15, 19, 19], color="#666", lw=1.4); fleche((71, 19), (71, 24))
    ax.text(61, 20, "alertes connues", fontsize=8.5, color="#444", ha="center")
    ax.plot([92, 92], [24, 9.5], color="#666", lw=1.4, ls="--"); fleche((92, 9.5), (58, 9.5), "--")
    ax.text(75, 11, "verdicts", ha="center", fontsize=8.5, color="#444")
    sauver(fig, "10_architecture.png")


def erreurs(test):
    """Où se trouvent les faux positifs et les attaques manquées de l'autoencodeur (graine 0) ?"""
    s = pd.read_csv(R / "scores_test.csv.gz").Autoencodeur.to_numpy()
    fpr = pd.read_csv(R / "test_graines.csv").query("modele == 'Autoencodeur' and graine == 0").fpr.iloc[0]
    alerte = s > np.quantile(s[test.label == 0], 1 - fpr)
    d = test.assign(alerte=alerte)
    lignes = []
    for col in ("proto", "service", "state"):
        for k, nom in ((0, "faux positif"), (1, "attaque détectée")):
            g = d[d.label == k].groupby(col).alerte.agg(["size", "sum", "mean"]).reset_index()
            g = g[g["size"] >= 100].rename(columns={col: "modalite", "size": "flux", "sum": "alertes", "mean": "taux"})
            lignes.append(g.assign(variable=col, type=nom))
    pd.concat(lignes)[["type", "variable", "modalite", "flux", "alertes", "taux"]].sort_values(
        ["type", "variable", "alertes"], ascending=[True, True, False]).to_csv(R / "analyse_erreurs.csv", index=False)


def main():
    train_brut, test_brut = charger()
    train, test = nettoyer(train_brut, test_brut)
    fig_doublons(); fig_ttl(train_brut); fig_distributions(train); fig_correlation(train)
    fig_pr(); fig_familles(); fig_seuils(); fig_ablation(); fig_pollution()
    fig_architecture(); erreurs(test)


if __name__ == "__main__":
    main()
