"""Trace les figures à partir de resultats/. À lancer après experiences.py."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from outils import *

STYLES = {"Autoencodeur": ("#257de0", "-"), "LOF": ("#f47230", "--"), "K-means": ("#00b894", "-."),
          "One-Class SVM": ("#f2a600", ":"), "Isolation Forest": ("#ee7fac", (0, (5, 1, 1, 1)))}
BLEU, ORANGE, GRIS = "#257de0", "#f47230", "#b5b5b5"
plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.color": "#e8e8e8", "axes.axisbelow": True, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "savefig.bbox": "tight"})


def lire(nom):
    return pd.read_csv(RESULTATS / nom)


def sauver(nom):
    plt.savefig(RACINE / "figures" / f"{nom}.png")
    plt.close()


def courbes(ax, d, x, y, titre_x, titre_y):
    """Une courbe par modèle, avec toujours la même couleur."""
    for m, (couleur, trait) in STYLES.items():
        q = d[d.modele == m]
        ax.plot(q[x] * 100, q[y] * 100, "o", ls=trait, color=couleur, lw=2, ms=5, label=m)
    ax.set(xlabel=titre_x, ylabel=titre_y)


def barres(ax, d, colonnes, couleurs, horizontal=False):
    """Barres côte à côte, avec la valeur au bout."""
    d[colonnes].plot.barh(ax=ax, color=couleurs, width=.8) if horizontal else d[colonnes].plot.bar(ax=ax, color=couleurs, width=.8, rot=0)
    for b in ax.containers:
        ax.bar_label(b, fontsize=7.5 if horizontal else 9, padding=2)


def exploration(train_brut, train):
    _, ax = plt.subplots(figsize=(9, 4.9))
    d = lire("effectifs.csv").set_index("famille")[["quasi_test", "net_test", "brut_test"]].iloc[::-1]
    d.columns = ["Sans quasi-doublons", "Sans doublons", "Avec doublons"]
    barres(ax, d, list(d), ["#0d3b73", BLEU, GRIS], horizontal=True)
    ax.set(xlabel="Nombre de flux du test", ylabel="")
    ax.legend(*(v[::-1] for v in ax.get_legend_handles_labels()), loc="lower right")
    sauver("doublons")

    _, ax = plt.subplots(figsize=(9, 2.7))
    d = pd.crosstab(train_brut.sttl, train_brut.label).loc[[0, 31, 62, 254]].rename(columns={0: "Normal", 1: "Attaque"})
    barres(ax, d, ["Normal", "Attaque"], [GRIS, ORANGE])
    ax.set(xlabel="TTL source (sttl)", ylabel="Flux du train")
    ax.legend(loc="upper left")
    sauver("ttl")

    fig, axes = plt.subplots(2, 3, figsize=(11, 4.1), layout="constrained")
    noms = dict(dur="Durée", sbytes="Octets source", dbytes="Octets destination", rate="Paquets par seconde",
                smean="Taille moyenne des paquets source", ct_dst_src_ltm="Connexions récentes, même paire")
    for ax, (c, titre) in zip(axes.flat, noms.items()):
        v = np.log10(1 + train[c])
        for k, nom, couleur, trait in [(0, "Normal", "#666666", "-"), (1, "Attaque", ORANGE, "--")]:
            ax.hist(v[train.label == k], np.linspace(v.min(), v.max(), 40), density=True, histtype="step", lw=2, color=couleur, ls=trait, label=nom)
        ax.set_title(titre, fontsize=10)
        ax.set_yticks([])
    axes[0, 0].legend(fontsize=9)
    fig.supxlabel("log10(1 + valeur)", fontsize=10)
    sauver("distributions")


def resultats():
    s = lire("scores.csv.gz")
    _, ax = plt.subplots(figsize=(8, 3.5))
    for m, (couleur, trait) in STYLES.items():
        p, r, _ = precision_recall_curve(s.label, s[m])
        ax.plot(r[:-50:20], p[:-50:20], color=couleur, ls=trait, lw=2, label=m)
    ax.axhline(s.label.mean(), color="#777", lw=1, label="Hasard")
    ax.set(xlabel="Rappel", ylabel="Précision", ylim=(.25, 1.01), xlim=(0, 1))
    ax.legend(loc="center left", bbox_to_anchor=(1, .5))
    sauver("precision_rappel")

    d = lire("familles_rappel.csv").pivot(index="famille", columns="modele", values="rappel")[list(STYLES)].loc[REGLAGE + ZERO_DAY] * 100
    _, ax = plt.subplots(figsize=(9.5, 3.7))
    ax.imshow(d, cmap="Blues", vmin=0, vmax=110, aspect="auto")
    for (i, j), v in np.ndenumerate(d.to_numpy()):
        ax.text(j, i, f"{v:.0f} %", ha="center", va="center", color="white" if v > 55 else "black")
    ax.axhline(len(REGLAGE) - .5, color="white", lw=6)
    ax.set_xticks(range(5), d.columns)
    ax.set_yticks(range(len(d)), [f + (" (zero-day)" if f in ZERO_DAY else "") for f in d.index])
    ax.xaxis.tick_top()
    ax.grid(False)
    sauver("familles")

    _, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
    courbes(a, lire("seuils.csv"), "fpr_vise", "fpr", "Faux positifs visés (%)", "Faux positifs observés (%)")
    courbes(b, lire("seuils.csv"), "fpr", "rappel", "Faux positifs observés (%)", "Rappel (%)")
    a.plot([0, 10], [0, 10], color="#777", lw=1, label="Objectif tenu")
    a.legend(fontsize=9)
    sauver("seuils")

    _, axes = plt.subplots(1, 2, figsize=(10, 2.7), layout="constrained")
    d = lire("reglages_seuil.csv").query("modele == 'Autoencodeur' and seuil != 'par service'")
    d.index = ["aucun", "200", "1 000", "5 000"]
    for ax, col, titre, couleur in zip(axes, ["fpr", "rappel"], ["Faux positifs (%)", "Rappel (%)"], [ORANGE, BLEU]):
        barres(ax, (d * 1).assign(**{col: (d[col] * 100).round(1)}), [col], [couleur])
        ax.set_xlabel("Flux normaux locaux pour recalibrer")
        ax.set_title(titre, fontsize=11)
        ax.legend().remove()
    sauver("recalibration")

    _, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    for ax, col, titre in zip(axes, ["pr_auc", "rappel"], ["PR-AUC (× 100)", "Rappel (%)"]):
        courbes(ax, lire("pollution.csv"), "pollution", col, "Attaques cachées dans l'apprentissage (%)", titre)
        ax.set_ylim(0)
    axes[0].legend(fontsize=9, loc="lower left")
    sauver("pollution")


if __name__ == "__main__":
    (RACINE / "figures").mkdir(exist_ok=True)
    brut = charger()
    exploration(brut[0], nettoyer(*brut)[0])
    resultats()
