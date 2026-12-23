# AASRG2 : détection d'anomalies réseau non supervisée

TP « Machine Learning pour la sécurité des réseaux », sujet 2 (attaques zero-day), sur UNSW-NB15.

Cinq détecteurs (Isolation Forest, One-Class SVM, LOF, autoencodeur, K-means) apprennent **uniquement du trafic normal**. On mesure ensuite ce qu'ils détectent d'attaques jamais vues, et à quel prix en faux positifs.

## Résultats principaux
À compléter après exécution, à partir de `resultats/test_mean.csv`.

## Installation (Anaconda Prompt)
```bash
conda create -n tp-anomalies python=3.11
conda activate tp-anomalies
pip install -r requirements.txt
```

## Données
Télécharger `UNSW_NB15_training-set.csv` et `UNSW_NB15_testing-set.csv` depuis la [page officielle](https://research.unsw.edu.au/projects/unsw-nb15-dataset) et les placer dans `data/`. Les noms des deux fichiers sont parfois inversés : le code reconnaît le train à ses 175 341 lignes.

## Exécution
```bash
python src/experiences.py                  # toutes les expériences (la plus longue étape)
python src/controles.py                    # comparaison à taux égal, dérive
python src/figures.py                      # figures
jupyter notebook notebooks/analyse.ipynb   # lecture guidée, à lancer en dernier
```

## Organisation
| Dossier | Contenu |
|---|---|
| `src/donnees.py` | chargement, nettoyage, sélection de variables, prétraitement |
| `src/modeles.py` | les cinq détecteurs et leurs grilles |
| `src/evaluation.py` | seuil et métriques |
| `src/experiences.py`, `src/controles.py`, `src/figures.py` | expériences, contrôles, graphiques |
| `notebooks/analyse.ipynb` | lecture guidée des résultats |
| `resultats/`, `figures/` | tableaux CSV et images du rapport |

## Sources et assistance
- N. Moustafa, J. Slay, « UNSW-NB15: a comprehensive data set for network intrusion detection systems », MilCIS 2015.
- Bibliothèques : scikit-learn, pandas, NumPy, matplotlib.
