# Unsupervised AI-Based Network Anomaly Detection for Zero-Day Attacks | Détection non supervisée des anomalies réseau pour identifier les attaques Zero-Day.
 : détection d'anomalies réseau non supervisée

Projet de TP « Machine Learning pour la sécurité des réseaux », sujet 2 (attaques zero-day).
Louenas Merchiche et Islam Lameche.

Cinq modèles apprennent **uniquement du trafic normal** du jeu UNSW-NB15. On mesure ensuite les attaques détectées et les fausses alertes.

## Résultats
Autoencodeur, selon l'hypothèse choisie (seuil visant 1 % de faux positifs) :

| Hypothèse | Précision | Rappel | F1 | PR-AUC |
|---|---|---|---|---|
| Sans doublons, sans TTL | 89,4 % | 37,0 % | 0,522 | 0,787 |
| Sans doublons, avec TTL | 89,8 % | 44,8 % | 0,598 | 0,821 |
| Avec doublons, sans TTL | 96,7 % | 69,9 % | 0,811 | 0,933 |
| Avec doublons, avec TTL | 96,4 % | 74,0 % | 0,837 | 0,948 |
| Sans quasi-doublons, sans TTL | 82,4 % | 28,7 % | 0,424 | 0,722 |

Le rapport complet est dans `docs/rapport.pdf`.

## Utilisation
1. Installer les bibliothèques, déjà présentes dans Anaconda : `pip install -r requirements.txt`
2. Télécharger les deux CSV d'[UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (`UNSW_NB15_training-set.csv` et `UNSW_NB15_testing-set.csv`) et les placer dans `data/`.
3. Lancer dans l'ordre :
```bash
python src/experiences.py   # tous les calculs, écrits dans resultats/
python src/figures.py       # toutes les figures
```
4. Ouvrir `notebooks/analyse.ipynb`.

## Le code
| Fichier | Rôle |
|---|---|
| `src/outils.py` | données, modèles, métriques |
| `src/experiences.py` | toutes les expériences |
| `src/figures.py` | figures |

## Sources
- N. Moustafa et J. Slay, « UNSW-NB15: a comprehensive data set for network intrusion detection systems », MilCIS, 2015.
- Bibliothèques : scikit-learn, pandas, NumPy, matplotlib.
