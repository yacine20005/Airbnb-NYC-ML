# Prédiction du prix des annonces Airbnb à New York

Modélisation supervisée du prix par nuit (`price`, en USD) sur le jeu de données **Airbnb NYC 2019** (`AB_NYC_2019.csv`, 48 895 annonces, 16 variables), comparant des baselines tabulaires classiques (scikit-learn), du deep learning tabulaire (MLP, TabM) et des modèles fondationnels récents (**TabICLv2**, **Kumo Tabular Small**).

## Protocole

- **Découpage** : 80 % développement (39 116 annonces) / 20 % test final intact (9 779 annonces), `random_state=42`.
- **Anti-leakage** : filtrage des valeurs extrêmes (`price > 0`, `<= p99`, `minimum_nights <= p99`) et ajustement du prétraitement (imputation, standardisation, one-hot, TF-IDF + SVD 30 composantes sur `name`) calculés uniquement sur l'entraînement de chaque pli. Le test final conserve toutes ses observations, valeurs extrêmes comprises.
- **Sélection** : pilote 3-fold sur 5 000 annonces (10 modèles supervisés + référence médiane), puis passage à l'échelle sur les 38 358 annonces d'entraînement filtrées. **TabICLv2** (meilleur au pilote : 57,45 $ MAE) dépassant une heure sur le train complet, l'évaluation finale a été basculée vers **Kumo Tabular Small** (in-context learning pré-entraîné, 2 estimateurs).

## Résultats clés (test final — 9 779 annonces)

| Modèle | Variables | MAE (USD) | RMSE (USD) | R² | Temps mesuré |
|---|---|---:|---:|---:|---|
| **Kumo Tabular Small** (`n_estimators=2`) | 10 tabulaires | **50,08** | 190,98 | 0,176 | 28,6 s prédiction (MPS) |
| **HistGradientBoosting** (référence comparable) | 10 tabulaires | 54,58 | 190,76 | 0,177 | 2,2 s fit + prédiction (CPU) |
| **HistGradientBoosting** (complet, défaut) | 10 tabulaires + `name` (TF-IDF/SVD) | 52,63 | 189,35 | 0,190 | 2,3 s fit / 0,02 s prédiction (CPU) |
| **HistGradientBoosting** (optimisé `RandomizedSearchCV`) | 10 tabulaires + `name` (TF-IDF/SVD) | 52,33 | **189,19** | **0,191** | Régularisé (`l2=10.0`, `lr=0.03`) |

### Aperçu visuel

![Prédictions vs médiane observée par catégorie](figures/inference_categories.png)

![Importance des variables par permutation (HGB complet)](figures/feature_importance.png)

### Pourquoi Kumo gagne en MAE (-4,50 $) mais pas en RMSE / R² ?

- **L1 (médiane) vs L2 (moyenne)** : Kumo retourne une distribution de **999 quantiles**. L'estimation ponctuelle retenue est la **médiane** (indice `499`), qui est l'estimateur optimal pour la perte **L1 (MAE)**.
- À l'inverse, `HistGradientBoostingRegressor` optimise par défaut la perte **L2 (MSE)** et prédit l'espérance conditionnelle, mécaniquement favorisée sur **RMSE** et **R²** face à une distribution de prix fortement asymétrique à droite.
- **Compromis opérationnel** : Kumo améliore sensiblement l'erreur médiane typique mais reste ~13× plus lent que HGB et n'exploite pas directement le texte libre (`name`).

## Lancer la démo

```bash
# Depuis la racine du dépôt (avec l'environnement virtuel du projet)
pip install -r requirements.txt
python HAMADOUCHE_YACINE.py
```

Le script s'exécute sans réentraînement : il charge les benchmarks CSV sauvegardés, prédit 3 annonces NYC contrastées (Brooklyn/Williamsburg, Manhattan/Midtown, Bronx/Fordham) avec Kumo et HGB, et vérifie les invariants de base (déterminisme, positivité, cohérence de prix).

### Utilisation en module Python

```python
from HAMADOUCHE_YACINE import predict_price, predict_price_hgb

prix_kumo = predict_price(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
    latitude=40.722825,
    longitude=-73.95551,
)

prix_hgb = predict_price_hgb(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
    latitude=40.722825,
    longitude=-73.95551,
)
```

## Structure du dossier

```text
Airbnb-NYC-ML/
├── HAMADOUCHE_YACINE.py          # API d'inférence (Kumo & HGB) + démo CLI
├── HAMADOUCHE_YACINE.pdf         # Rapport final compilé (8 pages)
├── README.md                     # Présentation du projet
├── requirements.txt              # Dépendances Python exactes
├── Brewfile                      # Dépendances système (pandoc, tectonic)
├── data/
│   └── AB_NYC_2019.csv           # Jeu de données Airbnb NYC 2019
├── notebooks/
│   └── HAMADOUCHE_YACINE_notebook.ipynb # EDA, benchmarks 10 modèles, tuning, diagnostic, e-means
├── figures/                      # 8 graphiques haute résolution (PNG)
├── results/                      # CSV des benchmarks, diagnostics et prédictions
├── report/
│   ├── rapport.md                # Source Markdown du rapport
│   └── generer_rapport.sh        # Compilation reproductible (`bash report/generer_rapport.sh`)
├── models/                       # Artefacts `.joblib` locaux (ignorés par .gitignore)
└── docs/                         # Énoncé & fiche de soutenance locaux (ignorés par .gitignore)
```
