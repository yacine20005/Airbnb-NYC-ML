# Prédire le prix des annonces Airbnb à New York

**Yacine Hamadouche** · Projet de Machine Learning (M1 S7)

## Résumé

L'objectif de ce projet est d'estimer le prix par nuit (`price`) d'une annonce Airbnb à New York à partir de ses caractéristiques géographiques, descriptives et textuelles (`AB_NYC_2019.csv`, 48 895 annonces). J'ai mis en place un pipeline anti-fuite complet, comparé dix modèles supervisés sur un pilote à trois plis, diagnostiqué le compromis biais-variance puis optimisé **Histogram Gradient Boosting (HGB)** par `RandomizedSearchCV`. En parallèle, j'ai évalué un modèle tabulaire pré-entraîné récent, **Kumo Tabular Small**, en inférence contextuelle.

Sur les **9 779 annonces du jeu de test** (non filtré), **Kumo Tabular Small** atteint une **MAE de 50,08 $** contre **54,58 $** pour HGB sur les mêmes dix variables structurées, et **52,33 $** pour le **HGB optimisé complet** intégrant le titre via TF-IDF + SVD. Kumo l'emporte nettement en MAE car il prédit la médiane de sa distribution de quantiles (norme $L_1$), tandis que HGB optimisé conserve les meilleurs RMSE (**189,19 $**) et R² (**0,191**) et reste environ 13 fois plus rapide.

---

## 1. Données et analyse exploratoire (EDA)

Le jeu de données `AB_NYC_2019.csv` rassemble **48 895 annonces** new-yorkaises publiées en 2019 décrites par **16 colonnes** (localisation, arrondissement, quartier, type de logement, titre `name`, disponibilité annuelle, durée minimale et historique d'avis). Dès le départ, je sépare les données en **80 % entraînement** (39 116 annonces) et **20 % test** (9 779 annonces) avec `random_state=42`.

Sur l'ensemble d'entraînement, la distribution des prix est fortement asymétrique à droite : la **médiane vaut 107 $** (106 $ sur le jeu complet), la **moyenne atteint 153,75 $**, le 99e percentile se situe à **799 $** et quelques annonces montent jusqu'à 10 000 $. Deux variables structurent immédiatement les tarifs :

- **Le type de logement (`room_type`)** : un logement entier (*Entire home/apt*, n = 20 380) se loue **160 $** en médiane, contre **70 $** pour une chambre privée (*Private room*, n = 17 817) et **45 $** pour une chambre partagée (*Shared room*, n = 919).
- **L'arrondissement (`neighbourhood_group`)** : **Manhattan** domine à **150 $** en médiane (n = 17 380), suivi de **Brooklyn** à **90 $** (n = 16 096), **Queens** à **75 $** (n = 4 482), **Staten Island** à **75 $** (n = 294) et le **Bronx** à **65 $** (n = 864).

![Distribution des prix (zoom $\le$ 799 \$) et prix par arrondissement sur le jeu d'entraînement.](../figures/eda_prix_et_arrondissements.png){ width=96% }

À l'échelle des quartiers, filtrer sur un effectif minimal ($n \ge 30$) est indispensable pour éviter le biais des petits effectifs (sans filtre, Fort Wadsworth apparaît en tête à 800 $ avec une seule annonce). Sur les quartiers représentatifs, le **top 10 est à 100 % situé à Manhattan** : **Tribeca (281 $, n = 144)**, **NoHo (225 $, n = 57)**, **Flatiron District (225 $, n = 62)**, **Midtown (206 $, n = 1 253)**, **Financial District (200 $, n = 609)**, **West Village (200 $, n = 621)**, **Chelsea (199 $, n = 880)**, **Battery Park City (199 $, n = 59)**, **SoHo (198 $, n = 283)** et **Greenwich Village (196 $, n = 308)**. La carte ci-dessous confirme ce gradient spatial centré sur Lower/Midtown Manhattan et la rive ouest de Brooklyn, tandis que les corrélations linéaires directes avec `price` restent modestes (ce qui anticipe l'intérêt des modèles non linéaires).

![Carte géographique des prix à New York et matrice de corrélations des variables numériques.](../figures/eda_carte_nyc_et_correlations.png){ width=94% }

---

## 2. Préparation, anti-fuite et protocole

### Filtrage des valeurs extrêmes et prétraitement

Pour éviter que quelques tarifs aberrants ou séjours longue durée ne déforment l'apprentissage, je filtre uniquement le jeu d'entraînement (et chaque pli d'entraînement en validation croisée) selon trois règles calculées sur le train : `price > 0` (**9 annonces nulles**), `price <= p99` (**799 $**) et `minimum_nights <= p99` (**50 nuits**). Au total, **758 annonces sont écartées (1,94 %)** et **38 358 annonces** sont conservées. Le jeu de test reste strictement intact, valeurs extrêmes comprises.

Les identifiants `id`, `host_id` et `host_name` ainsi que la date brute `last_review` sont exclus. Le traitement des variables suit ensuite deux principes précis :

- **`reviews_per_month`** : les valeurs manquantes correspondent exactement aux annonces sans avis (`number_of_reviews == 0`). Je les impute donc à **0** dans HGB et dans tous les pipelines scikit-learn classiques. Dans le contexte sauvegardé pour **Kumo Tabular Small**, les `NaN` sont conservés nativement car le modèle pré-entraîné gère les valeurs manquantes en interne.
- **Encodage et texte** : les variables numériques sont imputées et standardisées (`StandardScaler`), les variables catégorielles encodées en one-hot (`OneHotEncoder(handle_unknown="ignore")`), et le titre `name` transformé par **TF-IDF** puis compressé en **30 composantes** par `TruncatedSVD`. L'ensemble du `ColumnTransformer` est ajusté exclusivement sur les données d'entraînement.

### Métriques d'évaluation

- **MAE** (erreur absolue moyenne, en $) : métrique principale, directement interprétable en dollars et robuste aux rares annonces à 10 000 $.
- **RMSE** (en $) : pénalise fortement les gros écarts sur les logements de luxe.
- **R²** : proportion de variance expliquée ; un R² négatif indique des prédictions pires qu'une constante égale à la moyenne.

---

## 3. Comparaison initiale des dix modèles et essai de TabICLv2

Pour balayer rapidement dix familles supervisées avec un même découpage, j'ai évalué tous les modèles en validation croisée 3 plis sur un pilote de **5 000 annonces du train**, accompagné d'une référence constante à la médiane.

| Modèle | MAE (USD) | RMSE (USD) | R² | Temps moyen / pli (s) |
|---|---:|---:|---:|---:|
| TabICLv2 | 57,45 | 168,29 | 0,23 | 16,32 |
| Histogram Gradient Boosting | 59,97 | 169,51 | 0,21 | 0,71 |
| MLP | 62,15 | 171,61 | 0,19 | 0,09 |
| Extra Trees | 62,63 | 173,50 | 0,17 | 0,32 |
| TabM | 63,07 | 174,24 | 0,17 | 3,47 |
| Forêt aléatoire | 63,22 | 171,87 | 0,19 | 0,96 |
| Ridge | 64,52 | 173,27 | 0,18 | < 0,01 |
| KNN | 67,53 | 175,15 | 0,16 | 0,02 |
| Arbre de décision | 75,84 | 191,04 | -0,02 | 0,05 |
| Référence médiane | 83,27 | 195,46 | -0,06 | < 0,01 |
| Régression linéaire | 116,81 | 634,66 | -10,82 | 0,01 |

Deux constats ressortent de ce pilote. D'abord, la **Régression Linéaire** s'effondre à **R² = -10,82** (RMSE 634,66 $) : l'encodage one-hot d'environ 220 quartiers sans régularisation sur ~3 300 lignes par pli crée une forte colinéarité et des poids instables sur les quartiers rares, qui explosent en validation. Dès que l'on ajoute une pénalité $L_2$ avec **Ridge**, le R² repasse immédiatement à **+0,18** (MAE 64,52 $).

Ensuite, **TabICLv2** prend la tête du pilote (MAE 57,45 $, soit 2,52 $ de mieux que HGB), mais au prix d'un temps 23 fois plus long. J'ai testé 1, 2 et 4 estimateurs sur les mêmes plis : passer de 1 à 2 estimateurs ne gagne que **0,17 $** de MAE (57,28 $, RMSE 167,96 $, R² 0,23) en doublant le temps (34,44 s/pli), et 4 estimateurs montent à 81,59 s sans gain (MAE 57,30 $). Surtout, sur l'ensemble du train (38 358 lignes), TabICLv2 a dépassé une heure sans aboutir. Précision importante pour la comparaison de temps qui suit : TabICLv2 tournait ici sur **CPU mono-thread** (`torch.set_num_threads(1)`), alors que Kumo Tabular Small a pu exploiter le GPU **MPS** du Mac.

---

## 4. Diagnostic de surapprentissage et optimisation de HGB

Pour appliquer rigoureusement le diagnostic **Biais-Variance** vu en cours, j'ai comparé les scores sur le **train filtré ($\le$ p99)**, en **validation croisée 3 plis (non filtrée)** et sur le **test final (non filtré)** pour les principales familles classiques, puis optimisé les hyperparamètres de HGB par **`RandomizedSearchCV`** (8 combinaisons évaluées sur le train, meilleure configuration : `max_iter=250`, `max_leaf_nodes=63`, `min_samples_leaf=20`, `l2_regularization=10.0`, `learning_rate=0.03`).

| Modèle | MAE Train | MAE CV | MAE Test | RMSE Train | RMSE CV | RMSE Test | R² Train | R² CV | R² Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge | 48,75 | 65,12 | 59,46 | 77,51 | 235,56 | 195,20 | 0,447 | 0,089 | 0,139 |
| Forêt aléatoire | 35,85 | 60,00 | 54,60 | 55,12 | 230,16 | 190,88 | 0,720 | 0,130 | 0,176 |
| HGB défaut | 38,99 | 57,80 | 52,63 | 62,33 | 228,61 | 189,35 | 0,642 | 0,142 | 0,190 |
| **HGB optimisé** | **37,15** | **57,31** | **52,33** | **59,27** | **228,53** | **189,19** | **0,677** | **0,143** | **0,191** |
| Kumo (10 var.) | — | 57,49\* | **50,08** | — | 173,56\* | 190,98 | — | 0,173\* | 0,176 |

*\*Pour Kumo, la colonne CV correspond au pilote 3 plis (5 000 annonces) ; le modèle étant pré-entraîné sans ajustement de poids, un score « train » n'a pas de sens direct.*

![Diagnostic biais-variance (Train vs CV vs Test) et effet de la régularisation par RandomizedSearchCV sur HGB.](../figures/diagnostic_surapprentissage.png){ width=96% }

La grille biais-variance permet de classer clairement chaque modèle :

- **Ridge** souffre d'un **biais élevé** (MAE train déjà haute à 48,75 $, test à 59,46 $) : un modèle purement linéaire capte mal les interactions non linéaires entre position géographique et type de logement.
- **Forêt aléatoire** présente la **variance la plus marquée** : son R² passe de 0,720 sur le train à 0,176 sur le test, avec un écart MAE test–train de **+18,75 $**.
- **HGB optimisé** trouve le meilleur équilibre : la pénalité `l2_regularization=10.0` combinée à un pas d'apprentissage plus fin (`0.03`) et 250 itérations améliore HGB défaut sur les trois métriques test : **MAE 52,63 → 52,33 $**, **RMSE 189,35 → 189,19 $** et **R² 0,190 → 0,191**. Une part importante de l'écart absolu entre Train et CV/Test vient aussi du protocole lui-même : le train est borné à 799 $, alors que CV et Test conservent les logements de luxe jusqu'à 10 000 $.

---

## 5. Analyse des erreurs, importance des variables et structure du modèle

Pour comprendre ce que le modèle apprend et où il se trompe, j'ai produit les quatre diagnostics demandés sur le jeu de test.

![Prédictions vs prix réels sur le jeu de test (Kumo et HGB complet).](../figures/predictions_vs_reel.png){ width=94% }

![Distribution des résidus (prix réel moins prix prédit) sur le jeu de test.](../figures/histogramme_residus.png){ width=94% }

Les nuages *Prédictions vs Réel* montrent un alignement satisfaisant sous 400 $, puis un **plafonnement net au-delà de 600–800 $** : comme le train est filtré au 99e percentile (799 $), ni Kumo ni HGB ne prédisent les tarifs extrêmes à plusieurs milliers de dollars. L'histogramme des résidus confirme que les erreurs sont centrées autour de zéro, mais avec une queue positive liée à ces logements atypiques, ce qui explique un RMSE autour de 190 $ et un R² proche de 0,19 malgré une MAE de 50–52 $.

![Importance des variables par permutation sur HGB complet (1 500 annonces test, dégradation moyenne de la MAE).](../figures/feature_importance.png){ width=84% }

L'importance par permutation sur HGB complet (mesurée en dégradation de MAE sur 1 500 annonces test) confirme quantitativement l'EDA : **`room_type` écrase les autres attributs (+27,32 $)**, devant **`longitude` (+7,44 $)**, **`availability_365` (+5,55 $)** et **`minimum_nights` (+5,39 $)**. Point notable : **le titre `name` (TF-IDF + SVD) arrive en 5e position (+5,36 $)**, devant `latitude` (+4,90 $), `neighbourhood` (+1,66 $) et `number_of_reviews` (+1,58 $). Des mots-clés comme *luxury*, *penthouse*, *loft* ou *studio* apportent donc un signal réel que les variables tabulaires seules ne suffisent pas à remplacer.

![Représentation graphique du pipeline de prétraitement et d'un arbre de décision représentatif du modèle.](../figures/representation_modele.png){ width=90% }

---

## 6. Challenger pré-entraîné : Kumo Tabular Small vs HGB

**Kumo Tabular Small** est un modèle tabulaire fondationnel pré-entraîné : on ne réentraîne pas ses poids sur Airbnb, on lui fournit les annonces étiquetées du train comme contexte et il prédit une distribution de **999 quantiles** pour chaque annonce requête. Pour comparer Kumo et HGB sur une base strictement identique, tous deux utilisent les **10 mêmes variables structurées** (7 numériques et 3 catégorielles, sans le titre `name`).

Sur le pilote 3 plis, Kumo avec 2 estimateurs obtient une MAE de **57,49 $** (RMSE 173,56 $, R² 0,173, 0,74 s/pli) contre **57,45 $** avec 8 estimateurs (RMSE 173,54 $, R² 0,173, 2,60 s/pli) et **62,54 $** pour HGB sur les mêmes variables (RMSE 171,89 $, R² 0,190, 1,23 s/pli). Le gain de 8 estimateurs n'étant que de **0,04 $** pour 3,5 fois plus de temps, j'ai retenu **2 estimateurs** pour l'évaluation finale sur les 38 358 annonces de contexte.

| Modèle (évaluation test, n = 9 779) | Variables | MAE (USD) | RMSE (USD) | R² | Temps mesuré |
|---|---|---:|---:|---:|---|
| **Kumo Tabular Small (2 est.)** | 10 tabulaires | **50,08** | 190,98 | 0,176 | 28,59 s (prédiction, MPS) |
| HGB (variables communes) | 10 tabulaires | 54,58 | 190,76 | 0,177 | 2,22 s (fit + prédiction, CPU) |
| **HGB optimisé (complet)** | 10 + `name` TF-IDF | 52,33 | **189,19** | **0,191** | ~16,6 s / pli CV (fit), < 0,1 s (préd., CPU) |

**Pourquoi Kumo gagne 4,50 $ en MAE mais perd légèrement en RMSE (+0,22 $) et R² (-0,001) face à HGB sur les mêmes variables ?** L'explication est mathématique : pour transformer les 999 quantiles de Kumo en prédiction ponctuelle, j'extrais la **médiane** (quantile 0,50, indice `499`). Or la médiane conditionnelle minimise exactement la **norme $L_1$ (MAE)**. À l'inverse, `HistGradientBoostingRegressor` minimise par défaut l'erreur quadratique (**MSE, norme $L_2$**), dont l'optimum est l'**espérance conditionnelle**, ce qui optimise le RMSE et le R². Sur une distribution de prix fortement asymétrique à droite, l'espérance reste systématiquement au-dessus de la médiane : Kumo est donc mécaniquement avantagé sur la MAE et légèrement pénalisé sur le RMSE.

---

## 7. Inférence par catégorie et script de prédiction

La comparaison des prédictions médianes par catégorie sur le jeu de test illustre directement cette différence entre estimateur $L_1$ (Kumo) et estimateur $L_2$ (HGB).

![Comparaison des prédictions médianes (Kumo et HGB) face à la médiane observée par arrondissement et type de logement.](../figures/inference_categories.png){ width=96% }

Sur **Manhattan**, la médiane observée est de **149 $** : Kumo prédit **150,2 $** (écart +1,2 $) tandis que HGB prédit **163,9 $** (+14,9 $). Le même schéma se répète sur **Brooklyn** (**90 $** observés vs **90,5 $** pour Kumo et **102,7 $** pour HGB), sur **Staten Island** (**75 $** vs **75,0 $** et **76,5 $**), et par type de logement : *Entire home/apt* (**160 $** vs **159,4 $** Kumo et **176,7 $** HGB) et *Shared room* (**49 $** vs **49,2 $** Kumo et **63,1 $** HGB). Kumo colle ainsi presque exactement à la médiane réelle de chaque segment, alors que HGB vise la moyenne conditionnelle.

### Utilisation de `HAMADOUCHE_YACINE.py`

Le script `HAMADOUCHE_YACINE.py` charge les artefacts de façon paresseuse (`@lru_cache`), valide les bornes des entrées et expose `predict_price(...)` (Kumo, graine fixe `42`) ainsi que `predict_price_hgb(...)`, qui recharge l'artefact HGB complet défaut (avec TF-IDF, MAE 52,63 $, entraîné en 2,34 s) sauvegardé sur disque. Le paramètre `name` est accepté par les deux fonctions pour garder une interface uniforme (exploité par HGB, ignoré par Kumo).

```python
from HAMADOUCHE_YACINE import predict_price, predict_price_hgb

prix_kumo = predict_price(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
)
prix_hgb = predict_price_hgb(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
)
```

En mode ligne de commande (`python HAMADOUCHE_YACINE.py`), le script affiche les tableaux sauvegardés, exécute trois prédictions contrastées en direct — **Brooklyn / Williamsburg (Private room)** : 105,88 $ (Kumo) vs 84,09 $ (HGB), **Manhattan / Midtown (Entire home/apt)** : 245,45 $ vs 263,08 $, **Bronx / Fordham (Shared room)** : 46,70 $ vs 52,16 $ — et vérifie cinq tests de cohérence (déterminisme Kumo et HGB, positivité, ordre Manhattan > Bronx pour les deux modèles).

---

## 8. Ouverture exploratoire : groupes géographiques (K-Means et e-means)

En complément du pipeline principal, j'ai testé une création de variables géographiques non supervisées : regrouper `(latitude, longitude)` en 10 centres par **K-Means** ou par **e-means** (`NumpyEmeans` dans FAISS, mise à jour par moyenne mobile exponentielle sur 5 époques [1]) sans utiliser `price`, puis ajouter les 10 distances euclidiennes aux entrées d'une forêt aléatoire sur le pilote 3 plis.

| Entrées de la forêt aléatoire (pilote 3 plis) | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Variables initiales seules | 63,22 | 171,87 | 0,188 |
| Variables initiales + distances K-Means | 62,59 | 171,69 | 0,190 |
| Variables initiales + distances e-means | 62,70 | 171,85 | 0,188 |

Le gain reste inférieur au dollar dans les deux cas, et l'écart de **0,11 $** entre K-Means et e-means n'est pas concluant. Surtout, e-means a été conçu pour des embeddings haute dimension à grande échelle [1] : cet essai en 2D ne reproduit pas les conditions de l'article. Je garde donc cette expérience comme une ouverture honnête, volontairement écartée du modèle final.

---

## 9. Limites et conclusion

Quatre limites encadrent l'interprétation de ces résultats : les annonces datent de 2019 (les tarifs actuels de NYC ont évolué), le découpage aléatoire ne simule pas une dérive temporelle future, une première exploration descriptive a été menée sur le fichier complet avant le split (ce qui atténue légèrement l'indépendance du test), et la présence d'annonces de luxe non filtrées dans le test (combinée à l'absence d'attributs clés comme la surface ou le nombre de chambres) plafonne mécaniquement le R² autour de 0,19. Comme piste d'amélioration immédiate, une transformation logarithmique de la cible (`log(1 + price)`) ou un entraînement de HGB en perte $L_1$ (`loss="absolute_error"`) permettrait de compresser l'effet des prix extrêmes sans filtrer le 99e centile.

Au final, l'étude débouche sur deux modèles complémentaires et bien compris : **Kumo Tabular Small** s'impose sur la métrique principale (**MAE = 50,08 $**) et restitue fidèlement les prix médians par quartier et type de logement grâce à son estimation par quantiles ; **HGB optimisé avec TF-IDF** reste la référence opérationnelle la plus complète lorsqu'on recherche rapidité d'inférence (< 0,1 s en prédiction CPU ; ~16,6 s/pli en fit contre 2,3 s pour HGB défaut), interprétabilité (importance des variables) et meilleurs RMSE/R² (**189,19 $** / **0,191**).

## Références

1. Swann Bessa et al., [*e-means: outperforming k-means (in one-tenth the epochs)*](https://arxiv.org/abs/2611.09501), arXiv:2611.09501, 2026. Implémentation : [`NumpyEmeans` dans FAISS](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).
2. Scikit-learn, [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html) et [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
3. [Kumo Tabular, bibliothèque `structured-data-models`](https://pypi.org/project/structured-data-models/).
4. TabICLv2, [documentation du paquet](https://pypi.org/project/tabicl/) et [article](https://arxiv.org/abs/2602.11139).
5. TabArena, [classement de référence des modèles tabulaires (Hugging Face Spaces)](https://huggingface.co/spaces/TabArena/leaderboard).
