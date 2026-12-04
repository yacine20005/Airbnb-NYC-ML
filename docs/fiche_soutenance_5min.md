# Fiche Soutenance — Plan en un coup d'œil

## À ouvrir avant de commencer
- Terminal dans `/Users/yacine/Perso/Airbnb-NYC-ML` (commande prête : `.venv/bin/python HAMADOUCHE_YACINE.py`)
- Notebook `notebooks/HAMADOUCHE_YACINE_notebook.ipynb` (déjà exécuté, 8 graphes visibles)

---

## Plan (dans l'ordre)

1. **Objectif & Données (EDA)**
   - Régression : prédire le prix Airbnb NYC (`48 895` annonces, médiane `106 $` global / `107 $` train)
   - Montrer les graphes EDA : distribution asymétrique, Manhattan (`150 $`) vs Bronx (`65 $`), `Entire home` (`160 $`) vs `Shared` (`45 $`)

2. **Protocole anti-fuite & Prétraitement**
   - Split **80/20 dès le début** (`random_state=42`) → zéro *data leakage*
   - Outliers `p99` (`price > 799 $`, `minimum_nights > 50`, `price <= 0`) retirés **sur le train uniquement** (`1,94 %`), test intact
   - `ColumnTransformer` : `reviews_per_month` → `0` (0 avis), `StandardScaler` (7 numériques), `OneHotEncoder` (3 catégories), `name` en `TF-IDF + TruncatedSVD(30)`

3. **Benchmark 10 modèles & Biais-Variance**
   - Pilote CV 3 plis (5 000 lignes) : `LinearRegression` explose (`R² = -10,82`, one-hot non régularisé) → corrigé par `Ridge` ($L_2$, `+0,18`)
   - `TabICLv2` 1er du pilote (`57,45 $`), mais abandonné sur tout le train (`> 1 h` en CPU)
   - Montrer la **Figure 3 (Train vs CV vs Test)** : `Ridge` = haut biais, `RandomForest` = forte variance (`+18,75 $`), `HGB` = meilleur compromis
   - Régularisation `HGB` par `RandomizedSearchCV` (`l2=10`, `lr=0.03`) → améliore les 3 métriques (`52,33 $` MAE, `189,19 $` RMSE, `0,191` R²)

4. **Lancer la démo live pendant que tu parles**
   - Lancer `.venv/bin/python HAMADOUCHE_YACINE.py` (~25–30 s) pendant que tu commentes Kumo et les figures

5. **Analyse des erreurs & Duel Kumo vs HGB**
   - **Importance par permutation** : `room_type` #1 (`+27,32 $`), `longitude` #2 (`+7,44 $`), `name` TF-IDF #5 (`+5,36 $`)
   - **Kumo Tabular Small** (modèle fondationnel *in-context* sur MPS, 999 quantiles, indice `499` = médiane) : **meilleure MAE (`50,08 $`)** même sans `name`
   - **Pourquoi Kumo gagne MAE et HGB gagne RMSE/R²** : médiane = optimum **$L_1$ (MAE)** vs moyenne/MSE = optimum **$L_2$ (RMSE/R²)** → confirmé visuellement sur la **Figure 8** (médianes par arrondissement/`room_type`)

6. **Résultats live du script + Ouverture & Limites**
   - Montrer la sortie terminal : tableaux CSV + 3 prédictions NYC (`Brooklyn`, `Manhattan`, `Bronx`) + `5/5 smoke assertions`
   - **Ouverture `e-means` (Meta) vs `K-Means`** : 10 distances géo 2D ajoutées à RF → gain `< 1 $` → honnêtement écarté (`e-means` pensé pour haute dimension)
   - **Limites & suite** : données 2019, luxe non filtré + variables absentes (m², chambres) plafonnent R² à `0,19` → piste `log(1 + price)` ou HGB en perte $L_1$

---

## Mémo questions pièges (1 ligne chacune)
- **`499` dans Kumo ?** → Médiane (quantile 50 % sur 999), minimise la MAE ($L_1$).
- **Pourquoi `R² = -10,82` en LinReg ?** → ~220 quartiers one-hot non régularisés ; Ridge ($L_2$) stabilise à `+0,18`.
- **Pourquoi `reviews_per_month` à `0` ?** → Factuel : `NaN` = `0` avis (`number_of_reviews == 0`).
- **Pourquoi `predict_price_hgb()` charge HGB défaut ?** → ~7× plus rapide (`2,3 s` vs `16,6 s/pli`) pour seulement `0,30 $` d'écart.
- **Pourquoi R² ≈ 0,19 ?** → Annonces de luxe dans le test + infos absentes du CSV (surface, chambres, photos).
