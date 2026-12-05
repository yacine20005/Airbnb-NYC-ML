# Predicting Airbnb Listing Prices in New York City

**Yacine Hamadouche** · Machine Learning Project

## Abstract

The goal of this project is to estimate the nightly price (`price`) of an Airbnb listing in New York City from its geographic, descriptive, and textual attributes (`AB_NYC_2019.csv`, 48,895 listings). I built a leakage-free pipeline, compared ten supervised models in 3-fold cross-validation on a pilot subset, diagnosed the bias-variance trade-off, and tuned **Histogram Gradient Boosting (HGB)** using `RandomizedSearchCV`. In parallel, I evaluated a recent pre-trained tabular foundation model, **Kumo Tabular Small**, via in-context inference.

On the **9,779 test listings** (unfiltered), **Kumo Tabular Small** achieves an **MAE of \$50.08** compared to **\$54.58** for HGB on the same ten structured features, and **\$52.33** for the **full tuned HGB** incorporating listing titles via TF-IDF + SVD. Kumo clearly wins on MAE because it predicts the median of its quantile distribution ($L_1$ loss), whereas tuned HGB retains the best RMSE (**\$189.19**) and R² (**0.191**) while running roughly 13× faster.

---

## 1. Data and Exploratory Data Analysis (EDA)

The `AB_NYC_2019.csv` dataset brings together **48,895 NYC listings** published in 2019, described by **16 columns** (coordinates, borough, neighborhood, room type, title `name`, annual availability, minimum nights, and review history). Up front, I split the data into **80% training** (39,116 listings) and **20% test** (9,779 listings) with `random_state=42`.

On the training set, the price distribution is strongly right-skewed: the **median is \$107** (\$106 on the full dataset), the **mean reaches \$153.75**, the 99th percentile sits at **\$799**, and a handful of listings reach up to \$10,000. Two features immediately structure pricing:

- **Room type (`room_type`)**: an *Entire home/apt* (n = 20,380) rents for a median of **\$160**, compared to **\$70** for a *Private room* (n = 17,817) and **\$45** for a *Shared room* (n = 919).
- **Borough (`neighbourhood_group`)**: **Manhattan** leads at a median of **\$150** (n = 17,380), followed by **Brooklyn** at **\$90** (n = 16,096), **Queens** at **\$75** (n = 4,482), **Staten Island** at **\$75** (n = 294), and the **Bronx** at **\$65** (n = 864).

![Price distribution (zoomed $\le$ \$799) and price by borough on the training set.](../figures/eda_price_and_boroughs.png){ width=96% }

At the neighborhood level, filtering on a minimum sample size ($n \ge 30$) is essential to avoid small-sample bias (without filtering, Fort Wadsworth ranks first at \$800 with a single listing). Among representative neighborhoods, the **top 10 are 100% located in Manhattan**: **Tribeca (\$281, n = 144)**, **NoHo (\$225, n = 57)**, **Flatiron District (\$225, n = 62)**, **Midtown (\$206, n = 1,253)**, **Financial District (\$200, n = 609)**, **West Village (\$200, n = 621)**, **Chelsea (\$199, n = 880)**, **Battery Park City (\$199, n = 59)**, **SoHo (\$198, n = 283)**, and **Greenwich Village (\$196, n = 308)**. The map below confirms this spatial gradient centered on Lower/Midtown Manhattan and the western Brooklyn waterfront, while direct linear correlations with `price` remain modest (anticipating the value of non-linear models).

![Geographic map of NYC prices and correlation matrix of numerical features.](../figures/eda_nyc_map_and_correlations.png){ width=94% }

---

## 2. Data Preparation, Anti-Leakage, and Protocol

### Outlier Filtering and Preprocessing

To prevent a few extreme rates or long-term stays from distorting training, I filter only the training set (and each training fold during cross-validation) using three thresholds computed exclusively on the training split: `price > 0` (**9 zero-price listings**), `price <= p99` (**\$799**), and `minimum_nights <= p99` (**50 nights**). In total, **758 listings are excluded (1.94%)** and **38,358 listings** are retained. The test set remains strictly untouched, extreme values included.

Identifier columns `id`, `host_id`, and `host_name`, as well as the raw date `last_review`, are dropped. Feature preprocessing then follows two core rules:

- **`reviews_per_month`**: missing values correspond exactly to listings with zero reviews (`number_of_reviews == 0`). I therefore impute them to **0** in HGB and all standard scikit-learn pipelines. In the saved context for **Kumo Tabular Small**, `NaN` values are kept natively because the pre-trained model handles missing values internally.
- **Encoding and text**: numerical features are imputed and standardized (`StandardScaler`), categorical features are one-hot encoded (`OneHotEncoder(handle_unknown="ignore")`), and the title `name` is transformed with **TF-IDF** and compressed into **30 components** via `TruncatedSVD`. The entire `ColumnTransformer` is fitted exclusively on training data.

### Evaluation Metrics

- **MAE** (Mean Absolute Error, in \$): primary metric, directly interpretable in dollars and robust to rare \$10,000 listings.
- **RMSE** (in \$): heavily penalizes large errors on luxury properties.
- **R²**: proportion of explained variance; a negative R² indicates predictions worse than a constant equal to the mean.

---

## 3. Initial Comparison of Ten Models and TabICLv2 Benchmark

To quickly screen ten supervised model families on an identical split, I evaluated all models with 3-fold cross-validation on a **5,000-listing training pilot**, alongside a constant median baseline.

| Model | MAE (USD) | RMSE (USD) | R² | Mean Time / Fold (s) |
|---|---:|---:|---:|---:|
| TabICLv2 | 57.45 | 168.29 | 0.23 | 16.32 |
| Histogram Gradient Boosting | 59.97 | 169.51 | 0.21 | 0.71 |
| MLP | 62.15 | 171.61 | 0.19 | 0.09 |
| Extra Trees | 62.63 | 173.50 | 0.17 | 0.32 |
| TabM | 63.07 | 174.24 | 0.17 | 3.47 |
| Random Forest | 63.22 | 171.87 | 0.19 | 0.96 |
| Ridge | 64.52 | 173.27 | 0.18 | < 0.01 |
| KNN | 67.53 | 175.15 | 0.16 | 0.02 |
| Decision Tree | 75.84 | 191.04 | -0.02 | 0.05 |
| Median Baseline | 83.27 | 195.46 | -0.06 | < 0.01 |
| Linear Regression | 116.81 | 634.66 | -10.82 | 0.01 |

Two findings stand out from this pilot. First, **Linear Regression** collapses to **R² = -10.82** (RMSE \$634.66): unregularized one-hot encoding of roughly 220 neighborhoods across ~3,300 rows per fold creates strong collinearity and unstable weights on rare neighborhoods that blow up on validation folds. As soon as an $L_2$ penalty is added via **Ridge**, R² immediately rebounds to **+0.18** (MAE \$64.52).

Second, **TabICLv2** leads the pilot (MAE \$57.45, beating HGB by \$2.52), but at the cost of a 23× longer runtime. I tested 1, 2, and 4 estimators on the same folds: moving from 1 to 2 estimators improves MAE by only **\$0.17** (\$57.28, RMSE \$167.96, R² 0.23) while doubling runtime (34.44 s/fold), and 4 estimators climb to 81.59 s with no gain (MAE \$57.30). Above all, on the full training set (38,358 rows), TabICLv2 exceeded one hour without completing. One important caveat for the timing comparisons below: TabICLv2 ran here on **single-threaded CPU** (`torch.set_num_threads(1)`), whereas Kumo Tabular Small was able to leverage the Mac's **MPS** GPU.

---

## 4. Overfitting Diagnostics and HGB Tuning

To rigorously diagnose the **bias-variance trade-off**, I compared scores across the **filtered train split ($\le$ p99)**, **3-fold cross-validation (unfiltered)**, and the **final test set (unfiltered)** for the main classical families, then tuned HGB hyperparameters via **`RandomizedSearchCV`** (8 combinations evaluated on the training set; best configuration: `max_iter=250`, `max_leaf_nodes=63`, `min_samples_leaf=20`, `l2_regularization=10.0`, `learning_rate=0.03`).

| Model | MAE Train | MAE CV | MAE Test | RMSE Train | RMSE CV | RMSE Test | R² Train | R² CV | R² Test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge | 48.75 | 65.12 | 59.46 | 77.51 | 235.56 | 195.20 | 0.447 | 0.089 | 0.139 |
| Random Forest | 35.85 | 60.00 | 54.60 | 55.12 | 230.16 | 190.88 | 0.720 | 0.130 | 0.176 |
| HGB (default) | 38.99 | 57.80 | 52.63 | 62.33 | 228.61 | 189.35 | 0.642 | 0.142 | 0.190 |
| **HGB (tuned)** | **37.15** | **57.31** | **52.33** | **59.27** | **228.53** | **189.19** | **0.677** | **0.143** | **0.191** |
| Kumo (10 feat.) | — | 57.49\* | **50.08** | — | 173.56\* | 190.98 | — | 0.173\* | 0.176 |

*\*For Kumo, the CV column corresponds to the 3-fold pilot (5,000 listings); since the model is pre-trained without weight updates, a "train" score is not directly meaningful.*

![Bias-variance diagnostics (Train vs CV vs Test) and regularization effect of RandomizedSearchCV on HGB.](../figures/overfitting_diagnostics.png){ width=96% }

The bias-variance grid cleanly classifies each model:

- **Ridge** suffers from **high bias** (train MAE already high at \$48.75, test at \$59.46): a purely linear model fails to capture non-linear interactions between geographic location and room type.
- **Random Forest** exhibits the **highest variance**: its R² drops from 0.720 on train to 0.176 on test, with a test–train MAE gap of **+\$18.75**.
- **HGB (tuned)** strikes the best balance: combining `l2_regularization=10.0` with a smaller learning rate (`0.03`) and 250 iterations improves over default HGB across all three test metrics: **MAE \$52.63 → \$52.33**, **RMSE \$189.35 → \$189.19**, and **R² 0.190 → 0.191**. A large share of the absolute gap between Train and CV/Test also stems from the protocol itself: the training set is capped at \$799, whereas CV and Test retain luxury listings up to \$10,000.

---

## 5. Error Analysis, Feature Importance, and Model Structure

To understand what the model learns and where it makes mistakes, I generated the four diagnostic plots on the test set.

![Predicted vs actual prices on the test set (Kumo and full HGB).](../figures/predictions_vs_actual.png){ width=94% }

![Distribution of residuals (actual minus predicted price) on the test set.](../figures/residuals_histogram.png){ width=94% }

The *Predicted vs Actual* scatter plots show solid alignment below \$400, followed by a **clear ceiling above \$600–800**: because the training split is filtered at the 99th percentile (\$799), neither Kumo nor HGB predicts extreme prices in the thousands of dollars. The residual histogram confirms that errors are centered around zero, with a heavy positive right tail driven by those atypical listings—explaining an RMSE near \$190 and an R² around 0.19 despite an MAE of \$50–52.

![Permutation feature importance on full HGB (1,500 test listings, mean MAE degradation).](../figures/feature_importance.png){ width=84% }

Permutation importance on full HGB (measured as mean MAE degradation over 1,500 test listings) quantitatively confirms the EDA: **`room_type` dominates all other features (+\$27.32)**, ahead of **`longitude` (+\$7.44)**, **`availability_365` (+\$5.55)**, and **`minimum_nights` (+\$5.39)**. Notably, **the title `name` (TF-IDF + SVD) ranks 5th (+\$5.36)**, ahead of `latitude` (+\$4.90), `neighbourhood` (+\$1.66), and `number_of_reviews` (+\$1.58). Keywords such as *luxury*, *penthouse*, *loft*, or *studio* therefore provide real predictive signal that tabular features alone cannot replace.

![Diagram of the preprocessing pipeline and a representative decision tree from the model.](../figures/model_architecture.png){ width=90% }

---

## 6. Pre-Trained Challenger: Kumo Tabular Small vs HGB

**Kumo Tabular Small** is a pre-trained tabular foundation model: rather than fitting weights on Airbnb, we pass the labeled training listings as in-context examples and it outputs a **999-quantile** distribution for each query listing. To compare Kumo and HGB on a strictly identical footing, both use the **exact same 10 structured features** (7 numerical and 3 categorical, excluding `name`).

On the 3-fold pilot, Kumo with 2 estimators achieves an MAE of **\$57.49** (RMSE \$173.56, R² 0.173, 0.74 s/fold) versus **\$57.45** with 8 estimators (RMSE \$173.54, R² 0.173, 2.60 s/fold) and **\$62.54** for HGB on the same features (RMSE \$171.89, R² 0.190, 1.23 s/fold). Because 8 estimators yielded only a **\$0.04** improvement for 3.5× the runtime, I selected **2 estimators** for the final evaluation over the full 38,358-listing context.

| Model (test evaluation, n = 9,779) | Features | MAE (USD) | RMSE (USD) | R² | Measured Time |
|---|---|---:|---:|---:|---|
| **Kumo Tabular Small (2 est.)** | 10 tabular | **50.08** | 190.98 | 0.176 | 28.59 s (prediction, MPS) |
| HGB (shared features) | 10 tabular | 54.58 | 190.76 | 0.177 | 2.22 s (fit + prediction, CPU) |
| **HGB tuned (full)** | 10 + `name` TF-IDF | 52.33 | **189.19** | **0.191** | ~16.6 s / CV fold (fit), < 0.1 s (pred., CPU) |

**Why does Kumo gain \$4.50 in MAE while trailing slightly in RMSE (+\$0.22) and R² (-0.001) against HGB on the same features?** The reason is mathematical: to turn Kumo's 999 quantiles into a point estimate, I extract the **median** (0.50 quantile, index `499`). The conditional median is the exact minimizer of the **$L_1$ loss (MAE)**. Conversely, `HistGradientBoostingRegressor` minimizes squared error by default (**MSE, $L_2$ loss**), whose optimum is the **conditional mean**, directly favoring RMSE and R². On a strongly right-skewed price distribution, the mean sits systematically above the median—giving Kumo a structural edge on MAE and a slight disadvantage on RMSE.

---

## 7. Category-Level Inference and Prediction Script

Comparing category-level median predictions on the test set directly illustrates this contrast between an $L_1$ estimator (Kumo) and an $L_2$ estimator (HGB).

![Comparison of median predictions (Kumo and HGB) against observed medians by borough and room type.](../figures/category_inference.png){ width=96% }

In **Manhattan**, the observed median is **\$149**: Kumo predicts **\$150.2** (+\$1.2 gap) while HGB predicts **\$163.9** (+\$14.9). The same pattern holds in **Brooklyn** (**\$90** observed vs **\$90.5** for Kumo and **\$102.7** for HGB), **Staten Island** (**\$75** vs **\$75.0** and **\$76.5**), and across room types: *Entire home/apt* (**\$160** vs **\$159.4** Kumo and **\$176.7** HGB) and *Shared room* (**\$49** vs **\$49.2** Kumo and **\$63.1** HGB). Kumo thus tracks the true median of every segment almost identically, whereas HGB targets the conditional mean.

### Using `predict.py`

The script `predict.py` lazily loads saved artifacts (`@lru_cache`), validates input bounds, and exposes `predict_price(...)` (Kumo, fixed seed `42`) as well as `predict_price_hgb(...)`, which reloads the default full HGB artifact (with TF-IDF, MAE \$52.63, trained in 2.34 s) stored on disk. The `name` parameter is accepted by both functions to provide a uniform interface (used by HGB, ignored by Kumo).

```python
from predict import predict_price, predict_price_hgb

kumo_price = predict_price(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
)
hgb_price = predict_price_hgb(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
)
```

In CLI mode (`python predict.py`), the script prints the saved benchmark tables, runs three contrasting live predictions—**Brooklyn / Williamsburg (Private room)**: \$105.88 (Kumo) vs \$84.09 (HGB), **Manhattan / Midtown (Entire home/apt)**: \$245.45 vs \$263.08, **Bronx / Fordham (Shared room)**: \$46.70 vs \$52.16—and verifies five sanity checks (determinism for Kumo and HGB, positivity, and Manhattan > Bronx ordering for both models).

---

## 8. Exploratory Extension: Geographic Clusters (K-Means and e-means)

Alongside the main pipeline, I tested unsupervised geographic feature engineering: clustering `(latitude, longitude)` into 10 centers with **K-Means** or **e-means** (`NumpyEmeans` in FAISS, updated via exponential moving average over 5 epochs [1]) without using `price`, then appending the 10 Euclidean distances to a Random Forest on the 3-fold pilot.

| Random Forest Inputs (3-fold pilot) | MAE (USD) | RMSE (USD) | R² |
|---|---:|---:|---:|
| Original features only | 63.22 | 171.87 | 0.188 |
| Original features + K-Means distances | 62.59 | 171.69 | 0.190 |
| Original features + e-means distances | 62.70 | 171.85 | 0.188 |

The gain remains under one dollar in both cases, and the **\$0.11** difference between K-Means and e-means is inconclusive. Above all, e-means was designed for large-scale, high-dimensional embeddings [1]: this 2D experiment does not reproduce the conditions of the paper. I therefore report this experiment as an honest exploration, intentionally excluded from the final model.

---

## 9. Limitations and Conclusion

Four limitations frame the interpretation of these results: listings date from 2019 (current NYC rates have shifted), random splitting does not simulate future temporal drift, initial exploratory statistics were run on the full file prior to the split (slightly weakening strict test independence), and the presence of unfiltered luxury listings in the test set (combined with missing key attributes such as square footage or bedroom count) mechanically caps R² around 0.19. As an immediate next step, a log transformation of the target (`log(1 + price)`) or training HGB under an $L_1$ objective (`loss="absolute_error"`) would dampen the impact of extreme prices without filtering the 99th percentile.

Ultimately, the study yields two complementary, well-understood models: **Kumo Tabular Small** leads on the primary metric (**MAE = \$50.08**) and accurately recovers median prices across neighborhoods and room types via quantile estimation; **tuned HGB with TF-IDF** remains the most well-rounded operational baseline when prioritizing inference speed (< 0.1 s CPU prediction; ~16.6 s/fold fit vs 2.3 s for default HGB), interpretability (feature importance), and top RMSE/R² (**\$189.19** / **0.191**).

## References

1. Swann Bessa et al., [*e-means: outperforming k-means (in one-tenth the epochs)*](https://arxiv.org/abs/2611.09501), arXiv:2611.09501, 2026. Implementation: [`NumpyEmeans` in FAISS](https://github.com/facebookresearch/faiss/tree/main/contrib/e_means).
2. Scikit-learn, [HistGradientBoostingRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), and [KMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html).
3. [Kumo Tabular, `structured-data-models` library](https://pypi.org/project/structured-data-models/).
4. TabICLv2, [package documentation](https://pypi.org/project/tabicl/) and [paper](https://arxiv.org/abs/2602.11139).
5. TabArena, [tabular model benchmark leaderboard (Hugging Face Spaces)](https://huggingface.co/spaces/TabArena/leaderboard).
