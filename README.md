# Predicting Airbnb Listing Prices in New York City

Supervised modeling of nightly listing price (`price`, in USD) on the **Airbnb NYC 2019** dataset (`AB_NYC_2019.csv`, 48,895 listings, 16 features), comparing classical tabular baselines (scikit-learn), tabular deep learning (MLP, TabM), and recent foundation models (**TabICLv2**, **Kumo Tabular Small**).

**Reports:** [English (PDF)](report/report_en.pdf) · [English (Markdown)](report/report_en.md) · [French (PDF)](report/report_fr.pdf) · [French (Markdown)](report/report_fr.md)

## Protocol

- **Split**: 80% development (39,116 listings) / 20% untouched final test set (9,779 listings), `random_state=42`.
- **Anti-leakage**: outlier filtering (`price > 0`, `<= p99`, `minimum_nights <= p99`) and preprocessing fitting (imputation, standardization, one-hot encoding, TF-IDF + 30-component SVD on `name`) are computed strictly on the training split of each fold. The final test set retains all observations, extreme values included.
- **Model selection**: 3-fold pilot across 5,000 listings (10 supervised models + median baseline), followed by scaling up to the 38,358 filtered training listings. Because **TabICLv2** (best on the pilot: \$57.45 MAE) exceeded one hour on the full training set, the final evaluation switched to **Kumo Tabular Small** (pre-trained in-context learning, 2 estimators).

## Key Results (Final Test Set — 9,779 Listings)

| Model | Features | MAE (USD) | RMSE (USD) | R² | Measured Time |
|---|---|---:|---:|---:|---|
| **Kumo Tabular Small** (`n_estimators=2`) | 10 tabular | **50.08** | 190.98 | 0.176 | 28.6 s prediction (MPS) |
| **HistGradientBoosting** (comparable baseline) | 10 tabular | 54.58 | 190.76 | 0.177 | 2.2 s fit + prediction (CPU) |
| **HistGradientBoosting** (full, default) | 10 tabular + `name` (TF-IDF/SVD) | 52.63 | 189.35 | 0.190 | 2.3 s fit / 0.02 s prediction (CPU) |
| **HistGradientBoosting** (tuned `RandomizedSearchCV`) | 10 tabular + `name` (TF-IDF/SVD) | 52.33 | **189.19** | **0.191** | Regularized (`l2=10.0`, `lr=0.03`) |

### Visual Overview

![Predicted vs observed median by category](figures/category_inference.png)

![Permutation feature importance (full HGB)](figures/feature_importance.png)

### Why Does Kumo Win on MAE (-\$4.50) but Not on RMSE / R²?

- **L1 (median) vs L2 (mean)**: Kumo outputs a distribution of **999 quantiles**. The selected point estimate is the **median** (index `499`), which is the optimal estimator for **L1 loss (MAE)**.
- Conversely, `HistGradientBoostingRegressor` minimizes **L2 loss (MSE)** by default and predicts the conditional mean, which is mechanically favored on **RMSE** and **R²** when facing a heavily right-skewed price distribution.
- **Operational trade-off**: Kumo substantially reduces typical median error, but remains ~13× slower than HGB and does not directly exploit free-text titles (`name`).

## Running the Demo

```bash
# From the repository root (using the project's virtual environment)
pip install -r requirements.txt
python predict.py
```

The script runs without retraining: it loads the saved CSV benchmarks, predicts 3 contrasting NYC listings (Brooklyn/Williamsburg, Manhattan/Midtown, Bronx/Fordham) using both Kumo and HGB, and verifies basic invariants (determinism, positivity, and price ordering).

### Using as a Python Module

```python
from predict import predict_price, predict_price_hgb

kumo_price = predict_price(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
    latitude=40.722825,
    longitude=-73.95551,
)

hgb_price = predict_price_hgb(
    name="Sunny private room near Bedford Ave",
    neighbourhood_group="Brooklyn",
    neighbourhood="Williamsburg",
    room_type="Private room",
    latitude=40.722825,
    longitude=-73.95551,
)
```

## Project Structure

```text
Airbnb-NYC-ML/
├── predict.py                    # Inference API (Kumo & HGB) + CLI demo
├── README.md                     # Project overview
├── requirements.txt              # Exact Python dependencies
├── Brewfile                      # System dependencies (pandoc, tectonic)
├── data/
│   └── AB_NYC_2019.csv           # Airbnb NYC 2019 dataset
├── notebooks/
│   └── airbnb_nyc_price_modeling.ipynb # EDA, 10-model benchmarks, tuning, diagnostics, e-means
├── figures/                      # 8 high-resolution charts (PNG)
├── results/                      # Benchmark, diagnostic, and prediction CSVs
├── report/
│   ├── report_en.md              # English report Markdown source
│   ├── report_en.pdf             # Compiled English report (8 pages)
│   ├── report_fr.md              # French report Markdown source
│   ├── report_fr.pdf             # Compiled French report (8 pages)
│   └── build_report.sh           # Reproducible PDF build (`bash report/build_report.sh [en|fr|all]`)
└── models/                       # Local `.joblib` artifacts (ignored by .gitignore)
```
