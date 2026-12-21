# Airbnb NYC Price Prediction

An end-to-end machine learning project that predicts nightly Airbnb listing prices in New York City from location, room characteristics, availability, review history, and listing titles.

**Why this project:** I built a leakage-safe modeling workflow, benchmarked classical and modern tabular approaches, compared loss objectives, and delivered reusable inference for the two strongest models.

> Built with Python, scikit-learn, PyTorch, Kumo Tabular, and TabICL.

[Read the English report](report/report_en.md) | [Download the English PDF](report/report_en.pdf) | [Rapport en français](report/report_fr.md)

---

## Project Highlights

- **48,895 listings** from the Airbnb NYC 2019 dataset
- **Leakage-safe 80/20 split** with 39,116 development listings and 9,779 untouched test listings
- **Outlier handling on training folds only**, preserving the final test set for an honest evaluation
- **10 supervised families compared** with 3-fold cross-validation
- **Randomized hyperparameter tuning** for Histogram Gradient Boosting
- **Pre-trained foundation-model inference** with Kumo Tabular Small
- **Reusable Python API** and CLI demo for live local predictions

## Key Results

The primary success metric is Mean Absolute Error (MAE), measured in US dollars on the 9,779-listing test set.

| Model | Features | MAE | RMSE | R² |
|---|---|---:|---:|---:|
| **Kumo Tabular Small** | 10 structured features | **$50.08** | $190.98 | 0.176 |
| HistGradientBoosting, tuned | 10 structured + listing title | **$52.33** | **$189.19** | **0.191** |
| HistGradientBoosting, default | 10 structured + listing title | $52.63 | $189.35 | 0.190 |
| HistGradientBoosting, shared features | 10 structured features | $54.58 | $190.76 | 0.177 |

**Kumo wins on MAE.** It returns the median from a 999-quantile distribution, making it a strong $L_1$ estimator for typical listing prices.

**Tuned Histogram Gradient Boosting wins on RMSE and R².** It minimizes squared error by default and also uses listing-title text through TF-IDF and 30-component Truncated SVD.

## What This Project Demonstrates

- Exploratory analysis of price distributions, neighborhoods, room types, geography, and correlations
- Strict preprocessing and outlier rules fitted without test or cross-validation leakage
- Numerical, categorical, and text feature engineering
- Classical baselines, nonlinear ensembles, neural networks, and recent tabular foundation models
- Bias-variance and overfitting diagnostics across train, cross-validation, and test sets
- Permutation feature importance and category-level error analysis
- Deterministic, validated local inference with saved model artifacts

## Demo

The demo loads saved artifacts and benchmark files. It does not retrain the models.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py
```

The CLI prints benchmark summaries, compares live predictions for three contrasting NYC listings, and runs five smoke assertions for determinism, positivity, and geographic ordering.

## Python API

```python
from predict import predict_price, predict_price_hgb

listing = {
    "name": "Sunny private room near Bedford Ave",
    "neighbourhood_group": "Brooklyn",
    "neighbourhood": "Williamsburg",
    "room_type": "Private room",
    "latitude": 40.722825,
    "longitude": -73.95551,
    "minimum_nights": 2,
    "number_of_reviews": 12,
    "reviews_per_month": 0.8,
    "calculated_host_listings_count": 1,
    "availability_365": 60,
}

kumo_price = predict_price(**listing)
hgb_price = predict_price_hgb(**listing)

print(f"Kumo: ${kumo_price:.2f}/night")
print(f"HGB:  ${hgb_price:.2f}/night")
```

`predict_price_hgb` uses the listing title. `predict_price` accepts `name` for interface consistency but uses the 10 structured features supported by Kumo.

## Project Structure

```text
.
├── data/
│   └── AB_NYC_2019.csv
├── notebooks/
│   └── airbnb_nyc_price_modeling.ipynb
├── predict.py
├── models/
│   ├── hgb_airbnb.joblib
│   └── kumo_context_airbnb.joblib
├── figures/
├── results/
├── report/
│   ├── report_en.md
│   ├── report_en.pdf
│   ├── report_fr.md
│   ├── report_fr.pdf
│   └── build_report.sh
├── requirements.txt
└── README.md
```

## Reproduce the Analysis

Open [the analysis notebook](notebooks/airbnb_nyc_price_modeling.ipynb) to inspect the EDA, model benchmarks, hyperparameter tuning, diagnostics, and feature engineering.

To rebuild both reports:

```bash
bash report/build_report.sh all
```

The report build requires Pandoc and Tectonic. The PDF report is also included for direct review.

## Visual Summary

<p align="center">
  <img src="figures/category_inference.png" alt="Median predictions by location and room type" width="49%">
  <img src="figures/feature_importance.png" alt="Permutation feature importance" width="49%">
</p>

## Limitations

The source dataset reflects listings published in 2019. The project uses a random split rather than a future-time split, and the test set includes unfiltered luxury listings. It does not include attributes such as square footage or bedroom count, so the reported metrics describe this dataset and feature set rather than current market performance.

## Stack

- **Data:** pandas, NumPy
- **Machine learning:** scikit-learn, PyTorch
- **Tabular models:** TabICL, TabM, Kumo Tabular
- **Visualization:** Matplotlib
- **Serialization:** joblib
- **Reporting:** Pandoc, Tectonic
