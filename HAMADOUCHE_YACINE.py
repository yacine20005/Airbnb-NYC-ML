from functools import lru_cache
from pathlib import Path
import time

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
MODEL_HGB_PATH = MODELS_DIR / "modele_hist_gradient_boosting_airbnb.joblib"
KUMO_CONTEXT_PATH = MODELS_DIR / "modele_kumo_contexte_airbnb.joblib"

EXPECTED_QUANTILES = 999
MEDIAN_QUANTILE_IDX = 499
KUMO_NUM_ESTIMATORS = 2
KUMO_SEED = 42

KUMO_FEATURE_COLUMNS = [
    "latitude",
    "longitude",
    "minimum_nights",
    "number_of_reviews",
    "reviews_per_month",
    "calculated_host_listings_count",
    "availability_365",
    "neighbourhood_group",
    "neighbourhood",
    "room_type",
]


@lru_cache(maxsize=1)
def _load_hgb_model() -> dict:
    if not MODEL_HGB_PATH.exists():
        raise FileNotFoundError(f"HGB model artifact not found: {MODEL_HGB_PATH}")
    return joblib.load(MODEL_HGB_PATH)


@lru_cache(maxsize=1)
def _load_kumo_bundle():
    import sdm
    import torch

    if not KUMO_CONTEXT_PATH.exists():
        raise FileNotFoundError(f"Kumo context artifact not found: {KUMO_CONTEXT_PATH}")

    context = joblib.load(KUMO_CONTEXT_PATH)
    stypes = sdm.infer_stypes(context)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = sdm.models.KumoTabular(task="regression", size="small", device=device)
    return model, context, stypes, device


def _validate_inputs(
    latitude: float,
    longitude: float,
    minimum_nights: int,
    number_of_reviews: int,
    reviews_per_month: float,
    calculated_host_listings_count: int,
    availability_365: int,
) -> None:
    if not (-90.0 <= latitude <= 90.0) or not (-180.0 <= longitude <= 180.0):
        raise ValueError("Invalid geographic coordinates.")
    if minimum_nights < 1:
        raise ValueError("minimum_nights must be >= 1.")
    if number_of_reviews < 0 or reviews_per_month < 0:
        raise ValueError("Review counts must be non-negative.")
    if calculated_host_listings_count < 1:
        raise ValueError("calculated_host_listings_count must be >= 1.")
    if not (0 <= availability_365 <= 365):
        raise ValueError("availability_365 must be between 0 and 365.")


def _predict_kumo_batch(listings: pd.DataFrame) -> list[float]:
    import sdm
    import torch

    model, context, stypes, device = _load_kumo_bundle()
    queries = listings[KUMO_FEATURE_COLUMNS].copy()
    queries["price"] = float("nan")

    combined = pd.concat([context, queries], ignore_index=True)
    table = sdm.TableTensor.from_pandas(df=combined, stypes=stypes, device=device)

    n_ctx = len(context)
    generator = torch.Generator(device=device).manual_seed(KUMO_SEED)
    with torch.inference_mode():
        output = model(
            x_context=table[:n_ctx].drop_columns("price"),
            y_context=table[:n_ctx, "price"],
            x_query=table[n_ctx:].drop_columns("price"),
            num_estimators=KUMO_NUM_ESTIMATORS,
            generator=generator,
        )

    quantiles = output.numerical
    if quantiles.shape[-1] != EXPECTED_QUANTILES:
        raise ValueError(
            f"Unexpected Kumo output shape: {tuple(quantiles.shape)} "
            f"(expected {EXPECTED_QUANTILES} quantiles)."
        )

    medians = quantiles[..., MEDIAN_QUANTILE_IDX].detach().cpu().reshape(-1).tolist()
    return [float(price) for price in medians]


def predict_price(
    *,
    name: str = "",
    latitude: float = 40.722825,
    longitude: float = -73.95551,
    minimum_nights: int = 2,
    number_of_reviews: int = 5,
    reviews_per_month: float = 0.38,
    calculated_host_listings_count: int = 1,
    availability_365: int = 44,
    neighbourhood_group: str = "Brooklyn",
    neighbourhood: str = "Williamsburg",
    room_type: str = "Entire home/apt",
) -> float:
    """Predict nightly listing price (USD) with Kumo Tabular Small (median of 999 quantiles).

    `name` is accepted for interface parity with `predict_price_hgb`, though Kumo uses
    only the 10 structured tabular features.
    """
    _ = name
    _validate_inputs(
        latitude=latitude,
        longitude=longitude,
        minimum_nights=minimum_nights,
        number_of_reviews=number_of_reviews,
        reviews_per_month=reviews_per_month,
        calculated_host_listings_count=calculated_host_listings_count,
        availability_365=availability_365,
    )
    listing = pd.DataFrame([{
        "latitude": latitude,
        "longitude": longitude,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": calculated_host_listings_count,
        "availability_365": availability_365,
        "neighbourhood_group": neighbourhood_group,
        "neighbourhood": neighbourhood,
        "room_type": room_type,
    }])
    return _predict_kumo_batch(listing)[0]


def predict_price_hgb(
    *,
    name: str = "",
    latitude: float = 40.722825,
    longitude: float = -73.95551,
    minimum_nights: int = 2,
    number_of_reviews: int = 5,
    reviews_per_month: float = 0.38,
    calculated_host_listings_count: int = 1,
    availability_365: int = 44,
    neighbourhood_group: str = "Brooklyn",
    neighbourhood: str = "Williamsburg",
    room_type: str = "Entire home/apt",
) -> float:
    """Predict nightly listing price (USD) with HistGradientBoostingRegressor.

    Unlike Kumo, the saved HGB pipeline also encodes `name` via TF-IDF + TruncatedSVD.
    """
    _validate_inputs(
        latitude=latitude,
        longitude=longitude,
        minimum_nights=minimum_nights,
        number_of_reviews=number_of_reviews,
        reviews_per_month=reviews_per_month,
        calculated_host_listings_count=calculated_host_listings_count,
        availability_365=availability_365,
    )
    artifact = _load_hgb_model()
    listing = pd.DataFrame([{
        "name": name,
        "latitude": latitude,
        "longitude": longitude,
        "minimum_nights": minimum_nights,
        "number_of_reviews": number_of_reviews,
        "reviews_per_month": reviews_per_month,
        "calculated_host_listings_count": calculated_host_listings_count,
        "availability_365": availability_365,
        "neighbourhood_group": neighbourhood_group,
        "neighbourhood": neighbourhood,
        "room_type": room_type,
    }])
    features = artifact["pretraitement"].transform(listing)
    return float(artifact["modele"].predict(features)[0])


def _print_csv_section(title: str, filename: str, columns: list[str] | None = None) -> None:
    path = RESULTS_DIR / filename
    if not path.exists():
        return
    df = pd.read_csv(path)
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    print(f"\n=== {title} ({filename}) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def _run_demo() -> None:
    start_time = time.perf_counter()

    _print_csv_section(
        "3-fold pilot benchmark (5,000 listings)",
        "comparaison_modeles_pilote.csv",
        ["modèle", "MAE", "RMSE", "R²", "temps_s"],
    )
    _print_csv_section(
        "Overfitting diagnostic (Train vs CV vs Test)",
        "diagnostic_surapprentissage.csv",
    )
    _print_csv_section(
        "Final test evaluation — Full HGB (with TF-IDF)",
        "evaluation_test_finale.csv",
        ["modèle", "annonces_entraînement", "annonces_test", "MAE", "RMSE", "R²"],
    )
    _print_csv_section(
        "Final test evaluation — Kumo vs HGB (10 shared features)",
        "evaluation_kumo_test.csv",
        ["modèle", "n_estimators", "MAE", "RMSE", "R²", "temps_prediction_test_s", "device"],
    )

    examples = [
        (
            "Brooklyn / Williamsburg (Private room)",
            dict(
                name="Sunny private room near Bedford Ave",
                neighbourhood_group="Brooklyn",
                neighbourhood="Williamsburg",
                room_type="Private room",
                latitude=40.722825,
                longitude=-73.95551,
                minimum_nights=2,
                number_of_reviews=12,
                reviews_per_month=0.8,
                calculated_host_listings_count=1,
                availability_365=60,
            ),
        ),
        (
            "Manhattan / Midtown (Entire home/apt)",
            dict(
                name="Modern 1BR apartment in Midtown Manhattan",
                neighbourhood_group="Manhattan",
                neighbourhood="Midtown",
                room_type="Entire home/apt",
                latitude=40.7549,
                longitude=-73.9840,
                minimum_nights=2,
                number_of_reviews=25,
                reviews_per_month=1.4,
                calculated_host_listings_count=1,
                availability_365=120,
            ),
        ),
        (
            "Bronx / Fordham (Shared room)",
            dict(
                name="Budget shared room near subway",
                neighbourhood_group="Bronx",
                neighbourhood="Fordham",
                room_type="Shared room",
                latitude=40.8615,
                longitude=-73.8906,
                minimum_nights=3,
                number_of_reviews=3,
                reviews_per_month=0.2,
                calculated_host_listings_count=1,
                availability_365=180,
            ),
        ),
    ]

    print("\nRunning live Kumo + HGB inference...", flush=True)

    # Single batched Kumo forward pass (+ duplicate of first example to verify determinism)
    kumo_batch_df = pd.DataFrame([params for _, params in examples] + [examples[0][1]])
    kumo_preds_all = _predict_kumo_batch(kumo_batch_df)
    kumo_preds = kumo_preds_all[: len(examples)]
    kumo_repeat = kumo_preds_all[-1]

    hgb_preds = [predict_price_hgb(**params) for _, params in examples]
    hgb_repeat = predict_price_hgb(**examples[0][1])

    print("\n=== Live inference (3 NYC listings) ===")
    rows = [
        {"Listing": label, "Kumo ($/night)": p_kumo, "HGB ($/night)": p_hgb}
        for (label, _), p_kumo, p_hgb in zip(examples, kumo_preds, hgb_preds)
    ]
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    assert kumo_preds[0] == kumo_repeat, "Kumo prediction is not deterministic"
    assert hgb_preds[0] == hgb_repeat, "HGB prediction is not deterministic"
    assert all(price > 0 for price in kumo_preds + hgb_preds), "Predicted price must be > 0"
    assert kumo_preds[1] > kumo_preds[2], "Kumo: Manhattan Entire home <= Bronx Shared room"
    assert hgb_preds[1] > hgb_preds[2], "HGB: Manhattan Entire home <= Bronx Shared room"

    elapsed = time.perf_counter() - start_time
    print(f"\n[OK] 5/5 smoke assertions passed in {elapsed:.2f} s.")


if __name__ == "__main__":
    _run_demo()
