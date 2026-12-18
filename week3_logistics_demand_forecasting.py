"""Week 3 - Predictive Modeling for Demand Forecasting in Logistics

This project generates a reproducible synthetic logistics-demand dataset, creates
leakage-aware time-series features, compares simple benchmarks with machine
learning models, and exports evaluation tables and visualisations.

Forecast design: rolling one-day-ahead prediction. For each date in the holdout
period, demand observed on previous dates is available to calculate lag features.
This is suitable for a daily reforecasting process; it is not a fixed-origin
90-day forecast made without observing any new demand.

Run:
    pip install pandas numpy matplotlib scikit-learn
    python week3_logistics_demand_forecasting.py
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)

# -----------------------------------------------------------------------------
# 1. Project configuration
# -----------------------------------------------------------------------------
SEED = 42
START_DATE = "2023-01-01"
END_DATE = "2025-12-31"
HOLDOUT_DAYS = 90
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
RAW_DATA_PATH = BASE_DIR / "logistics_daily_demand_synthetic.csv"

HUB_BASE_DEMAND = {
    "North Hub": 132,
    "South Hub": 116,
    "West Hub": 148,
    "East Hub": 94,
}

NUMERIC_FEATURES = [
    "promotion_flag",
    "holiday_flag",
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year",
    "week_of_year",
    "is_weekend",
    "is_month_start",
    "is_month_end",
    "trend_index",
    "annual_sin",
    "annual_cos",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_std_7",
]
CATEGORICAL_FEATURES = ["distribution_center"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


# -----------------------------------------------------------------------------
# 2. Generate a transparent synthetic logistics dataset
# -----------------------------------------------------------------------------
def generate_synthetic_dataset() -> pd.DataFrame:
    """Create daily shipment-order demand for four distribution centres."""
    rng = np.random.default_rng(SEED)
    dates = pd.date_range(START_DATE, END_DATE, freq="D")

    # A small set of event dates is generated once and shared by all hubs.
    # These are illustrative operational events, not a calendar of real holidays.
    promotion_dates = set(
        rng.choice(dates, size=42, replace=False).astype("datetime64[ns]")
    )
    holiday_dates = set(
        rng.choice(dates, size=18, replace=False).astype("datetime64[ns]")
    )

    records: list[dict] = []
    for hub, base in HUB_BASE_DEMAND.items():
        for date in dates:
            day_index = (date - dates[0]).days
            dow = date.dayofweek
            doy = date.dayofyear
            is_promotion = int(date.to_datetime64() in promotion_dates)
            is_holiday = int(date.to_datetime64() in holiday_dates)

            # Weekly operating rhythm: Saturday is moderate and Sunday is lower.
            weekly_factor = [0.94, 1.02, 1.05, 1.07, 1.09, 1.03, 0.72][dow]

            # Smooth annual seasonality and a mild long-term growth trend.
            annual_factor = (
                1.0
                + 0.105 * np.sin(2 * np.pi * (doy - 35) / 365.25)
                + 0.035 * np.cos(4 * np.pi * (doy - 10) / 365.25)
            )
            trend_factor = 1.0 + 0.00022 * day_index

            # A modest uplift in the final quarter and near month-end.
            peak_factor = 1.10 if date.month in (10, 11, 12) else 1.0
            month_end_factor = 1.045 if date.is_month_end else 1.0
            promotion_factor = 1.19 if is_promotion else 1.0
            holiday_factor = 0.76 if is_holiday else 1.0

            noise_factor = rng.normal(loc=1.0, scale=0.065)
            expected_demand = (
                base
                * weekly_factor
                * annual_factor
                * trend_factor
                * peak_factor
                * month_end_factor
                * promotion_factor
                * holiday_factor
                * noise_factor
            )
            demand = max(0, int(round(expected_demand)))

            records.append(
                {
                    "date": date,
                    "distribution_center": hub,
                    "demand_orders": demand,
                    "promotion_flag": is_promotion,
                    "holiday_flag": is_holiday,
                }
            )

    data = pd.DataFrame(records).sort_values(
        ["distribution_center", "date"]
    ).reset_index(drop=True)
    return data


# -----------------------------------------------------------------------------
# 3. Feature engineering (all rolling features use past observations only)
# -----------------------------------------------------------------------------
def create_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Create calendar, lag and rolling features without using future demand."""
    frame = data.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values(["distribution_center", "date"]).reset_index(drop=True)

    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month"] = frame["date"].dt.month
    frame["day_of_month"] = frame["date"].dt.day
    frame["day_of_year"] = frame["date"].dt.dayofyear
    frame["week_of_year"] = frame["date"].dt.isocalendar().week.astype(int)
    frame["is_weekend"] = frame["day_of_week"].isin([5, 6]).astype(int)
    frame["is_month_start"] = frame["date"].dt.is_month_start.astype(int)
    frame["is_month_end"] = frame["date"].dt.is_month_end.astype(int)
    frame["trend_index"] = (frame["date"] - frame["date"].min()).dt.days

    # Cyclical encodings preserve the continuity between the end and start
    # of calendar cycles (for example, December and January).
    frame["annual_sin"] = np.sin(2 * np.pi * frame["day_of_year"] / 365.25)
    frame["annual_cos"] = np.cos(2 * np.pi * frame["day_of_year"] / 365.25)

    grouped = frame.groupby("distribution_center", sort=False)["demand_orders"]
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = grouped.shift(lag)

    # shift(1) is essential: the current day's target must not enter its own
    # rolling average or rolling standard deviation.
    prior_demand = grouped.shift(1)
    frame["rolling_mean_7"] = prior_demand.groupby(
        frame["distribution_center"]
    ).transform(lambda values: values.rolling(window=7, min_periods=7).mean())
    frame["rolling_mean_28"] = prior_demand.groupby(
        frame["distribution_center"]
    ).transform(lambda values: values.rolling(window=28, min_periods=28).mean())
    frame["rolling_std_7"] = prior_demand.groupby(
        frame["distribution_center"]
    ).transform(lambda values: values.rolling(window=7, min_periods=7).std())

    # The first 28 observations at each hub do not have a complete lag window.
    frame = frame.dropna(subset=[
        "lag_1", "lag_7", "lag_14", "lag_28",
        "rolling_mean_7", "rolling_mean_28", "rolling_std_7"
    ]).reset_index(drop=True)
    return frame


# -----------------------------------------------------------------------------
# 4. Metrics and model construction
# -----------------------------------------------------------------------------
def calculate_metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    """Return scale-aware regression metrics, including symmetric MAPE."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    denominator = np.abs(actual_values) + np.abs(predicted_values)
    smape = np.mean(
        np.where(denominator == 0, 0, 2 * np.abs(actual_values - predicted_values) / denominator)
    ) * 100
    return {
        "MAE": mean_absolute_error(actual_values, predicted_values),
        "RMSE": np.sqrt(mean_squared_error(actual_values, predicted_values)),
        "sMAPE (%)": smape,
        "R2": r2_score(actual_values, predicted_values),
    }


def make_model(estimator) -> Pipeline:
    """Build preprocessing + estimator pipeline for mixed feature types."""
    preprocessing = ColumnTransformer(
        transformers=[
            (
                "hub_encoder",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[("preprocessor", preprocessing), ("model", estimator)]
    )


# -----------------------------------------------------------------------------
# 5. Plots and exports
# -----------------------------------------------------------------------------
def save_demand_trend_plot(raw_data: pd.DataFrame) -> None:
    daily = raw_data.groupby("date", as_index=False)["demand_orders"].sum()
    daily["rolling_7"] = daily["demand_orders"].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(daily["date"], daily["demand_orders"], alpha=0.32, linewidth=0.8, label="Daily total")
    ax.plot(daily["date"], daily["rolling_7"], linewidth=2.0, label="7-day moving average")
    ax.set_title("Daily Logistics Demand Across Four Distribution Centres")
    ax.set_xlabel("Date")
    ax.set_ylabel("Shipment orders")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_demand_trend.png", dpi=180)
    plt.close(fig)


def save_forecast_plot(test_data: pd.DataFrame) -> None:
    daily = test_data.groupby("date", as_index=False).agg(
        actual=("demand_orders", "sum"),
        predicted=("random_forest_prediction", "sum"),
        seasonal_naive=("seasonal_naive_prediction", "sum"),
    )
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.plot(daily["date"], daily["actual"], linewidth=2.1, label="Actual demand")
    ax.plot(daily["date"], daily["predicted"], linewidth=1.8, label="Random Forest")
    ax.plot(daily["date"], daily["seasonal_naive"], linewidth=1.3, alpha=0.8, label="Seasonal-naive baseline")
    ax.set_title("Actual vs Predicted Daily Demand - 90-Day Holdout")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total orders across hubs")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_actual_vs_predicted.png", dpi=180)
    plt.close(fig)


def save_hub_forecast_plot(test_data: pd.DataFrame) -> None:
    hubs = sorted(test_data["distribution_center"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for ax, hub in zip(axes.flat, hubs):
        subset = test_data[test_data["distribution_center"] == hub].sort_values("date")
        ax.plot(subset["date"], subset["demand_orders"], label="Actual", linewidth=1.7)
        ax.plot(subset["date"], subset["random_forest_prediction"], label="Random Forest", linewidth=1.5)
        ax.set_title(hub)
        ax.set_ylabel("Orders")
        ax.grid(alpha=0.22)
    axes[1, 0].set_xlabel("Date")
    axes[1, 1].set_xlabel("Date")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Hub-Level Actual vs Predicted Demand", y=0.99, fontsize=14)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUTPUT_DIR / "03_hub_level_forecasts.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_metric_plot(metrics: pd.DataFrame) -> None:
    ordered = metrics.sort_values("MAE", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bars = ax.bar(ordered["Model"], ordered["MAE"])
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set_title("Model Comparison - Mean Absolute Error (Lower is Better)")
    ax.set_ylabel("MAE (orders)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_model_comparison_mae.png", dpi=180)
    plt.close(fig)


def save_feature_importance(model: Pipeline) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()
    importance = pd.DataFrame(
        {"feature": feature_names, "importance": estimator.feature_importances_}
    ).sort_values("importance", ascending=False)
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)

    top = importance.head(12).sort_values("importance", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top["feature"].str.replace("numeric__", "", regex=False).str.replace("hub_encoder__", "", regex=False), top["importance"])
    ax.set_title("Random Forest - Top 12 Feature Importances")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_feature_importance.png", dpi=180)
    plt.close(fig)
    return importance


# -----------------------------------------------------------------------------
# 6. End-to-end workflow
# -----------------------------------------------------------------------------
def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate and save source data. The fixed random seed makes the project repeatable.
    raw_data = generate_synthetic_dataset()
    raw_data.to_csv(RAW_DATA_PATH, index=False, date_format="%Y-%m-%d")

    # Inspect basic dataset properties and prepare modeling features.
    feature_data = create_time_features(raw_data)
    feature_data.to_csv(OUTPUT_DIR / "modeling_dataset_with_features.csv", index=False)

    # Keep the final 90 calendar days for testing; never shuffle time-series rows.
    cutoff = feature_data["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS - 1)
    train_data = feature_data[feature_data["date"] < cutoff].copy()
    test_data = feature_data[feature_data["date"] >= cutoff].copy()

    X_train = train_data[FEATURE_COLUMNS]
    y_train = train_data["demand_orders"]
    X_test = test_data[FEATURE_COLUMNS]
    y_test = test_data["demand_orders"]

    # Model 1: interpretable linear benchmark.
    linear_model = make_model(LinearRegression())
    linear_model.fit(X_train, y_train)
    linear_predictions = np.maximum(0, linear_model.predict(X_test))

    # Model 2: nonlinear ensemble that can learn interactions and thresholds.
    random_forest = make_model(
        RandomForestRegressor(
            n_estimators=350,
            max_depth=16,
            min_samples_leaf=2,
            max_features=0.9,
            random_state=SEED,
            n_jobs=-1,
        )
    )
    random_forest.fit(X_train, y_train)
    rf_predictions = np.maximum(0, random_forest.predict(X_test))

    # Model 3: seasonal-naive benchmark predicts demand from the same weekday
    # one week earlier. It is a useful minimum standard for weekly demand cycles.
    naive_predictions = test_data["lag_7"].to_numpy(dtype=float)

    metrics_rows = []
    for name, predictions in [
        ("Seasonal Naive (lag 7)", naive_predictions),
        ("Linear Regression", linear_predictions),
        ("Random Forest", rf_predictions),
    ]:
        row = {"Model": name}
        row.update(calculate_metrics(y_test, predictions))
        metrics_rows.append(row)

    metrics = pd.DataFrame(metrics_rows).sort_values("MAE").reset_index(drop=True)
    metrics.to_csv(OUTPUT_DIR / "model_evaluation_metrics.csv", index=False)

    # Save row-level holdout predictions for independent checking and reuse.
    test_output = test_data[[
        "date", "distribution_center", "demand_orders", "promotion_flag", "holiday_flag"
    ]].copy()
    test_output["seasonal_naive_prediction"] = naive_predictions
    test_output["linear_regression_prediction"] = linear_predictions
    test_output["random_forest_prediction"] = rf_predictions
    test_output["random_forest_error"] = (
        test_output["demand_orders"] - test_output["random_forest_prediction"]
    )
    test_output.to_csv(OUTPUT_DIR / "holdout_predictions.csv", index=False, date_format="%Y-%m-%d")

    # Per-hub summary helps identify whether performance is consistent across sites.
    hub_rows = []
    for hub, subset in test_output.groupby("distribution_center"):
        hub_rows.append(
            {
                "Distribution Center": hub,
                "MAE": mean_absolute_error(subset["demand_orders"], subset["random_forest_prediction"]),
                "RMSE": np.sqrt(mean_squared_error(subset["demand_orders"], subset["random_forest_prediction"])),
                "Mean Actual Demand": subset["demand_orders"].mean(),
                "Mean Forecast Demand": subset["random_forest_prediction"].mean(),
            }
        )
    hub_metrics = pd.DataFrame(hub_rows)
    hub_metrics.to_csv(OUTPUT_DIR / "hub_level_metrics.csv", index=False)

    # Export plots and model diagnostics.
    save_demand_trend_plot(raw_data)
    save_forecast_plot(test_output)
    save_hub_forecast_plot(test_output)
    save_metric_plot(metrics)
    importance = save_feature_importance(random_forest)

    # Compact run summary for terminal output and report generation.
    print("\nWEEK 3 LOGISTICS DEMAND FORECASTING - RUN SUMMARY")
    print("=" * 58)
    print(f"Raw dataset rows: {len(raw_data):,}")
    print(f"Model-ready rows: {len(feature_data):,}")
    print(f"Training rows: {len(train_data):,}")
    print(f"Holdout rows: {len(test_data):,}")
    print(f"Holdout period: {cutoff.date()} to {feature_data['date'].max().date()}")
    print("\nModel metrics (sorted by MAE):")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print("\nHub-level Random Forest metrics:")
    print(hub_metrics.to_string(index=False, float_format=lambda value: f"{value:,.3f}"))
    print("\nTop 10 features:")
    print(importance.head(10).to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nFiles saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
