"""WEEK 2 TASK: EXPLORATORY DATA ANALYSIS AND VISUALIZATION OF LOGISTICS DATA

Reproducible analysis for the E-Commerce Shipping dataset.

Input
-----
Place `E-Commerce-Shipping-Data.csv` in the same directory as this script, or
pass the CSV path as the first command-line argument.

Target coding in the source dataset:
    Reached.on.Time_Y.N = 1 -> late / not reached on time
    Reached.on.Time_Y.N = 0 -> on time

Outputs are written to ./eda_outputs/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")

DEFAULT_DATA = Path(__file__).with_name("E-Commerce-Shipping-Data.csv")
DATA_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA
OUTPUT_DIR = Path(__file__).with_name("eda_outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

TARGET = "Reached.on.Time_Y.N"
NUMERIC_FEATURES = [
    "Customer_care_calls",
    "Customer_rating",
    "Cost_of_the_Product",
    "Prior_purchases",
    "Discount_offered",
    "Weight_in_gms",
]
CATEGORICAL_FEATURES = [
    "Warehouse_block",
    "Mode_of_Shipment",
    "Product_importance",
    "Gender",
]


def load_and_audit(path: Path) -> pd.DataFrame:
    """Read the CSV, standardise labels, and print first-pass data-quality checks."""
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Download the Kaggle Customer Analytics CSV "
            "and place it beside this script, or pass its path as an argument."
        )

    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = df.columns.str.strip().str.replace("\ufeff", "", regex=False)

    required = ["ID", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET]
    missing_columns = [column for column in required if column not in df.columns]
    if missing_columns:
        raise ValueError(f"The CSV is missing required columns: {missing_columns}")

    # Convert measurement fields to numeric; invalid values become missing and are reported.
    for column in ["ID", *NUMERIC_FEATURES, TARGET]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Trim text fields to avoid duplicate labels caused by whitespace differences.
    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype("string").str.strip()

    print("\n--- DATASET OVERVIEW ---")
    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum().sort_values(ascending=False))
    print("\nExact duplicate rows:", int(df.duplicated().sum()))
    print("Duplicate IDs:", int(df["ID"].duplicated().sum()))
    print("Target values:", sorted(df[TARGET].dropna().unique().tolist()))

    valid_labels = set(df[TARGET].dropna().unique())
    if not valid_labels.issubset({0, 1}):
        raise ValueError(f"Unexpected target labels: {valid_labels}. Expected only 0 and 1.")

    return df


def create_tables(df: pd.DataFrame) -> None:
    """Export descriptive statistics, category counts, and operational delay rates."""
    df[NUMERIC_FEATURES].describe().T.to_csv(OUTPUT_DIR / "numeric_descriptive_statistics.csv")

    category_tables = []
    for column in CATEGORICAL_FEATURES:
        counts = df[column].value_counts(dropna=False).rename("count").to_frame()
        counts["share_pct"] = counts["count"] / len(df) * 100
        counts["feature"] = column
        category_tables.append(counts.reset_index(names="category"))
    pd.concat(category_tables, ignore_index=True).to_csv(
        OUTPUT_DIR / "categorical_frequency_tables.csv", index=False
    )

    # Since the target is 1 for a late delivery, its mean is the delay rate.
    for column in ["Mode_of_Shipment", "Warehouse_block", "Product_importance"]:
        rates = (
            df.groupby(column, dropna=False)[TARGET]
            .agg(orders="count", delay_rate="mean")
            .assign(delay_rate_pct=lambda x: x["delay_rate"] * 100)
            .drop(columns="delay_rate")
            .sort_values("delay_rate_pct", ascending=False)
        )
        rates.to_csv(OUTPUT_DIR / f"delay_rate_by_{column.lower()}.csv")

    print("\n--- NUMERIC SUMMARY ---\n", df[NUMERIC_FEATURES].describe().round(2))
    print("\n--- DELAY RATE BY SHIPMENT MODE (%) ---")
    print((df.groupby("Mode_of_Shipment")[TARGET].mean() * 100).round(2))


def plot_delivery_outcome(df: pd.DataFrame) -> None:
    """Show the distribution of on-time and late shipments."""
    labels = {0: "On time", 1: "Late"}
    counts = df[TARGET].value_counts().reindex([0, 1], fill_value=0)
    rates = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    bars = ax.bar([labels[i] for i in counts.index], rates.values)
    ax.set_title("Shipment outcome distribution")
    ax.set_ylabel("Share of shipments (%)")
    ax.set_ylim(0, max(rates.values) * 1.2)
    for bar, count, pct in zip(bars, counts.values, rates.values):
        ax.annotate(f"{count:,}\n({pct:.1f}%)", (bar.get_x() + bar.get_width()/2, bar.get_height()),
                    ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_delivery_outcome.png", dpi=220)
    plt.close(fig)


def plot_histograms(df: pd.DataFrame) -> None:
    """Create one histogram per numeric measure to inspect distribution shape."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, column in zip(axes.flat, NUMERIC_FEATURES):
        sns.histplot(data=df, x=column, kde=True, ax=ax, bins=25)
        ax.set_title(column.replace("_", " "))
        ax.set_xlabel("")
    fig.suptitle("Distributions of numerical shipment features", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_numeric_histograms.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame) -> None:
    """Compare numerical feature distributions between late and on-time shipments."""
    plot_df = df.copy()
    plot_df["Delivery status"] = plot_df[TARGET].map({0: "On time", 1: "Late"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, column in zip(axes.flat, NUMERIC_FEATURES):
        sns.boxplot(data=plot_df, x="Delivery status", y=column, ax=ax)
        ax.set_title(column.replace("_", " "))
        ax.set_xlabel("")
    fig.suptitle("Shipment feature distributions by delivery outcome", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_boxplots_by_delivery_status.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_scatter(df: pd.DataFrame) -> None:
    """Inspect the joint relationship between discount, weight, and delay label."""
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.scatterplot(
        data=df,
        x="Weight_in_gms",
        y="Discount_offered",
        hue=TARGET,
        alpha=0.45,
        s=28,
        palette={0: "#168C83", 1: "#E07A42"},
        ax=ax,
    )
    ax.set_title("Discount and package weight by delivery outcome")
    ax.set_xlabel("Package weight (grams)")
    ax.set_ylabel("Discount offered (%)")
    ax.legend(title="Late flag\n(1 = late)")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_discount_weight_scatter.png", dpi=220)
    plt.close(fig)


def plot_correlation(df: pd.DataFrame) -> None:
    """Show Pearson correlations for numeric fields, including the binary delay flag."""
    corr = df[NUMERIC_FEATURES + [TARGET]].corr(method="pearson")
    corr.to_csv(OUTPUT_DIR / "pearson_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="vlag", center=0, square=True, ax=ax)
    ax.set_title("Pearson correlation heatmap")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_correlation_heatmap.png", dpi=220)
    plt.close(fig)


def plot_group_delay_rates(df: pd.DataFrame) -> None:
    """Compare delay percentages rather than raw counts for operational groups."""
    for column in ["Mode_of_Shipment", "Warehouse_block", "Product_importance"]:
        rates = df.groupby(column)[TARGET].mean().mul(100).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        bars = ax.bar(rates.index.astype(str), rates.values)
        ax.set_title(f"Late-delivery rate by {column.replace('_', ' ').lower()}")
        ax.set_ylabel("Late deliveries (%)")
        ax.set_xlabel(column.replace("_", " "))
        ax.set_ylim(0, max(100, rates.max() * 1.15))
        for bar, value in zip(bars, rates.values):
            ax.annotate(f"{value:.1f}%", (bar.get_x()+bar.get_width()/2, value),
                        ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"06_delay_rate_{column.lower()}.png", dpi=220)
        plt.close(fig)


def main() -> None:
    df = load_and_audit(DATA_PATH)

    # Keep all rows for descriptive analysis. Investigate data-quality flags before
    # choosing whether any records should be corrected or excluded.
    create_tables(df)
    plot_delivery_outcome(df)
    plot_histograms(df)
    plot_boxplots(df)
    plot_scatter(df)
    plot_correlation(df)
    plot_group_delay_rates(df)

    print(f"\nAnalysis complete. Tables and figures saved to: {OUTPUT_DIR.resolve()}")
    print("Remember: 1 = late; 0 = on time. Group delay rate is the mean of the target × 100.")


if __name__ == "__main__":
    main()
