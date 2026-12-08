"""
Logistics Data Collection and Cleaning - 100 Order Sample
Dataset: Brazilian E-Commerce Public Dataset by Olist
Source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

How to use:
1. Download the Olist dataset ZIP from Kaggle.
2. Extract all CSV files into data/raw/ (keep original filenames).
3. Install requirements: pip install -r requirements.txt
4. Run: python scripts/logistics_100_orders.py

The script selects exactly 100 order IDs using a fixed random seed, then
filters related tables by those IDs to preserve relational integrity.
It writes sample raw files, cleaned files, and a data-quality summary.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SAMPLE_RAW = ROOT / "data" / "sample_raw"
CLEAN = ROOT / "data" / "processed"
SAMPLE_SIZE = 100
RANDOM_STATE = 42

FILES = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
}

DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]

def load_csv(filename):
    """Load one source CSV and preserve ZIP-like identifiers as strings."""
    path = RAW / filename
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Download the Olist dataset and extract its CSV files into data/raw/."
        )
    return pd.read_csv(path, dtype={"customer_zip_code_prefix": "string",
                                    "seller_zip_code_prefix": "string"})

def save_csv(df, folder, filename):
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / filename, index=False)

def main():
    SAMPLE_RAW.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)

    # 1. Load the main order table and inspect its structure.
    orders = load_csv(FILES["orders"])
    print("Original orders:", orders.shape)
    print(orders.head())
    print(orders.info())

    # 2. Remove exact duplicate order rows before sampling.
    orders = orders.drop_duplicates().copy()

    # 3. Keep one record per order_id. If conflicting duplicate IDs exist,
    #    retain the row with the greatest number of populated fields.
    orders["_non_null_count"] = orders.notna().sum(axis=1)
    orders = (orders.sort_values("_non_null_count", ascending=False)
                    .drop_duplicates(subset="order_id", keep="first")
                    .drop(columns="_non_null_count"))

    if len(orders) < SAMPLE_SIZE:
        raise ValueError(f"Need at least {SAMPLE_SIZE} unique orders; found {len(orders)}.")

    # 4. Select a reproducible sample of exactly 100 orders.
    selected_orders = orders.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
    order_ids = set(selected_orders["order_id"].dropna())

    # 5. Filter all related tables by selected order IDs.
    #    This prevents orphaned customer/item/payment/review records.
    tables = {"orders": selected_orders}
    for key in ["customers", "items", "payments", "reviews"]:
        df = load_csv(FILES[key])
        tables[key] = df[df["order_id"].isin(order_ids)].copy()

    # Products and sellers are related through order_items.
    products = load_csv(FILES["products"])
    sellers = load_csv(FILES["sellers"])
    item_product_ids = set(tables["items"]["product_id"].dropna())
    item_seller_ids = set(tables["items"]["seller_id"].dropna())
    tables["products"] = products[products["product_id"].isin(item_product_ids)].copy()
    tables["sellers"] = sellers[sellers["seller_id"].isin(item_seller_ids)].copy()

    # Save sampled source tables before cleaning to preserve lineage.
    for key, df in tables.items():
        save_csv(df, SAMPLE_RAW, f"{key}_sample_raw.csv")

    # 6. Clean orders: trim text fields and standardize order status.
    orders_clean = tables["orders"].copy()
    for col in ["order_id", "customer_id", "order_status"]:
        if col in orders_clean.columns:
            orders_clean[col] = orders_clean[col].astype("string").str.strip()
    orders_clean["order_status"] = orders_clean["order_status"].str.lower()

    # 7. Convert timestamp fields. Unparseable values become NaT, not guessed dates.
    for col in DATE_COLUMNS:
        if col in orders_clean.columns:
            orders_clean[col] = pd.to_datetime(orders_clean[col], errors="coerce")

    # 8. Flag impossible event chronology. Keep the source values for audit,
    #    but set the invalid event timestamp to missing in the cleaned output.
    chronology_flags = []
    for idx, row in orders_clean.iterrows():
        purchase = row.get("order_purchase_timestamp")
        approved = row.get("order_approved_at")
        carrier = row.get("order_delivered_carrier_date")
        delivered = row.get("order_delivered_customer_date")
        estimated = row.get("order_estimated_delivery_date")

        if pd.notna(purchase) and pd.notna(approved) and approved < purchase:
            orders_clean.at[idx, "order_approved_at"] = pd.NaT
            chronology_flags.append((row["order_id"], "approval_before_purchase"))
        if pd.notna(purchase) and pd.notna(carrier) and carrier < purchase:
            orders_clean.at[idx, "order_delivered_carrier_date"] = pd.NaT
            chronology_flags.append((row["order_id"], "carrier_before_purchase"))
        if pd.notna(carrier) and pd.notna(delivered) and delivered < carrier:
            orders_clean.at[idx, "order_delivered_customer_date"] = pd.NaT
            chronology_flags.append((row["order_id"], "customer_delivery_before_carrier"))
        if pd.notna(purchase) and pd.notna(delivered) and delivered < purchase:
            orders_clean.at[idx, "order_delivered_customer_date"] = pd.NaT
            chronology_flags.append((row["order_id"], "delivery_before_purchase"))

    # 9. Clean item-level logistics and cost fields.
    items_clean = tables["items"].copy()
    for col in ["order_id", "product_id", "seller_id"]:
        items_clean[col] = items_clean[col].astype("string").str.strip()
    for col in ["price", "freight_value"]:
        items_clean[col] = pd.to_numeric(items_clean[col], errors="coerce")
        # Negative prices/freight are invalid for this dataset; preserve as missing.
        items_clean.loc[items_clean[col] < 0, col] = np.nan
    items_clean = items_clean.drop_duplicates(
        subset=["order_id", "order_item_id", "product_id", "seller_id"]
    )

    # 10. Clean customer and seller location text without changing postal codes.
    customers_clean = tables["customers"].copy()
    sellers_clean = tables["sellers"].copy()
    for df in [customers_clean, sellers_clean]:
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = df[col].astype("string").str.strip()
    if "customer_city" in customers_clean:
        customers_clean["customer_city"] = customers_clean["customer_city"].str.lower()
    if "seller_city" in sellers_clean:
        sellers_clean["seller_city"] = sellers_clean["seller_city"].str.lower()

    # 11. Clean payment amounts and review scores; do not invent missing values.
    payments_clean = tables["payments"].copy()
    if "payment_value" in payments_clean:
        payments_clean["payment_value"] = pd.to_numeric(
            payments_clean["payment_value"], errors="coerce"
        )
        payments_clean.loc[payments_clean["payment_value"] < 0, "payment_value"] = np.nan
    if "payment_type" in payments_clean:
        payments_clean["payment_type"] = (
            payments_clean["payment_type"].astype("string").str.strip().str.lower()
        )

    reviews_clean = tables["reviews"].copy()
    if "review_score" in reviews_clean:
        reviews_clean["review_score"] = pd.to_numeric(
            reviews_clean["review_score"], errors="coerce"
        )
        reviews_clean.loc[~reviews_clean["review_score"].between(1, 5), "review_score"] = np.nan

    # 12. Clean product and seller identifiers/text.
    products_clean = tables["products"].copy()
    sellers_clean = sellers_clean.drop_duplicates(subset=["seller_id"])
    products_clean = products_clean.drop_duplicates(subset=["product_id"])

    cleaned_tables = {
        "orders": orders_clean,
        "customers": customers_clean.drop_duplicates(subset=["customer_id"]),
        "items": items_clean,
        "payments": payments_clean.drop_duplicates(),
        "reviews": reviews_clean.drop_duplicates(),
        "products": products_clean,
        "sellers": sellers_clean,
    }

    # 13. Save the cleaned relational sample.
    for key, df in cleaned_tables.items():
        save_csv(df, CLEAN, f"{key}_cleaned.csv")

    # 14. Produce validation results and basic profiling.
    validation = []
    def add_check(name, passed, detail):
        validation.append({"check": name, "status": "PASS" if passed else "REVIEW",
                           "detail": str(detail)})

    add_check("Exactly 100 sampled orders", len(orders_clean) == SAMPLE_SIZE, len(orders_clean))
    add_check("Unique order IDs", orders_clean["order_id"].is_unique,
              orders_clean["order_id"].nunique())
    add_check("No duplicate item keys",
              not items_clean.duplicated(["order_id", "order_item_id"]).any(),
              items_clean.duplicated(["order_id", "order_item_id"]).sum())
    add_check("Non-negative item prices", (items_clean["price"].dropna() >= 0).all(),
              items_clean["price"].isna().sum())
    add_check("Non-negative freight values", (items_clean["freight_value"].dropna() >= 0).all(),
              items_clean["freight_value"].isna().sum())
    add_check("Review scores within 1-5",
              reviews_clean["review_score"].dropna().between(1, 5).all(),
              reviews_clean["review_score"].isna().sum())
    add_check("Related items belong to sample",
              set(items_clean["order_id"]).issubset(order_ids),
              len(set(items_clean["order_id"]) - order_ids))
    add_check("Related payments belong to sample",
              set(payments_clean["order_id"]).issubset(order_ids),
              len(set(payments_clean["order_id"]) - order_ids))
    add_check("Related reviews belong to sample",
              set(reviews_clean["order_id"]).issubset(order_ids),
              len(set(reviews_clean["order_id"]) - order_ids))

    validation_df = pd.DataFrame(validation)
    save_csv(validation_df, CLEAN, "validation_summary.csv")

    quality_rows = []
    for name, df in cleaned_tables.items():
        quality_rows.append({
            "table": name,
            "rows": len(df),
            "columns": len(df.columns),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum())
        })
    quality_df = pd.DataFrame(quality_rows)
    save_csv(quality_df, CLEAN, "data_quality_summary.csv")

    chronology_df = pd.DataFrame(chronology_flags, columns=["order_id", "issue"])
    save_csv(chronology_df, CLEAN, "chronology_issues.csv")

    print("\nSample orders:", len(orders_clean))
    print("\nData quality summary:\n", quality_df.to_string(index=False))
    print("\nValidation:\n", validation_df.to_string(index=False))
    print(f"\nFiles saved in: {CLEAN}")

if __name__ == "__main__":
    main()
