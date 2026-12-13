"""Reusable Flipkart E-Commerce data loader, validator, and warehouse builder.

Uses the real Kaggle Olist E-Commerce dataset as the underlying commercial
transaction base, with geographic state/city fields localized to Indian states
for the Flipkart E-Commerce Data Mining & Analytics Platform.
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any

import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
DB_PATH = os.path.join(PROCESSED_DIR, "olist.db")
BRL_TO_INR_RATE = 16.06  # Xe.com mid-market reference rate
CONVERSION_DATE = "2026-12-13"
CONVERSION_SOURCE = "Xe.com mid-market rate"

BRAZIL_TO_INDIA_STATE: dict[str, tuple[str, str]] = {
    "SP": ("Maharashtra", "Mumbai"),
    "RJ": ("Delhi", "New Delhi"),
    "MG": ("Karnataka", "Bengaluru"),
    "RS": ("Tamil Nadu", "Chennai"),
    "PR": ("Telangana", "Hyderabad"),
    "SC": ("Gujarat", "Ahmedabad"),
    "BA": ("West Bengal", "Kolkata"),
    "DF": ("Uttar Pradesh", "Lucknow"),
    "ES": ("Rajasthan", "Jaipur"),
    "GO": ("Kerala", "Kochi"),
    "PE": ("Punjab", "Chandigarh"),
    "CE": ("Haryana", "Gurugram"),
    "PA": ("Andhra Pradesh", "Visakhapatnam"),
    "MT": ("Madhya Pradesh", "Indore"),
    "MA": ("Bihar", "Patna"),
    "MS": ("Odisha", "Bhubaneswar"),
    "PB": ("Assam", "Guwahati"),
    "PI": ("Jharkhand", "Ranchi"),
    "RN": ("Chhattisgarh", "Raipur"),
    "AL": ("Uttarakhand", "Dehradun"),
    "SE": ("Himachal Pradesh", "Shimla"),
    "TO": ("Goa", "Panaji"),
    "RO": ("Jammu & Kashmir", "Srinagar"),
    "AM": ("Tripura", "Agartala"),
    "AC": ("Manipur", "Imphal"),
    "AP": ("Meghalaya", "Shillong"),
    "RR": ("Sikkim", "Gangtok"),
}

DATASET_ATTRIBUTION = {
    "name": "Flipkart-Inspired E-Commerce Analytics (Olist Kaggle Dataset)",
    "source": "Brazilian E-Commerce Public Dataset by Olist (Kaggle: olistbr/brazilian-ecommerce)",
    "url": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
    "period": "2016-09 to 2018-10",
    "currency_note": (
        "The underlying transaction data is from the Brazilian Olist marketplace. "
        f"Monetary values are converted from Brazilian Real (BRL) to Indian Rupees (INR) "
        f"for demonstration purposes using 1 BRL = ₹{BRL_TO_INR_RATE:.2f} INR "
        f"({CONVERSION_SOURCE}, {CONVERSION_DATE})."
    ),
    "geo_note": (
        "Indian state and city labels are simulated deterministic mappings from original "
        "Brazilian states, not actual Flipkart customer locations."
    ),
    "description": (
        "Real commercial e-commerce dataset (99,441 orders, 112,650 items, 99,224 reviews) "
        "from the Olist Brazilian marketplace, adapted for a Flipkart-inspired analytics demo."
    ),
}

EXPECTED_SCHEMAS: dict[str, list[str]] = {
    "olist_customers_dataset.csv": [
        "customer_id", "customer_unique_id", "customer_zip_code_prefix",
        "customer_city", "customer_state",
    ],
    "olist_orders_dataset.csv": [
        "order_id", "customer_id", "order_status", "order_purchase_timestamp",
        "order_approved_at", "order_delivered_carrier_date",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ],
    "olist_order_items_dataset.csv": [
        "order_id", "order_item_id", "product_id", "seller_id",
        "shipping_limit_date", "price", "freight_value",
    ],
    "olist_order_payments_dataset.csv": [
        "order_id", "payment_sequential", "payment_type",
        "payment_installments", "payment_value",
    ],
    "olist_order_reviews_dataset.csv": [
        "review_id", "order_id", "review_score", "review_comment_title",
        "review_comment_message", "review_creation_date", "review_answer_timestamp",
    ],
    "olist_products_dataset.csv": [
        "product_id", "product_category_name", "product_name_lenght",
        "product_description_lenght", "product_photos_qty", "product_weight_g",
        "product_length_cm", "product_height_cm", "product_width_cm",
    ],
    "olist_sellers_dataset.csv": [
        "seller_id", "seller_zip_code_prefix", "seller_city", "seller_state",
    ],
    "olist_geolocation_dataset.csv": [
        "geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
        "geolocation_city", "geolocation_state",
    ],
    "product_category_name_translation.csv": [
        "product_category_name", "product_category_name_english",
    ],
}

DATA_DICTIONARY: list[dict[str, str]] = [
    {"Table": "olist_orders_dataset", "Key Columns": "order_id, customer_id, order_status, order_purchase_timestamp", "Description": "Core order lifecycle & timestamps"},
    {"Table": "olist_order_items_dataset", "Key Columns": "order_id, order_item_id, product_id, seller_id, price, freight_value", "Description": "Line-item prices and shipping freight"},
    {"Table": "olist_order_payments_dataset", "Key Columns": "order_id, payment_type, payment_installments, payment_value", "Description": "Payment methods and installment counts"},
    {"Table": "olist_order_reviews_dataset", "Key Columns": "review_id, order_id, review_score, review_comment_message", "Description": "Customer 1-5 ratings & Portuguese reviews"},
    {"Table": "olist_customers_dataset", "Key Columns": "customer_id, customer_unique_id, customer_city, customer_state", "Description": "Customer identifiers and Indian states (localized)"},
    {"Table": "olist_products_dataset", "Key Columns": "product_id, product_category_name, product_weight_g", "Description": "Product catalog & physical dimensions"},
    {"Table": "olist_sellers_dataset", "Key Columns": "seller_id, seller_city, seller_state", "Description": "Marketplace seller locations"},
    {"Table": "olist_geolocation_dataset", "Key Columns": "geolocation_zip_code_prefix, geolocation_lat, geolocation_lng", "Description": "Source ZIP code coordinates (raw dataset)"},
    {"Table": "product_category_name_translation", "Key Columns": "product_category_name, product_category_name_english", "Description": "Portuguese-to-English category mapping"},
]


def validate_raw_files(raw_dir: str = RAW_DIR) -> dict[str, dict[str, Any]]:
    """Validate that all expected Olist CSV files exist and contain required columns."""
    report: dict[str, dict[str, Any]] = {}
    for fname, expected_cols in EXPECTED_SCHEMAS.items():
        fpath = os.path.join(raw_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing required Olist dataset: {fpath}")
        header_cols = pd.read_csv(fpath, nrows=0).columns.tolist()
        missing_cols = [c for c in expected_cols if c not in header_cols]
        if missing_cols:
            raise ValueError(f"{fname} is missing expected columns: {missing_cols}")
        report[fname] = {
            "path": fpath,
            "size_mb": round(os.path.getsize(fpath) / (1024 * 1024), 2),
            "columns": header_cols,
        }
    return report


def load_raw_tables(raw_dir: str = RAW_DIR) -> dict[str, pd.DataFrame]:
    """Load all 9 raw Olist CSV datasets with validated schemas and parsed timestamps."""
    validate_raw_files(raw_dir)
    tables = {
        "customers": pd.read_csv(os.path.join(raw_dir, "olist_customers_dataset.csv")),
        "orders": pd.read_csv(os.path.join(raw_dir, "olist_orders_dataset.csv")),
        "order_items": pd.read_csv(os.path.join(raw_dir, "olist_order_items_dataset.csv")),
        "payments": pd.read_csv(os.path.join(raw_dir, "olist_order_payments_dataset.csv")),
        "reviews": pd.read_csv(os.path.join(raw_dir, "olist_order_reviews_dataset.csv")),
        "products": pd.read_csv(os.path.join(raw_dir, "olist_products_dataset.csv")),
        "sellers": pd.read_csv(os.path.join(raw_dir, "olist_sellers_dataset.csv")),
        "geolocation": pd.read_csv(os.path.join(raw_dir, "olist_geolocation_dataset.csv")),
        "category_translation": pd.read_csv(os.path.join(raw_dir, "product_category_name_translation.csv")),
    }

    order_dt_cols = [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]
    for col in order_dt_cols:
        tables["orders"][col] = pd.to_datetime(tables["orders"][col], errors="coerce")

    tables["order_items"]["shipping_limit_date"] = pd.to_datetime(
        tables["order_items"]["shipping_limit_date"], errors="coerce"
    )
    tables["reviews"]["review_creation_date"] = pd.to_datetime(
        tables["reviews"]["review_creation_date"], errors="coerce"
    )
    tables["reviews"]["review_answer_timestamp"] = pd.to_datetime(
        tables["reviews"]["review_answer_timestamp"], errors="coerce"
    )
    return tables


def build_processed_warehouse(
    raw_dir: str = RAW_DIR,
    processed_dir: str = PROCESSED_DIR,
    db_path: str = DB_PATH,
) -> dict[str, Any]:
    """Join, clean, separate cancelled orders, and build processed CSVs + SQLite warehouse."""
    os.makedirs(processed_dir, exist_ok=True)
    raw = load_raw_tables(raw_dir)

    orders = raw["orders"].drop_duplicates(subset=["order_id"]).copy()
    items = raw["order_items"].drop_duplicates().copy()
    payments = raw["payments"].drop_duplicates().copy()
    customers = raw["customers"].drop_duplicates(subset=["customer_id"]).copy()
    products = raw["products"].drop_duplicates(subset=["product_id"]).copy()
    sellers = raw["sellers"].drop_duplicates(subset=["seller_id"]).copy()

    # Map state codes & cities deterministically to Indian states (full names)
    customers["customer_city"] = customers["customer_state"].map(
        lambda s: BRAZIL_TO_INDIA_STATE.get(str(s), ("Maharashtra", "Mumbai"))[1]
    )
    customers["customer_state"] = customers["customer_state"].map(
        lambda s: BRAZIL_TO_INDIA_STATE.get(str(s), ("Maharashtra", "Mumbai"))[0]
    )
    sellers["seller_city"] = sellers["seller_state"].map(
        lambda s: BRAZIL_TO_INDIA_STATE.get(str(s), ("Karnataka", "Bengaluru"))[1]
    )
    sellers["seller_state"] = sellers["seller_state"].map(
        lambda s: BRAZIL_TO_INDIA_STATE.get(str(s), ("Karnataka", "Bengaluru"))[0]
    )
    reviews = raw["reviews"].drop_duplicates(subset=["review_id", "order_id"]).copy()
    cat_trans = raw["category_translation"].drop_duplicates().copy()

    # Map Portuguese category names to English; fallback to 'uncategorized'
    products = products.merge(cat_trans, on="product_category_name", how="left")
    products["category"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("uncategorized")
        .str.replace("_", " ")
        .str.title()
    )

    # Separate cancelled / unavailable orders from active orders
    cancelled_statuses = {"canceled", "unavailable"}
    cancelled_mask = orders["order_status"].isin(cancelled_statuses)
    cancelled_orders = orders[cancelled_mask].copy()
    active_orders = orders[~cancelled_mask].copy()

    # Primary payment method & total payment per order
    primary_pay = (
        payments.sort_values("payment_value", ascending=False)
        .groupby("order_id", as_index=False)
        .agg(
            payment_method=("payment_type", "first"),
            payment_installments=("payment_installments", "max"),
            payment_value=("payment_value", "sum"),
        )
    )

    # Join active orders -> items -> products -> customers -> primary payment
    tx = (
        items.merge(
            active_orders[[
                "order_id", "customer_id", "order_status",
                "order_purchase_timestamp", "order_delivered_customer_date",
                "order_estimated_delivery_date",
            ]],
            on="order_id",
            how="inner",
        )
        .merge(
            products[[
                "product_id", "category", "product_weight_g",
                "product_length_cm", "product_height_cm", "product_width_cm",
                "product_photos_qty",
            ]],
            on="product_id",
            how="left",
        )
        .merge(
            customers[[
                "customer_id", "customer_unique_id",
                "customer_city", "customer_state",
            ]],
            on="customer_id",
            how="left",
        )
        .merge(
            primary_pay[["order_id", "payment_method", "payment_installments", "payment_value"]],
            on="order_id",
            how="left",
        )
    )

    tx["category"] = tx["category"].fillna("Uncategorized")
    tx["payment_method"] = tx["payment_method"].fillna("unknown").str.replace("_", " ").str.title()
    tx["payment_installments"] = tx["payment_installments"].fillna(1).astype(int)
    tx["price"] = tx["price"].astype(float)
    tx["freight_value"] = tx["freight_value"].fillna(0.0).astype(float)
    tx["payment_value"] = tx["payment_value"].fillna(0.0).astype(float)
    tx["total_amount"] = (tx["price"] + tx["freight_value"]).round(2)

    # Convert monetary columns from BRL to INR (rounded to 2 decimal places)
    tx["price_inr"] = (tx["price"] * BRL_TO_INR_RATE).round(2)
    tx["freight_value_inr"] = (tx["freight_value"] * BRL_TO_INR_RATE).round(2)
    tx["payment_value_inr"] = (tx["payment_value"] * BRL_TO_INR_RATE).round(2)
    tx["total_amount_inr"] = (tx["price_inr"] + tx["freight_value_inr"]).round(2)

    tx["order_date"] = tx["order_purchase_timestamp"].dt.strftime("%Y-%m-%d")
    tx["year_month"] = tx["order_purchase_timestamp"].dt.to_period("M").astype(str)
    tx["delivery_days"] = (
        tx["order_delivered_customer_date"] - tx["order_purchase_timestamp"]
    ).dt.total_seconds() / 86400.0

    # Monthly sales summary (all real active months)
    monthly_sales = (
        tx.groupby("year_month", as_index=False)
        .agg(
            total_revenue=("total_amount", "sum"),
            total_revenue_inr=("total_amount_inr", "sum"),
            total_orders=("order_id", "nunique"),
            total_items=("order_item_id", "count"),
            avg_freight=("freight_value", "mean"),
            avg_freight_inr=("freight_value_inr", "mean"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly_sales["total_revenue"] = monthly_sales["total_revenue"].round(2)
    monthly_sales["total_revenue_inr"] = monthly_sales["total_revenue_inr"].round(2)
    monthly_sales["avg_freight"] = monthly_sales["avg_freight"].round(2)
    monthly_sales["avg_freight_inr"] = monthly_sales["avg_freight_inr"].round(2)

    # Enrich reviews with order status & purchase date
    reviews_clean = reviews.merge(
        orders[["order_id", "order_status", "order_purchase_timestamp"]],
        on="order_id",
        how="left",
    )
    reviews_clean["review_comment_title"] = reviews_clean["review_comment_title"].fillna("")
    reviews_clean["review_comment_message"] = reviews_clean["review_comment_message"].fillna("")
    reviews_clean["sentiment_label"] = reviews_clean["review_score"].map(
        lambda s: "Positive" if s >= 4 else ("Negative" if s <= 2 else "Neutral")
    )

    # Save processed CSVs
    tx_out_path = os.path.join(processed_dir, "transactions.csv")
    cust_out_path = os.path.join(processed_dir, "customers.csv")
    prod_out_path = os.path.join(processed_dir, "products.csv")
    monthly_out_path = os.path.join(processed_dir, "monthly_sales.csv")
    reviews_out_path = os.path.join(processed_dir, "reviews.csv")
    cancelled_out_path = os.path.join(processed_dir, "cancelled_orders.csv")

    tx.to_csv(tx_out_path, index=False)
    customers.to_csv(cust_out_path, index=False)
    products.to_csv(prod_out_path, index=False)
    monthly_sales.to_csv(monthly_out_path, index=False)
    reviews_clean.to_csv(reviews_out_path, index=False)
    cancelled_orders.to_csv(cancelled_out_path, index=False)

    # Lightweight geolocation summary (avoids loading 1M+ raw rows into UI)
    geo_summary = (
        raw["geolocation"]
        .groupby("geolocation_zip_code_prefix", as_index=False)
        .agg(
            lat=("geolocation_lat", "mean"),
            lng=("geolocation_lng", "mean"),
            points=("geolocation_lat", "count"),
        )
    )

    # Build indexed SQLite warehouse
    if os.path.exists(db_path):
        os.remove(db_path)

    # Preserve raw BRL columns and add INR columns to order_items & order_payments in warehouse
    items["price_inr"] = (items["price"].astype(float) * BRL_TO_INR_RATE).round(2)
    items["freight_value_inr"] = (items["freight_value"].fillna(0.0).astype(float) * BRL_TO_INR_RATE).round(2)
    payments["payment_value_inr"] = (payments["payment_value"].astype(float) * BRL_TO_INR_RATE).round(2)

    with sqlite3.connect(db_path) as conn:
        orders.to_sql("orders", conn, index=False)
        items.to_sql("order_items", conn, index=False)
        payments.to_sql("order_payments", conn, index=False)
        reviews_clean.to_sql("order_reviews", conn, index=False)
        customers.to_sql("customers", conn, index=False)
        products.to_sql("products", conn, index=False)
        sellers.to_sql("sellers", conn, index=False)
        cat_trans.to_sql("category_translation", conn, index=False)
        geo_summary.to_sql("geolocation_summary", conn, index=False)
        tx.to_sql("transactions", conn, index=False)
        cancelled_orders.to_sql("cancelled_orders", conn, index=False)
        monthly_sales.to_sql("monthly_sales", conn, index=False)

        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_tx_order ON transactions(order_id);")
        cur.execute("CREATE INDEX idx_tx_cust ON transactions(customer_unique_id);")
        cur.execute("CREATE INDEX idx_tx_prod ON transactions(product_id);")
        cur.execute("CREATE INDEX idx_tx_cat ON transactions(category);")
        cur.execute("CREATE INDEX idx_orders_status ON orders(order_status);")
        cur.execute("CREATE INDEX idx_rev_order ON order_reviews(order_id);")
        conn.commit()

    return {
        "raw_counts": {k: len(v) for k, v in raw.items()},
        "active_orders": len(active_orders),
        "cancelled_orders": len(cancelled_orders),
        "transactions_rows": len(tx),
        "monthly_sales_rows": len(monthly_sales),
        "reviews_rows": len(reviews_clean),
        "db_path": db_path,
    }


if __name__ == "__main__":
    summary = build_processed_warehouse()
    print("Built Olist SQLite warehouse and processed datasets:")
    for k, v in summary.items():
        print(f"  {k}: {v}")
