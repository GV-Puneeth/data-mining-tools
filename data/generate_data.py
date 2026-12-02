"""Synthetic Flipkart e-commerce dataset generator.

Generates realistic CSV datasets and an indexed SQLite database (`flipkart.db`)
for the Flipkart Data Mining Lab:
- customers.csv
- products.csv
- transactions.csv
- monthly_sales.csv
- reviews.csv
- flipkart.db
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
RNG = np.random.default_rng(42)


def generate_customers(n_customers: int = 800) -> pd.DataFrame:
    cities = [
        "Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai",
        "Pune", "Kolkata", "Ahmedabad", "Jaipur", "Lucknow",
    ]
    city_weights = [0.18, 0.17, 0.16, 0.12, 0.10, 0.09, 0.07, 0.05, 0.03, 0.03]
    tiers = ["Silver", "Gold", "Flipkart Plus", "Standard"]
    tier_weights = [0.22, 0.18, 0.25, 0.35]

    signup_start = datetime(2022, 1, 1)
    signup_dates = [
        (signup_start + timedelta(days=int(d))).strftime("%Y-%m-%d")
        for d in RNG.integers(0, 1100, size=n_customers)
    ]

    ages = RNG.integers(18, 65, size=n_customers)
    genders = RNG.choice(["Male", "Female", "Other"], size=n_customers, p=[0.54, 0.44, 0.02])
    chosen_cities = RNG.choice(cities, size=n_customers, p=city_weights)
    chosen_tiers = RNG.choice(tiers, size=n_customers, p=tier_weights)

    # Inject a small amount of realistic missingness / noise for preprocessing demos
    ages_col = ages.astype(float)
    missing_idx = RNG.choice(n_customers, size=int(0.02 * n_customers), replace=False)
    ages_col[missing_idx] = np.nan

    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(1, n_customers + 1)],
        "age": ages_col,
        "gender": genders,
        "city": chosen_cities,
        "membership_tier": chosen_tiers,
        "signup_date": signup_dates,
        "is_plus_member": (chosen_tiers == "Flipkart Plus").astype(int),
    })
    return df


def generate_products() -> pd.DataFrame:
    catalog = [
        ("PROD_001", "Samsung Galaxy S24", "Mobiles", "Samsung", 74999, 4.6),
        ("PROD_002", "Apple iPhone 15", "Mobiles", "Apple", 69999, 4.8),
        ("PROD_003", "Redmi Note 13 Pro", "Mobiles", "Xiaomi", 24999, 4.4),
        ("PROD_004", "OnePlus Nord CE 4", "Mobiles", "OnePlus", 24999, 4.3),
        ("PROD_005", "Realme Narzo 70", "Mobiles", "Realme", 15999, 4.2),
        ("PROD_006", "HP Pavilion 15 Laptop", "Electronics", "HP", 58990, 4.4),
        ("PROD_007", "Apple MacBook Air M2", "Electronics", "Apple", 94900, 4.8),
        ("PROD_008", "boAt Airdopes 141", "Electronics", "boAt", 1299, 4.1),
        ("PROD_009", "Sony WH-1000XM5", "Electronics", "Sony", 26990, 4.7),
        ("PROD_010", "Noise ColorFit Pro 4", "Electronics", "Noise", 2499, 4.2),
        ("PROD_011", "SanDisk 128GB Pendrive", "Electronics", "SanDisk", 899, 4.5),
        ("PROD_012", "Logitech Wireless Mouse", "Electronics", "Logitech", 799, 4.4),
        ("PROD_013", "Nike Running Shoes", "Fashion", "Nike", 4495, 4.5),
        ("PROD_014", "Levi's Slim Fit Jeans", "Fashion", "Levi's", 2299, 4.3),
        ("PROD_015", "Puma Sports T-Shirt", "Fashion", "Puma", 1199, 4.2),
        ("PROD_016", "Allen Solly Casual Shirt", "Fashion", "Allen Solly", 1599, 4.1),
        ("PROD_017", "Fastrack Analog Watch", "Fashion", "Fastrack", 1995, 4.3),
        ("PROD_018", "Philips Air Fryer", "Home & Kitchen", "Philips", 7999, 4.5),
        ("PROD_019", "Prestige Induction Cooktop", "Home & Kitchen", "Prestige", 2899, 4.3),
        ("PROD_020", "Milton Thermosteel Flask", "Home & Kitchen", "Milton", 899, 4.6),
        ("PROD_021", "LG 43-inch 4K Smart TV", "Appliances", "LG", 32990, 4.5),
        ("PROD_022", "Whirlpool 240L Refrigerator", "Appliances", "Whirlpool", 23490, 4.4),
        ("PROD_023", "Atomic Habits", "Books", "Penguin", 499, 4.8),
        ("PROD_024", "Clean Code", "Books", "Pearson", 650, 4.7),
        ("PROD_025", "Nivea Moisturizer 400ml", "Beauty", "Nivea", 399, 4.4),
    ]
    df = pd.DataFrame(
        catalog,
        columns=["product_id", "product_name", "category", "brand", "base_price", "avg_rating"],
    )
    df["stock_qty"] = RNG.integers(25, 500, size=len(df))
    return df


def generate_transactions(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    n_orders: int = 2400,
) -> pd.DataFrame:
    """Generate basket-style transactions with realistic co-purchase patterns."""
    cust_ids = customers["customer_id"].to_numpy()
    prod_map = products.set_index("product_id").to_dict("index")
    all_pids = products["product_id"].tolist()

    # Frequent co-purchase bundles for Apriori mining
    bundles = [
        (["PROD_001", "PROD_008", "PROD_010"], 0.11),
        (["PROD_002", "PROD_009", "PROD_007"], 0.08),
        (["PROD_006", "PROD_011", "PROD_012"], 0.12),
        (["PROD_013", "PROD_015", "PROD_020"], 0.11),
        (["PROD_014", "PROD_016", "PROD_017"], 0.10),
        (["PROD_018", "PROD_019", "PROD_020"], 0.09),
        (["PROD_023", "PROD_024"], 0.09),
        (["PROD_003", "PROD_008", "PROD_011"], 0.10),
    ]
    bundle_probs = [b[1] for b in bundles]
    remainder = 1.0 - sum(bundle_probs)
    payment_methods = ["UPI", "Credit Card", "Debit Card", "Cash on Delivery", "Flipkart Pay Later"]
    payment_weights = [0.44, 0.20, 0.14, 0.15, 0.07]

    start_date = datetime(2024, 1, 1)
    rows = []

    for order_idx in range(1, n_orders + 1):
        order_id = f"ORD_{order_idx:05d}"
        # Power-law-like customer frequency so RFM segmentation has clear clusters
        if RNG.random() < 0.35:
            cust_id = RNG.choice(cust_ids[:180])  # Loyal / high-frequency segment
        else:
            cust_id = RNG.choice(cust_ids)

        order_dt = start_date + timedelta(days=int(RNG.integers(0, 700)))
        # Big Billion Days spike in Oct
        if order_dt.month == 10 and RNG.random() < 0.6:
            discount_pct = float(RNG.choice([15, 20, 25, 30]))
        else:
            discount_pct = float(RNG.choice([0, 5, 10, 15, 20], p=[0.25, 0.25, 0.25, 0.15, 0.10]))

        payment = RNG.choice(payment_methods, p=payment_weights)

        roll = RNG.random()
        cum = 0.0
        selected_pids = None
        for b_pids, b_p in bundles:
            cum += b_p
            if roll < cum:
                # Pick 2 or all items from the bundle
                k = min(len(b_pids), int(RNG.integers(2, len(b_pids) + 1)))
                selected_pids = list(RNG.choice(b_pids, size=k, replace=False))
                if RNG.random() < 0.25:
                    extra = RNG.choice(all_pids)
                    if extra not in selected_pids:
                        selected_pids.append(extra)
                break

        if selected_pids is None:
            k = int(RNG.choice([1, 2, 3], p=[0.45, 0.38, 0.17]))
            selected_pids = list(RNG.choice(all_pids, size=k, replace=False))

        for pid in selected_pids:
            pinfo = prod_map[pid]
            qty = int(RNG.choice([1, 2, 3], p=[0.82, 0.14, 0.04]))
            unit_price = float(pinfo["base_price"])
            total_amount = round(unit_price * qty * (1.0 - discount_pct / 100.0), 2)
            is_returned = int(RNG.random() < (0.14 if pinfo["category"] == "Fashion" else 0.05))

            rows.append({
                "order_id": order_id,
                "customer_id": cust_id,
                "product_id": pid,
                "product_name": pinfo["product_name"],
                "category": pinfo["category"],
                "order_date": order_dt.strftime("%Y-%m-%d"),
                "quantity": qty,
                "unit_price": unit_price,
                "discount_pct": discount_pct,
                "total_amount": total_amount,
                "payment_method": payment,
                "is_returned": is_returned,
            })

    df = pd.DataFrame(rows)

    # Inject 8 anomalous / outlier transactions for Anomaly Detection
    anomaly_indices = RNG.choice(len(df), size=8, replace=False)
    for idx in anomaly_indices:
        if RNG.random() < 0.6:
            df.loc[idx, "quantity"] = int(RNG.integers(15, 35))
            df.loc[idx, "total_amount"] = round(
                df.loc[idx, "unit_price"] * df.loc[idx, "quantity"] * 0.9, 2
            )
        else:
            df.loc[idx, "discount_pct"] = 85.0
            df.loc[idx, "total_amount"] = round(df.loc[idx, "unit_price"] * 0.15, 2)

    return df


def generate_monthly_sales(transactions: pd.DataFrame) -> pd.DataFrame:
    tx = transactions.copy()
    tx["order_date"] = pd.to_datetime(tx["order_date"])
    tx["year_month"] = tx["order_date"].dt.to_period("M").astype(str)

    monthly = (
        tx.groupby("year_month", as_index=False)
        .agg(
            total_revenue=("total_amount", "sum"),
            total_orders=("order_id", "nunique"),
            total_units=("quantity", "sum"),
            avg_discount=("discount_pct", "mean"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly["total_revenue"] = monthly["total_revenue"].round(2)
    monthly["avg_discount"] = monthly["avg_discount"].round(2)
    return monthly


def generate_reviews(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    n_reviews: int = 600,
) -> pd.DataFrame:
    positive_templates = [
        "Excellent quality and super fast Flipkart delivery! Worth every rupee.",
        "Amazing product, battery life and build quality are top notch.",
        "Great value for money during Big Billion Days sale. Highly recommended!",
        "Genuine product, neatly packed and delivered ahead of schedule.",
        "Loved the performance and sleek design. Five stars!",
    ]
    neutral_templates = [
        "Product is okay for the price, delivery took a bit longer than expected.",
        "Decent quality, works as described. Nothing extraordinary.",
        "Average experience. Packaging could have been better.",
    ]
    negative_templates = [
        "Worst experience! Product arrived damaged and return pickup was delayed.",
        "Poor quality, stopped working within a week. Very disappointed.",
        "Not worth the money. Battery drains fast and heats up.",
        "Defective item received, customer support response was slow.",
    ]

    cust_ids = customers["customer_id"].to_numpy()
    prod_ids = products["product_id"].to_numpy()
    prod_names = products.set_index("product_id")["product_name"].to_dict()
    start_date = datetime(2024, 2, 1)

    rows = []
    for i in range(1, n_reviews + 1):
        pid = RNG.choice(prod_ids)
        sentiment_roll = RNG.random()
        if sentiment_roll < 0.62:
            rating = int(RNG.choice([4, 5], p=[0.35, 0.65]))
            text = RNG.choice(positive_templates)
            label = "Positive"
        elif sentiment_roll < 0.80:
            rating = 3
            text = RNG.choice(neutral_templates)
            label = "Neutral"
        else:
            rating = int(RNG.choice([1, 2], p=[0.55, 0.45]))
            text = RNG.choice(negative_templates)
            label = "Negative"

        rev_date = (start_date + timedelta(days=int(RNG.integers(0, 650)))).strftime("%Y-%m-%d")
        rows.append({
            "review_id": f"REV_{i:04d}",
            "customer_id": RNG.choice(cust_ids),
            "product_id": pid,
            "product_name": prod_names[pid],
            "rating": rating,
            "review_text": text,
            "sentiment_label": label,
            "review_date": rev_date,
        })

    return pd.DataFrame(rows)


def build_sqlite_db(
    db_path: str,
    customers: pd.DataFrame,
    products: pd.DataFrame,
    transactions: pd.DataFrame,
    monthly_sales: pd.DataFrame,
    reviews: pd.DataFrame,
) -> None:
    if os.path.exists(db_path):
        os.remove(db_path)

    with sqlite3.connect(db_path) as conn:
        customers.to_sql("customers", conn, index=False)
        products.to_sql("products", conn, index=False)
        transactions.to_sql("transactions", conn, index=False)
        monthly_sales.to_sql("monthly_sales", conn, index=False)
        reviews.to_sql("reviews", conn, index=False)

        cur = conn.cursor()
        cur.execute("CREATE INDEX idx_tx_customer ON transactions(customer_id);")
        cur.execute("CREATE INDEX idx_tx_product ON transactions(product_id);")
        cur.execute("CREATE INDEX idx_tx_order ON transactions(order_id);")
        cur.execute("CREATE INDEX idx_rev_product ON reviews(product_id);")
        conn.commit()


def main() -> None:
    customers = generate_customers()
    products = generate_products()
    transactions = generate_transactions(customers, products)
    monthly_sales = generate_monthly_sales(transactions)
    reviews = generate_reviews(customers, products)

    customers.to_csv(os.path.join(DATA_DIR, "customers.csv"), index=False)
    products.to_csv(os.path.join(DATA_DIR, "products.csv"), index=False)
    transactions.to_csv(os.path.join(DATA_DIR, "transactions.csv"), index=False)
    monthly_sales.to_csv(os.path.join(DATA_DIR, "monthly_sales.csv"), index=False)
    reviews.to_csv(os.path.join(DATA_DIR, "reviews.csv"), index=False)

    db_path = os.path.join(DATA_DIR, "flipkart.db")
    build_sqlite_db(db_path, customers, products, transactions, monthly_sales, reviews)

    print(
        f"Generated datasets in {DATA_DIR}:\n"
        f"  customers: {len(customers)} rows\n"
        f"  products: {len(products)} rows\n"
        f"  transactions: {len(transactions)} rows\n"
        f"  monthly_sales: {len(monthly_sales)} rows\n"
        f"  reviews: {len(reviews)} rows\n"
        f"  SQLite DB: {db_path}"
    )


if __name__ == "__main__":
    main()
