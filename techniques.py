"""Core Data Mining & Preprocessing Engine for the Flipkart E-Commerce Analytics Platform.

Adapts the existing techniques.py architecture to the real e-commerce
Public Dataset by Olist using Pandas, NumPy, SQLite3, Scikit-learn, MLxtend, and VADER.
"""

from __future__ import annotations

import os
import re
import sqlite3
from typing import Any

import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules  # type: ignore[import-untyped]
from mlxtend.preprocessing import TransactionEncoder  # type: ignore[import-untyped]
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import Binarizer, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore[import-untyped]


# ---------------------------------------------------------------------------
# 1. Data Loading & Preprocessing Audit
# ---------------------------------------------------------------------------

def load_datasets(data_dir: str) -> dict[str, pd.DataFrame]:
    """Load processed Olist datasets from ``data/processed`` (or ``data_dir``)."""
    proc_dir = os.path.join(data_dir, "processed") if os.path.isdir(os.path.join(data_dir, "processed")) else data_dir
    return {
        "customers": pd.read_csv(os.path.join(proc_dir, "customers.csv")),
        "products": pd.read_csv(os.path.join(proc_dir, "products.csv")),
        "transactions": pd.read_csv(os.path.join(proc_dir, "transactions.csv")),
        "monthly_sales": pd.read_csv(os.path.join(proc_dir, "monthly_sales.csv")),
        "reviews": pd.read_csv(os.path.join(proc_dir, "reviews.csv")),
        "cancelled_orders": pd.read_csv(os.path.join(proc_dir, "cancelled_orders.csv")),
    }


ALLOWED_RAW_FILES = {
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
}


def load_raw_csv(raw_dir: str, filename: str) -> pd.DataFrame:
    """Load an allowlisted raw Olist CSV file from ``data/raw`` safely."""
    safe_name = os.path.basename(filename)
    if safe_name != filename or safe_name not in ALLOWED_RAW_FILES:
        raise ValueError(f"Access denied: '{filename}' is not an allowlisted raw dataset.")
    return pd.read_csv(os.path.join(raw_dir, safe_name))


def get_missing_value_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Return per-column missing count, percentage, and dtype."""
    null_counts = df.isna().sum()
    return pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "missing_count": [int(null_counts[c]) for c in df.columns],
        "missing_pct": [round(100.0 * float(null_counts[c]) / max(len(df), 1), 2) for c in df.columns],
    }).sort_values("missing_count", ascending=False).reset_index(drop=True)


def preprocess_data(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
) -> dict[str, Any]:
    """Audit missing values & duplicates and return cleaned DataFrames."""
    cust = customers.copy()
    tx = transactions.copy()

    missing_before = {
        "customers_nulls": int(cust.isna().sum().sum()),
        "transactions_nulls": int(tx.isna().sum().sum()),
        "duplicate_rows": int(tx.duplicated().sum()),
    }

    tx = tx.drop_duplicates().reset_index(drop=True)
    for num_col in ["price", "freight_value", "total_amount", "product_weight_g", "delivery_days"]:
        if num_col in tx.columns and tx[num_col].isna().any():
            tx[num_col] = tx[num_col].fillna(float(tx[num_col].median()))

    for cat_col in ["category", "payment_method", "customer_state", "customer_city"]:
        if cat_col in tx.columns and tx[cat_col].isna().any():
            tx[cat_col] = tx[cat_col].fillna("Unknown")

    if "order_purchase_timestamp" in tx.columns:
        tx["order_purchase_timestamp"] = pd.to_datetime(tx["order_purchase_timestamp"], errors="coerce")

    missing_after = {
        "customers_nulls": int(cust.isna().sum().sum()),
        "transactions_nulls": int(tx.isna().sum().sum()),
        "duplicate_rows": int(tx.duplicated().sum()),
    }

    return {
        "customers_clean": cust,
        "transactions_clean": tx,
        "missing_before": missing_before,
        "missing_after": missing_after,
    }


def create_engineered_features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Create analytical e-commerce features on real Olist transactions."""
    df = transactions.copy()
    df["freight_ratio"] = np.where(df["price"] > 0, df["freight_value"] / df["price"], 0.0).round(4)
    df["is_high_installment"] = (df["payment_installments"] >= 6).astype(int)
    if "order_delivered_customer_date" in df.columns and "order_estimated_delivery_date" in df.columns:
        deliv = pd.to_datetime(df["order_delivered_customer_date"], errors="coerce")
        est = pd.to_datetime(df["order_estimated_delivery_date"], errors="coerce")
        df["is_late_delivery"] = (deliv > est).fillna(False).astype(int)
    else:
        df["is_late_delivery"] = 0
    return df


def discretize_feature(
    df: pd.DataFrame,
    column: str = "total_amount",
    bins: int = 4,
    strategy: str = "quantile",
) -> pd.DataFrame:
    """Discretize a continuous numeric column into labeled buckets."""
    series = df[column].dropna()
    if series.empty:
        return pd.DataFrame(columns=["bucket", "count", "pct"])
    labels = [f"Bin {i + 1}" for i in range(bins)]
    if strategy == "quantile":
        binned = pd.qcut(series, q=bins, labels=labels, duplicates="drop")
    else:
        binned = pd.cut(series, bins=bins, labels=labels, duplicates="drop")
    summary = binned.value_counts().sort_index().reset_index()
    summary.columns = ["bucket", "count"]
    summary["pct"] = (100.0 * summary["count"] / max(len(series), 1)).round(2)
    return summary


def binarize_feature(
    df: pd.DataFrame,
    column: str = "total_amount",
    threshold: float | None = None,
) -> dict[str, Any]:
    """Binarize a continuous numeric column into 0/1 using sklearn Binarizer."""
    series = df[[column]].dropna().head(5000)
    if series.empty:
        return {"threshold": 0.0, "summary": pd.DataFrame(), "sample": pd.DataFrame()}
    thresh = float(series[column].median()) if threshold is None else float(threshold)
    bin_arr = Binarizer(threshold=thresh).fit_transform(series.to_numpy())
    out_df = series.copy()
    out_df["binary_flag"] = bin_arr.astype(int).ravel()
    summary = out_df["binary_flag"].value_counts().sort_index().reset_index()
    summary.columns = ["binary_flag", "count"]
    summary["label"] = summary["binary_flag"].map({0: f"<= {thresh:.2f}", 1: f"> {thresh:.2f}"})
    return {"threshold": round(thresh, 2), "summary": summary, "sample": out_df.head(10)}


def select_feature_subset(
    transactions: pd.DataFrame,
    k: int = 4,
) -> pd.DataFrame:
    """Select top-k numeric predictors of total_amount_inr using ANOVA F-test (SelectKBest)."""
    df = create_engineered_features(transactions)
    target_col = "total_amount_inr" if "total_amount_inr" in df.columns else "total_amount"
    freight_col = "freight_value_inr" if "freight_value_inr" in df.columns else "freight_value"
    candidates = [
        freight_col,
        "freight_ratio",
        "payment_installments",
        "product_weight_g",
        "product_photos_qty",
        "delivery_days",
        "is_high_installment",
        "is_late_delivery",
    ]
    sub = df[candidates + [target_col]].dropna().head(10000)
    if len(sub) < 10:
        return pd.DataFrame(columns=["feature", "f_score", "p_value", "selected"])
    X = sub[candidates].to_numpy(dtype=float)
    y = sub[target_col].to_numpy(dtype=float)
    k = max(1, min(k, len(candidates)))
    selector = SelectKBest(score_func=f_regression, k=k)
    selector.fit(X, y)
    mask = selector.get_support()
    scores_arr = np.asarray(selector.scores_ if selector.scores_ is not None else np.zeros(len(candidates)), dtype=float)
    pvals_arr = np.asarray(selector.pvalues_ if selector.pvalues_ is not None else np.ones(len(candidates)), dtype=float)
    return pd.DataFrame({
        "feature": candidates,
        "f_score": np.round(np.nan_to_num(scores_arr, nan=0.0), 2),
        "p_value": np.round(np.nan_to_num(pvals_arr, nan=1.0), 6),
        "selected": mask,
    }).sort_values("f_score", ascending=False).reset_index(drop=True)


def normalize_features(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "standard",
) -> dict[str, pd.DataFrame]:
    """Transform numeric columns using Standard (Z-Score), Min-Max, or Log1p scaling."""
    sub = df[columns].dropna().head(5000).copy()
    if sub.empty:
        return {"before_stats": pd.DataFrame(), "after_stats": pd.DataFrame(), "scaled_sample": pd.DataFrame()}
    before_stats = sub.agg(["mean", "std", "min", "max"]).T.round(3).reset_index().rename(columns={"index": "feature"})

    if method == "log1p":
        scaled_arr = np.log1p(sub.clip(lower=0).to_numpy(dtype=float))
    elif method == "minmax":
        scaled_arr = MinMaxScaler().fit_transform(sub)
    else:
        scaled_arr = StandardScaler().fit_transform(sub)

    scaled_df = pd.DataFrame(scaled_arr, columns=columns)
    after_stats = scaled_df.agg(["mean", "std", "min", "max"]).T.round(3).reset_index().rename(columns={"index": "feature"})

    return {
        "before_stats": before_stats,
        "after_stats": after_stats,
        "scaled_sample": scaled_df.head(10).round(4),
    }


def run_pca_reduction(
    df: pd.DataFrame,
    columns: list[str],
    n_components: int = 2,
) -> dict[str, Any]:
    """Perform PCA dimensionality reduction on standardized numeric features."""
    sub = df[columns].dropna().head(5000).copy()
    X_scaled = StandardScaler().fit_transform(sub)
    n_comp = min(n_components, len(columns))
    pca = PCA(n_components=n_comp, random_state=42)
    components = pca.fit_transform(X_scaled)
    proj_df = pd.DataFrame(components, columns=[f"PC{i + 1}" for i in range(n_comp)])
    variance_df = pd.DataFrame({
        "component": [f"PC{i + 1}" for i in range(n_comp)],
        "explained_variance_ratio": np.round(pca.explained_variance_ratio_, 4),
        "cumulative_variance": np.round(np.cumsum(pca.explained_variance_ratio_), 4),
    })
    return {"projection": proj_df, "variance": variance_df}


def sample_dataset(
    df: pd.DataFrame,
    n_rows: int = 500,
    stratify_col: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Return a random or stratified sample from ``df``."""
    n_rows = min(n_rows, len(df))
    if stratify_col and stratify_col in df.columns:
        frac = n_rows / max(len(df), 1)
        parts = [
            g.sample(max(1, int(round(len(g) * frac))), random_state=seed)
            for _, g in df.groupby(stratify_col)
        ]
        return pd.concat(parts, ignore_index=True).head(n_rows)
    return df.sample(n=n_rows, random_state=seed).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. RFM Analysis & K-Means Clustering (Scikit-learn)
# ---------------------------------------------------------------------------

def compute_rfm(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency (days), Frequency (unique orders), and Monetary (INR) per unique customer."""
    tx = transactions.copy()
    tx["order_purchase_timestamp"] = pd.to_datetime(tx["order_purchase_timestamp"], errors="coerce")
    snapshot_date = tx["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    id_col = "customer_unique_id" if "customer_unique_id" in tx.columns else "customer_id"
    amt_col = "total_amount_inr" if "total_amount_inr" in tx.columns else "total_amount"
    rfm = (
        tx.groupby(id_col, as_index=False)
        .agg(
            recency=("order_purchase_timestamp", lambda s: int((snapshot_date - s.max()).days)),
            frequency=("order_id", "nunique"),
            monetary=(amt_col, "sum"),
        )
        .rename(columns={id_col: "customer_id"})
    )
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def run_kmeans_rfm(
    rfm_df: pd.DataFrame,
    k: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Scikit-learn KMeans on log-scaled, standardized RFM features."""
    X_raw = rfm_df[["recency", "frequency", "monetary"]].clip(lower=0).to_numpy(dtype=float)
    X_log = np.log1p(X_raw)
    X = StandardScaler().fit_transform(X_log)

    k = max(2, min(k, len(X)))
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X)

    sample_n = min(5000, len(X))
    sil = float(silhouette_score(X, labels, sample_size=sample_n, random_state=seed)) if len(np.unique(labels)) > 1 else 0.0

    result = rfm_df.copy()
    result["cluster"] = labels

    summary = (
        result.groupby("cluster", as_index=False)
        .agg(
            customers=("customer_id", "count"),
            avg_recency=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
        )
        .sort_values("avg_monetary", ascending=False)
        .reset_index(drop=True)
    )
    segment_names = [
        "Champions",
        "Loyal Customers",
        "Potential Loyalists",
        "At-Risk / Hibernating",
        "New / Low Spend",
        "Occasional",
    ]
    name_map = {
        cluster_id: segment_names[i] if i < len(segment_names) else f"Segment {i + 1}"
        for i, cluster_id in enumerate(summary["cluster"].tolist())
    }
    summary["segment_name"] = summary["cluster"].map(name_map)
    result["segment_name"] = result["cluster"].map(name_map)

    return {
        "clustered_rfm": result,
        "summary": summary.round(2),
        "inertia": round(float(km.inertia_), 2),
        "silhouette_score": round(sil, 4),
    }


# ---------------------------------------------------------------------------
# 3. Market Basket Analysis (MLxtend Apriori)
# ---------------------------------------------------------------------------

def run_apriori(
    transactions: pd.DataFrame,
    min_support: float = 0.005,
    min_confidence: float = 0.10,
    max_len: int = 2,
) -> dict[str, Any]:
    """Mine frequent category co-purchase rules on multi-category Olist orders using MLxtend."""
    order_cats = transactions.groupby("order_id")["category"].unique()
    multi_baskets = [list(cats) for cats in order_cats if len(cats) >= 2]
    total_orders = len(order_cats)
    n_multi = len(multi_baskets)

    if n_multi == 0:
        return {
            "frequent_itemsets": pd.DataFrame(),
            "rules": pd.DataFrame(),
            "total_baskets": total_orders,
            "multi_category_baskets": 0,
        }

    te = TransactionEncoder()
    te_arr = te.fit_transform(multi_baskets)
    basket_df = pd.DataFrame(te_arr, columns=te.columns_)

    freq_df = apriori(basket_df, min_support=min_support, use_colnames=True, max_len=max_len)
    if freq_df.empty:
        return {
            "frequent_itemsets": pd.DataFrame(),
            "rules": pd.DataFrame(),
            "total_baskets": total_orders,
            "multi_category_baskets": n_multi,
        }

    itemsets_out = freq_df.copy()
    itemsets_out["length"] = itemsets_out["itemsets"].apply(len)
    itemsets_out["itemset"] = itemsets_out["itemsets"].apply(lambda s: ", ".join(sorted(s)))
    itemsets_out["support"] = itemsets_out["support"].round(4)
    itemsets_out = itemsets_out[["itemset", "length", "support"]].sort_values("support", ascending=False).reset_index(drop=True)

    rules_raw = association_rules(freq_df, metric="confidence", min_threshold=min_confidence)
    if rules_raw.empty:
        rules_out = pd.DataFrame()
    else:
        rules_out = pd.DataFrame({
            "antecedent": rules_raw["antecedents"].apply(lambda s: ", ".join(sorted(s))),
            "consequent": rules_raw["consequents"].apply(lambda s: ", ".join(sorted(s))),
            "support": rules_raw["support"].round(4),
            "confidence": rules_raw["confidence"].round(4),
            "lift": rules_raw["lift"].round(4),
            "leverage": rules_raw["leverage"].round(4),
        }).sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    return {
        "frequent_itemsets": itemsets_out,
        "rules": rules_out,
        "total_baskets": total_orders,
        "multi_category_baskets": n_multi,
    }


# ---------------------------------------------------------------------------
# 4. Classification (Scikit-learn: Decision Tree, Naive Bayes, KNN)
# ---------------------------------------------------------------------------

def run_classification(
    transactions: pd.DataFrame,
    model_type: str = "Decision Tree",
    test_size: float = 0.2,
    sample_limit: int = 20000,
    seed: int = 42,
) -> dict[str, Any]:
    """Predict High-Value Order (top 25% total_amount_inr) using Scikit-learn classifiers."""
    df = create_engineered_features(transactions)
    amt_col = "total_amount_inr" if "total_amount_inr" in df.columns else "total_amount"
    freight_col = "freight_value_inr" if "freight_value_inr" in df.columns else "freight_value"
    feature_cols = [
        freight_col,
        "freight_ratio",
        "payment_installments",
        "product_weight_g",
        "product_photos_qty",
        "delivery_days",
    ]
    df = df.dropna(subset=feature_cols + [amt_col]).copy()
    if len(df) > sample_limit:
        df = df.sample(n=sample_limit, random_state=seed).reset_index(drop=True)

    threshold = float(df[amt_col].quantile(0.75))
    y = (df[amt_col] >= threshold).astype(int).to_numpy()
    X = df[feature_cols].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    feat_imp_df = pd.DataFrame()
    if model_type == "Decision Tree":
        clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=seed)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        feat_imp_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": np.round(clf.feature_importances_, 4),
        }).sort_values("importance", ascending=False).reset_index(drop=True)
    elif model_type == "Gaussian Naive Bayes":
        clf = GaussianNB()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
    else:
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        clf = KNeighborsClassifier(n_neighbors=7)
        clf.fit(X_train_s, y_train)
        y_pred = clf.predict(X_test_s)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "model_type": model_type,
        "amount_threshold": round(threshold, 2),
        "sample_size": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
        "feature_importances": feat_imp_df,
    }


# ---------------------------------------------------------------------------
# 5. Time-Series Sales Forecasting
# ---------------------------------------------------------------------------

def forecast_monthly_sales(
    monthly_sales: pd.DataFrame,
    horizon: int = 4,
    ma_window: int = 3,
    alpha: float = 0.4,
) -> dict[str, Any]:
    """Forecast monthly revenue (INR) using Linear Trend, Moving Average, and Exponential Smoothing."""
    # Exclude partial tail/head months with < 50 orders when fitting trend if sufficient full months exist
    df = monthly_sales.sort_values("year_month").reset_index(drop=True).copy()
    full_months = df[df["total_orders"] >= 50].reset_index(drop=True)
    if len(full_months) >= 6:
        df = full_months

    rev_col = "total_revenue_inr" if "total_revenue_inr" in df.columns else "total_revenue"
    y = df[rev_col].to_numpy(dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)

    slope, intercept = np.polyfit(t, y, 1)
    trend_fit = slope * t + intercept
    df["moving_avg_inr"] = df[rev_col].rolling(window=ma_window, min_periods=1).mean().round(2)

    ses = [y[0]]
    for i in range(1, n):
        ses.append(alpha * y[i] + (1.0 - alpha) * ses[-1])
    df["exp_smoothing_inr"] = np.round(ses, 2)
    df["linear_trend_inr"] = np.round(trend_fit, 2)

    rmse_trend = float(np.sqrt(np.mean((y - trend_fit) ** 2)))
    rmse_ses = float(np.sqrt(np.mean((y - np.array(ses)) ** 2)))

    last_period = pd.Period(df["year_month"].iloc[-1], freq="M")
    future_rows = []
    last_ma = float(df[rev_col].iloc[-ma_window:].mean())
    last_ses = float(ses[-1])
    for step in range(1, horizon + 1):
        fut_period = str(last_period + step)
        fut_t = n - 1 + step
        future_rows.append({
            "year_month": fut_period,
            "trend_forecast_inr": round(float(slope * fut_t + intercept), 2),
            "moving_avg_forecast_inr": round(last_ma, 2),
            "exp_smoothing_forecast_inr": round(last_ses, 2),
        })

    return {
        "historical": df,
        "forecast": pd.DataFrame(future_rows),
        "slope_per_month": round(float(slope), 2),
        "rmse_trend": round(rmse_trend, 2),
        "rmse_ses": round(rmse_ses, 2),
    }


# ---------------------------------------------------------------------------
# 6. Customer Review Analysis (VADER + TF-IDF)
# ---------------------------------------------------------------------------

_VADER = SentimentIntensityAnalyzer()


def score_single_review(text: str) -> dict[str, Any]:
    """Score a single review text with VADER polarity analyzer."""
    scores = _VADER.polarity_scores(str(text))
    comp = float(scores["compound"])
    if comp >= 0.05:
        label = "Positive"
    elif comp <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {
        "compound": round(comp, 4),
        "pos": round(float(scores["pos"]), 3),
        "neu": round(float(scores["neu"]), 3),
        "neg": round(float(scores["neg"]), 3),
        "predicted_sentiment": label,
    }


def analyze_reviews(reviews: pd.DataFrame, max_rows: int = 15000) -> dict[str, Any]:
    """Analyze real Olist customer reviews (rating distribution, VADER scoring, TF-IDF terms)."""
    df = reviews.copy()
    score_dist = (
        df["review_score"]
        .value_counts()
        .sort_index()
        .reset_index()
    )
    score_dist.columns = ["review_score", "count"]

    sent_dist = df["sentiment_label"].value_counts().reset_index()
    sent_dist.columns = ["sentiment_label", "count"]

    commented = df[df["review_comment_message"].fillna("").str.strip() != ""].copy()
    if len(commented) > max_rows:
        commented = commented.sample(n=max_rows, random_state=42).reset_index(drop=True)

    if commented.empty:
        return {
            "total_reviews": len(df),
            "commented_reviews": 0,
            "avg_rating": round(float(df["review_score"].mean()), 2),
            "score_distribution": score_dist,
            "sentiment_distribution": sent_dist,
            "vader_sample": pd.DataFrame(),
            "top_positive_terms": pd.DataFrame(),
            "top_negative_terms": pd.DataFrame(),
        }

    vader_compounds = [_VADER.polarity_scores(t)["compound"] for t in commented["review_comment_message"]]
    commented["vader_compound"] = np.round(vader_compounds, 4)
    commented["vader_sentiment"] = [
        "Positive" if c >= 0.05 else ("Negative" if c <= -0.05 else "Neutral")
        for c in vader_compounds
    ]

    def top_terms(texts: Any) -> pd.DataFrame:
        if len(texts) < 10:
            return pd.DataFrame(columns=["term", "tfidf_score"])
        vec = TfidfVectorizer(max_features=150, min_df=5, token_pattern=r"(?u)\b[a-zA-ZÀ-ÿ]{3,}\b")
        mat = vec.fit_transform(pd.Series(texts).astype(str))
        means = np.asarray(mat.mean(axis=0)).ravel()  # type: ignore[union-attr]
        terms = vec.get_feature_names_out()
        top_idx = np.argsort(means)[::-1][:10]
        return pd.DataFrame({
            "term": [terms[i] for i in top_idx],
            "tfidf_score": [round(float(means[i]), 4) for i in top_idx],
        })

    pos_texts = commented[commented["review_score"] >= 4]["review_comment_message"]
    neg_texts = commented[commented["review_score"] <= 2]["review_comment_message"]

    return {
        "total_reviews": len(df),
        "commented_reviews": int((df["review_comment_message"].fillna("").str.strip() != "").sum()),
        "avg_rating": round(float(df["review_score"].mean()), 2),
        "score_distribution": score_dist,
        "sentiment_distribution": sent_dist,
        "vader_sample": commented[[
            "review_id", "order_id", "review_score", "sentiment_label",
            "review_comment_message", "vader_compound", "vader_sentiment",
        ]].head(15),
        "top_positive_terms": top_terms(pos_texts),
        "top_negative_terms": top_terms(neg_texts),
    }


# ---------------------------------------------------------------------------
# 7. Transaction Anomaly Detection
# ---------------------------------------------------------------------------

def detect_transaction_anomalies(
    transactions: pd.DataFrame,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Detect anomalous transactions using Z-score on INR price, freight, and total_amount_inr."""
    df = transactions.copy()
    cols = (
        ["price_inr", "freight_value_inr", "total_amount_inr"]
        if "total_amount_inr" in df.columns
        else ["price", "freight_value", "total_amount"]
    )
    z_scores = pd.DataFrame(index=df.index)
    for col in cols:
        mean = df[col].mean()
        std = df[col].std()
        z_scores[f"z_{col}"] = (df[col] - mean) / (std if std > 0 else 1.0)

    max_z = z_scores.abs().max(axis=1)
    df["max_z_score"] = max_z.round(2)
    df["is_anomaly"] = max_z > z_threshold
    anomalies = df[df["is_anomaly"]].sort_values("max_z_score", ascending=False).reset_index(drop=True)

    return {
        "all_transactions": df,
        "anomalies": anomalies,
        "anomaly_count": int(df["is_anomaly"].sum()),
        "anomaly_rate_pct": round(100.0 * float(df["is_anomaly"].mean()), 2),
    }


# ---------------------------------------------------------------------------
# 8. SQLite Warehouse Query Helper
# ---------------------------------------------------------------------------

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


def run_sql_query(db_path: str, query: str) -> pd.DataFrame:
    """Execute a validated single-statement read-only SELECT query against ``olist.db``."""
    cleaned = query.strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")
    if ";" in cleaned:
        raise ValueError("Multi-statement SQL queries are not permitted.")
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not permitted.")
    if not cleaned.lower().startswith("select"):
        raise ValueError("Only read-only SELECT queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise ValueError("Query contains forbidden SQL keywords.")

    abs_db = os.path.abspath(db_path)
    with sqlite3.connect(f"file:{abs_db}?mode=ro", uri=True, timeout=5.0) as conn:
        return pd.read_sql_query(cleaned, conn)
