"""Core Data Mining techniques for the Flipkart Data Mining Lab.

Implemented cleanly with NumPy, Pandas, and SQLite3:
1. Data Preprocessing & Quality Audit
2. RFM Feature Engineering & K-Means++ Customer Segmentation
3. Apriori Market Basket Association Rule Mining
4. Classification (Decision Tree, Gaussian Naive Bayes, KNN)
5. Time-Series Sales Forecasting (Trend + Moving Average + Exponential Smoothing)
6. Review Text & Sentiment Mining (Lexicon Scoring + TF-IDF Keywords)
7. Transaction Anomaly Detection (Z-Score & IQR)
8. Read-only SQLite Warehouse Querying
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
from collections import Counter
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Data Loading & Preprocessing
# ---------------------------------------------------------------------------

def load_datasets(data_dir: str) -> dict[str, pd.DataFrame]:
    """Load all Flipkart CSV datasets from ``data_dir``."""
    return {
        "customers": pd.read_csv(os.path.join(data_dir, "customers.csv")),
        "products": pd.read_csv(os.path.join(data_dir, "products.csv")),
        "transactions": pd.read_csv(os.path.join(data_dir, "transactions.csv")),
        "monthly_sales": pd.read_csv(os.path.join(data_dir, "monthly_sales.csv")),
        "reviews": pd.read_csv(os.path.join(data_dir, "reviews.csv")),
    }


def preprocess_data(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
) -> dict[str, Any]:
    """Audit data quality, impute missing values, and compute clean summaries."""
    cust = customers.copy()
    tx = transactions.copy()

    missing_before = {
        "customers_age_nulls": int(cust["age"].isna().sum()),
        "transactions_nulls": int(tx.isna().sum().sum()),
        "duplicate_rows": int(tx.duplicated().sum()),
    }

    median_age = float(cust["age"].median())
    cust["age"] = cust["age"].fillna(median_age)
    tx = tx.drop_duplicates().reset_index(drop=True)
    tx["order_date"] = pd.to_datetime(tx["order_date"])

    missing_after = {
        "customers_age_nulls": int(cust["age"].isna().sum()),
        "transactions_nulls": int(tx.isna().sum().sum()),
        "duplicate_rows": int(tx.duplicated().sum()),
    }

    return {
        "customers_clean": cust,
        "transactions_clean": tx,
        "median_age_imputed": median_age,
        "missing_before": missing_before,
        "missing_after": missing_after,
    }


# ---------------------------------------------------------------------------
# 2. RFM Analysis & K-Means++ Clustering
# ---------------------------------------------------------------------------

def compute_rfm(transactions: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency (days), Frequency (unique orders), and Monetary (INR)."""
    tx = transactions.copy()
    tx["order_date"] = pd.to_datetime(tx["order_date"])
    snapshot_date = tx["order_date"].max() + pd.Timedelta(days=1)

    rfm = (
        tx.groupby("customer_id", as_index=False)
        .agg(
            recency=("order_date", lambda s: int((snapshot_date - s.max()).days)),
            frequency=("order_id", "nunique"),
            monetary=("total_amount", "sum"),
        )
    )
    rfm["monetary"] = rfm["monetary"].round(2)
    return rfm


def _silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    unique_labels = np.unique(labels)
    if len(unique_labels) < 2 or len(X) <= len(unique_labels):
        return 0.0
    # Pairwise Euclidean distances
    diff = X[:, None, :] - X[None, :, :]
    dist_mat = np.sqrt((diff ** 2).sum(axis=2))
    scores = []
    for i in range(len(X)):
        own_mask = labels == labels[i]
        own_count = own_mask.sum()
        if own_count <= 1:
            scores.append(0.0)
            continue
        a_i = dist_mat[i, own_mask].sum() / (own_count - 1)
        b_i = min(
            dist_mat[i, labels == lbl].mean()
            for lbl in unique_labels
            if lbl != labels[i]
        )
        denom = max(a_i, b_i)
        scores.append((b_i - a_i) / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


def run_kmeans_rfm(
    rfm_df: pd.DataFrame,
    k: int = 4,
    max_iter: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Run K-Means++ clustering on log-scaled, standardized RFM features."""
    rng = np.random.default_rng(seed)
    features = rfm_df[["recency", "frequency", "monetary"]].to_numpy(dtype=float)
    # Log1p transform to handle skewed monetary/frequency values
    X_log = np.log1p(features)
    mean = X_log.mean(axis=0)
    std = np.where(X_log.std(axis=0) == 0, 1.0, X_log.std(axis=0))
    X = (X_log - mean) / std

    n_samples = len(X)
    k = max(2, min(k, n_samples))

    # K-Means++ initialization
    centroids = np.empty((k, X.shape[1]), dtype=float)
    centroids[0] = X[rng.integers(0, n_samples)]
    for c_idx in range(1, k):
        dists = np.min(((X[:, None, :] - centroids[None, :c_idx, :]) ** 2).sum(axis=2), axis=1)
        probs = dists / dists.sum() if dists.sum() > 0 else np.full(n_samples, 1.0 / n_samples)
        centroids[c_idx] = X[rng.choice(n_samples, p=probs)]

    labels = np.zeros(n_samples, dtype=int)
    for _ in range(max_iter):
        dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dists, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask = labels == c_idx
            if mask.any():
                centroids[c_idx] = X[mask].mean(axis=0)

    inertia = float(sum(((X[labels == c] - centroids[c]) ** 2).sum() for c in range(k)))
    silhouette = _silhouette_score(X, labels)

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
    segment_names = ["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk / Hibernating", "New / Low Spend", "Occasional"]
    name_map = {
        row["cluster"]: segment_names[i] if i < len(segment_names) else f"Segment {i + 1}"
        for i, row in summary.iterrows()
    }
    summary["segment_name"] = summary["cluster"].map(name_map)
    result["segment_name"] = result["cluster"].map(name_map)

    return {
        "clustered_rfm": result,
        "summary": summary.round(2),
        "inertia": round(inertia, 2),
        "silhouette_score": round(silhouette, 4),
    }


# ---------------------------------------------------------------------------
# 3. Apriori Association Rule Mining
# ---------------------------------------------------------------------------

def run_apriori(
    transactions: pd.DataFrame,
    min_support: float = 0.03,
    min_confidence: float = 0.35,
    max_len: int = 3,
) -> dict[str, pd.DataFrame]:
    """Mine frequent itemsets and association rules using the Apriori algorithm."""
    baskets = (
        transactions.groupby("order_id")["product_name"]
        .apply(lambda items: frozenset(items.unique()))
        .tolist()
    )
    n_baskets = len(baskets)
    if n_baskets == 0:
        return {"frequent_itemsets": pd.DataFrame(), "rules": pd.DataFrame()}

    # 1-itemsets
    item_counts: Counter[str] = Counter()
    for b in baskets:
        for item in b:
            item_counts[item] += 1

    freq_sets: dict[frozenset[str], float] = {
        frozenset([item]): count / n_baskets
        for item, count in item_counts.items()
        if (count / n_baskets) >= min_support
    }

    current_level = list(freq_sets.keys())
    k = 2
    while current_level and k <= max_len:
        # Candidate generation (join step)
        candidates: set[frozenset[str]] = set()
        for i in range(len(current_level)):
            for j in range(i + 1, len(current_level)):
                union = current_level[i] | current_level[j]
                if len(union) == k:
                    # Prune step: all (k-1)-subsets must be frequent
                    if all(frozenset(sub) in freq_sets for sub in combinations(union, k - 1)):
                        candidates.add(union)

        next_level: list[frozenset[str]] = []
        for cand in candidates:
            count = sum(1 for b in baskets if cand.issubset(b))
            supp = count / n_baskets
            if supp >= min_support:
                freq_sets[cand] = supp
                next_level.append(cand)

        current_level = next_level
        k += 1

    itemsets_df = pd.DataFrame([
        {
            "itemset": ", ".join(sorted(iset)),
            "length": len(iset),
            "support": round(supp, 4),
        }
        for iset, supp in freq_sets.items()
    ]).sort_values(["support", "length"], ascending=[False, True]).reset_index(drop=True)

    # Generate association rules
    rules_rows = []
    for iset, supp_ab in freq_sets.items():
        if len(iset) < 2:
            continue
        for r in range(1, len(iset)):
            for ant_tuple in combinations(iset, r):
                ant = frozenset(ant_tuple)
                cons = iset - ant
                supp_a = freq_sets.get(ant, 0.0)
                supp_b = freq_sets.get(cons, 0.0)
                if supp_a == 0 or supp_b == 0:
                    continue
                conf = supp_ab / supp_a
                if conf >= min_confidence:
                    lift = conf / supp_b
                    leverage = supp_ab - (supp_a * supp_b)
                    rules_rows.append({
                        "antecedent": ", ".join(sorted(ant)),
                        "consequent": ", ".join(sorted(cons)),
                        "support": round(supp_ab, 4),
                        "confidence": round(conf, 4),
                        "lift": round(lift, 4),
                        "leverage": round(leverage, 4),
                    })

    rules_df = pd.DataFrame(rules_rows)
    if not rules_df.empty:
        rules_df = rules_df.sort_values(["lift", "confidence"], ascending=False).reset_index(drop=True)

    return {
        "frequent_itemsets": itemsets_df,
        "rules": rules_df,
        "total_baskets": n_baskets,
    }


# ---------------------------------------------------------------------------
# 4. Classification (Decision Tree, Gaussian Naive Bayes, KNN)
# ---------------------------------------------------------------------------

class _DecisionTreeNode:
    def __init__(
        self,
        feature_idx: int | None = None,
        threshold: float | None = None,
        left: _DecisionTreeNode | None = None,
        right: _DecisionTreeNode | None = None,
        value: int | None = None,
    ) -> None:
        self.feature_idx = feature_idx
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value


def _gini(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    p1 = float(np.mean(y == 1))
    p0 = 1.0 - p1
    return 1.0 - (p0 ** 2 + p1 ** 2)


def _fit_decision_tree(
    X: np.ndarray,
    y: np.ndarray,
    depth: int = 0,
    max_depth: int = 4,
    min_samples_split: int = 10,
) -> tuple[_DecisionTreeNode, np.ndarray]:
    importances = np.zeros(X.shape[1], dtype=float)
    majority = int(np.mean(y) >= 0.5) if len(y) > 0 else 0

    if depth >= max_depth or len(y) < min_samples_split or len(np.unique(y)) == 1:
        return _DecisionTreeNode(value=majority), importances

    parent_gini = _gini(y)
    best_gain = 0.0
    best_feat = None
    best_thresh = None

    for feat in range(X.shape[1]):
        vals = np.unique(X[:, feat])
        if len(vals) <= 1:
            continue
        # Sample up to 20 candidate thresholds for speed
        if len(vals) > 20:
            thresholds = np.quantile(vals, np.linspace(0.05, 0.95, 20))
        else:
            thresholds = (vals[:-1] + vals[1:]) / 2.0

        for thresh in thresholds:
            left_mask = X[:, feat] <= thresh
            right_mask = ~left_mask
            if left_mask.sum() < 5 or right_mask.sum() < 5:
                continue
            w_left = left_mask.mean()
            gain = parent_gini - (w_left * _gini(y[left_mask]) + (1.0 - w_left) * _gini(y[right_mask]))
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thresh = float(thresh)

    if best_feat is None or best_thresh is None:
        return _DecisionTreeNode(value=majority), importances

    left_mask = X[:, best_feat] <= best_thresh
    left_node, left_imp = _fit_decision_tree(X[left_mask], y[left_mask], depth + 1, max_depth, min_samples_split)
    right_node, right_imp = _fit_decision_tree(X[~left_mask], y[~left_mask], depth + 1, max_depth, min_samples_split)

    importances[best_feat] += best_gain * len(y)
    importances += left_imp + right_imp

    return _DecisionTreeNode(
        feature_idx=best_feat,
        threshold=best_thresh,
        left=left_node,
        right=right_node,
    ), importances


def _predict_tree_one(node: _DecisionTreeNode, row: np.ndarray) -> int:
    if node.value is not None:
        return node.value
    assert node.feature_idx is not None and node.threshold is not None
    if row[node.feature_idx] <= node.threshold:
        assert node.left is not None
        return _predict_tree_one(node.left, row)
    assert node.right is not None
    return _predict_tree_one(node.right, row)


def _fit_predict_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    classes = [0, 1]
    priors = {}
    means = {}
    vars_ = {}
    eps = 1e-6
    for c in classes:
        Xc = X_train[y_train == c]
        priors[c] = np.log(max(len(Xc), 1) / len(X_train))
        means[c] = Xc.mean(axis=0)
        vars_[c] = Xc.var(axis=0) + eps

    preds = []
    for row in X_test:
        scores = {}
        for c in classes:
            log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * vars_[c]) + ((row - means[c]) ** 2) / vars_[c])
            scores[c] = priors[c] + log_lik
        preds.append(1 if scores[1] > scores[0] else 0)
    return np.array(preds, dtype=int)


def _fit_predict_knn(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, k: int = 5) -> np.ndarray:
    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) == 0, 1.0, X_train.std(axis=0))
    Xtr = (X_train - mean) / std
    Xte = (X_test - mean) / std
    dists = np.sqrt(((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2))
    nn_idx = np.argsort(dists, axis=1)[:, :k]
    return (y_train[nn_idx].mean(axis=1) >= 0.5).astype(int)


def run_classification(
    customers: pd.DataFrame,
    transactions: pd.DataFrame,
    model_type: str = "Decision Tree",
    test_size: float = 0.2,
    seed: int = 42,
) -> dict[str, Any]:
    """Predict whether a customer is a High-Value Buyer (top 30% spend)."""
    cust = customers.copy()
    cust["age"] = cust["age"].fillna(cust["age"].median())

    tx = transactions.copy()
    tx["is_fashion"] = (tx["category"] == "Fashion").astype(int)

    agg = tx.groupby("customer_id", as_index=False).agg(
        total_orders=("order_id", "nunique"),
        total_items=("quantity", "sum"),
        avg_discount=("discount_pct", "mean"),
        return_rate=("is_returned", "mean"),
        fashion_ratio=("is_fashion", "mean"),
        total_spend=("total_amount", "sum"),
    )

    df = cust.merge(agg, on="customer_id", how="inner")
    spend_threshold = float(df["total_spend"].quantile(0.70))
    df["high_value_buyer"] = (df["total_spend"] >= spend_threshold).astype(int)

    feature_cols = ["age", "is_plus_member", "total_orders", "total_items", "avg_discount", "return_rate", "fashion_ratio"]
    X = df[feature_cols].to_numpy(dtype=float)
    y = df["high_value_buyer"].to_numpy(dtype=int)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(df))
    split = int(len(df) * (1.0 - test_size))
    train_idx, test_idx = idx[:split], idx[split:]

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    feat_imp_df = pd.DataFrame()
    if model_type == "Decision Tree":
        tree, raw_imp = _fit_decision_tree(X_train, y_train, max_depth=4)
        y_pred = np.array([_predict_tree_one(tree, row) for row in X_test], dtype=int)
        total_imp = raw_imp.sum() if raw_imp.sum() > 0 else 1.0
        feat_imp_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": np.round(raw_imp / total_imp, 4),
        }).sort_values("importance", ascending=False).reset_index(drop=True)
    elif model_type == "Gaussian Naive Bayes":
        y_pred = _fit_predict_naive_bayes(X_train, y_train, X_test)
    else:
        y_pred = _fit_predict_knn(X_train, y_train, X_test, k=5)

    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())

    accuracy = (tp + tn) / max(len(y_test), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (2 * precision * recall) / max(precision + recall, 1e-9)

    return {
        "model_type": model_type,
        "spend_threshold": round(spend_threshold, 2),
        "train_samples": len(train_idx),
        "test_samples": len(test_idx),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "confusion_matrix": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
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
    """Forecast monthly revenue using Linear Trend, Moving Average, and Exponential Smoothing."""
    df = monthly_sales.sort_values("year_month").reset_index(drop=True).copy()
    y = df["total_revenue"].to_numpy(dtype=float)
    n = len(y)
    t = np.arange(n, dtype=float)

    # Linear regression trend
    slope, intercept = np.polyfit(t, y, 1)
    trend_fit = slope * t + intercept

    # Moving average
    df["moving_avg"] = df["total_revenue"].rolling(window=ma_window, min_periods=1).mean().round(2)

    # Simple exponential smoothing
    ses = [y[0]]
    for i in range(1, n):
        ses.append(alpha * y[i] + (1.0 - alpha) * ses[-1])
    df["exp_smoothing"] = np.round(ses, 2)
    df["linear_trend"] = np.round(trend_fit, 2)

    rmse_trend = float(np.sqrt(np.mean((y - trend_fit) ** 2)))
    rmse_ses = float(np.sqrt(np.mean((y - np.array(ses)) ** 2)))

    last_period = pd.Period(df["year_month"].iloc[-1], freq="M")
    future_rows = []
    last_ma = float(df["total_revenue"].iloc[-ma_window:].mean())
    last_ses = float(ses[-1])
    for step in range(1, horizon + 1):
        fut_period = str(last_period + step)
        fut_t = n - 1 + step
        future_rows.append({
            "year_month": fut_period,
            "trend_forecast": round(float(slope * fut_t + intercept), 2),
            "moving_avg_forecast": round(last_ma, 2),
            "exp_smoothing_forecast": round(last_ses, 2),
        })

    return {
        "historical": df,
        "forecast": pd.DataFrame(future_rows),
        "slope_per_month": round(float(slope), 2),
        "rmse_trend": round(rmse_trend, 2),
        "rmse_ses": round(rmse_ses, 2),
    }


# ---------------------------------------------------------------------------
# 6. Sentiment & Text Mining on Reviews
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "excellent", "super", "fast", "worth", "amazing", "top", "great",
    "recommended", "genuine", "neatly", "loved", "sleek", "five", "stars",
}
NEGATIVE_WORDS = {
    "worst", "damaged", "delayed", "poor", "stopped", "disappointed",
    "not", "drains", "heats", "defective", "slow",
}
STOPWORDS = {
    "the", "and", "for", "was", "are", "with", "been", "have", "within",
    "is", "to", "of", "in", "a", "it", "be", "on", "this", "that",
}


def analyze_reviews(reviews: pd.DataFrame) -> dict[str, Any]:
    """Perform lexicon sentiment scoring and TF-IDF keyword extraction."""
    df = reviews.copy()

    def score_text(text: str) -> tuple[int, str]:
        tokens = re.findall(r"[a-z]+", str(text).lower())
        pos = sum(1 for tok in tokens if tok in POSITIVE_WORDS)
        neg = sum(1 for tok in tokens if tok in NEGATIVE_WORDS)
        score = pos - neg
        if score > 0:
            pred = "Positive"
        elif score < 0:
            pred = "Negative"
        else:
            pred = "Neutral"
        return score, pred

    scored = df["review_text"].apply(score_text)
    df["polarity_score"] = [s[0] for s in scored]
    df["predicted_sentiment"] = [s[1] for s in scored]

    match_acc = float((df["predicted_sentiment"] == df["sentiment_label"]).mean())

    # Top keywords per sentiment using TF-IDF weighting
    docs_tokens = [
        [w for w in re.findall(r"[a-z]+", str(t).lower()) if w not in STOPWORDS and len(w) > 2]
        for t in df["review_text"]
    ]
    n_docs = len(docs_tokens)
    df_counts: Counter[str] = Counter()
    for toks in docs_tokens:
        df_counts.update(set(toks))

    keyword_tables: dict[str, pd.DataFrame] = {}
    for sent in ["Positive", "Negative"]:
        mask = df["sentiment_label"] == sent
        tf: Counter[str] = Counter()
        for toks, is_match in zip(docs_tokens, mask):
            if is_match:
                tf.update(toks)
        rows = []
        for word, count in tf.items():
            idf = math.log((1 + n_docs) / (1 + df_counts[word])) + 1.0
            rows.append({"keyword": word, "frequency": count, "tfidf_score": round(count * idf, 2)})
        keyword_tables[sent] = (
            pd.DataFrame(rows).sort_values("tfidf_score", ascending=False).head(10).reset_index(drop=True)
            if rows
            else pd.DataFrame(columns=["keyword", "frequency", "tfidf_score"])
        )

    return {
        "scored_reviews": df,
        "lexicon_accuracy": round(match_acc, 4),
        "sentiment_distribution": df["sentiment_label"].value_counts().reset_index().rename(
            columns={"index": "sentiment_label", "count": "count"}
        ),
        "top_positive_keywords": keyword_tables["Positive"],
        "top_negative_keywords": keyword_tables["Negative"],
    }


# ---------------------------------------------------------------------------
# 7. Anomaly / Outlier Detection
# ---------------------------------------------------------------------------

def detect_transaction_anomalies(
    transactions: pd.DataFrame,
    z_threshold: float = 3.0,
) -> dict[str, Any]:
    """Detect anomalous transactions using Z-score on quantity, discount, and amount."""
    df = transactions.copy()
    cols = ["quantity", "discount_pct", "total_amount"]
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

def run_sql_query(db_path: str, query: str) -> pd.DataFrame:
    """Execute a read-only SELECT query against ``flipkart.db``."""
    cleaned = query.strip().lstrip(";")
    if not cleaned.lower().startswith("select"):
        raise ValueError("Only read-only SELECT queries are permitted in the lab.")
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query(cleaned, conn)
