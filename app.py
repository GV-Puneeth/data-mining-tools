"""Flipkart Data Mining Lab — Interactive Streamlit Dashboard."""

from __future__ import annotations

import os

import altair as alt
import pandas as pd
import streamlit as st

import techniques as tech

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "flipkart.db")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.png")

st.set_page_config(
    page_title="Flipkart Data Mining Lab",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle Flipkart-themed styling
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; }
    .fk-banner {
        background: linear-gradient(90deg, #2874f0 0%, #1b5bd6 100%);
        color: white;
        padding: 1rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1.2rem;
    }
    .fk-banner h1 { margin: 0; font-size: 1.7rem; color: #ffe500; }
    .fk-banner p { margin: 0.25rem 0 0 0; font-size: 0.95rem; opacity: 0.95; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_data() -> dict[str, pd.DataFrame]:
    return tech.load_datasets(DATA_DIR)


datasets = get_data()
prep = tech.preprocess_data(datasets["customers"], datasets["transactions"])
customers_clean = prep["customers_clean"]
transactions_clean = prep["transactions_clean"]
products = datasets["products"]
monthly_sales = datasets["monthly_sales"]
reviews = datasets["reviews"]

# Sidebar navigation
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=96)
    st.title("Flipkart DM Lab")
    st.caption("Interactive E-Commerce Data Mining Workbench")

    module = st.radio(
        "Select Technique",
        [
            "1. Overview & Preprocessing",
            "2. RFM & K-Means Clustering",
            "3. Market Basket (Apriori)",
            "4. Buyer Classification",
            "5. Sales Forecasting",
            "6. Review Sentiment Mining",
            "7. Anomaly Detection",
            "8. SQL Warehouse Explorer",
            "9. Tools Demonstration",
        ],
    )

    st.divider()
    st.markdown("**Dataset Snapshot**")
    st.write(f"- Customers: `{len(customers_clean):,}`")
    st.write(f"- Products: `{len(products):,}`")
    st.write(f"- Transactions: `{len(transactions_clean):,}`")
    st.write(f"- Reviews: `{len(reviews):,}`")

st.markdown(
    """
    <div class="fk-banner">
        <h1>Flipkart Data Mining Lab</h1>
        <p>End-to-end exploratory analysis, clustering, association rules, classification, forecasting, NLP &amp; anomaly detection.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 1. Overview & Preprocessing
# ---------------------------------------------------------------------------
if module.startswith("1."):
    st.subheader("1. Data Overview & Preprocessing Audit")

    total_rev = float(transactions_clean["total_amount"].sum())
    total_orders = int(transactions_clean["order_id"].nunique())
    avg_order_val = total_rev / max(total_orders, 1)
    return_rate = 100.0 * float(transactions_clean["is_returned"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue (INR)", f"₹{total_rev:,.0f}")
    c2.metric("Unique Orders", f"{total_orders:,}")
    c3.metric("Avg Order Value", f"₹{avg_order_val:,.0f}")
    c4.metric("Return Rate", f"{return_rate:.2f}%")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Missing Value & Duplicate Audit")
        audit_df = pd.DataFrame([
            {"Check": "Customer Age Nulls", "Before": prep["missing_before"]["customers_age_nulls"], "After": prep["missing_after"]["customers_age_nulls"]},
            {"Check": "Transaction Nulls", "Before": prep["missing_before"]["transactions_nulls"], "After": prep["missing_after"]["transactions_nulls"]},
            {"Check": "Duplicate Rows", "Before": prep["missing_before"]["duplicate_rows"], "After": prep["missing_after"]["duplicate_rows"]},
        ])
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        st.info(f"Imputed missing customer ages with median age: **{prep['median_age_imputed']:.1f} years**.")

    with col_b:
        st.markdown("#### Revenue by Product Category")
        cat_rev = (
            transactions_clean.groupby("category", as_index=False)["total_amount"]
            .sum()
            .sort_values("total_amount", ascending=False)
        )
        chart = (
            alt.Chart(cat_rev)
            .mark_bar(color="#2874f0")
            .encode(
                x=alt.X("total_amount:Q", title="Total Revenue (INR)"),
                y=alt.Y("category:N", sort="-x", title="Category"),
                tooltip=["category", alt.Tooltip("total_amount:Q", format=",.2f")],
            )
            .properties(height=260)
        )
        st.altair_chart(chart, use_container_width=True)

    st.markdown("#### Sample Transactions")
    st.dataframe(transactions_clean.head(15), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 2. RFM & K-Means Clustering
# ---------------------------------------------------------------------------
elif module.startswith("2."):
    st.subheader("2. Customer Segmentation (RFM + K-Means++)")
    k = st.slider("Number of Clusters (k)", min_value=2, max_value=6, value=4)

    rfm = tech.compute_rfm(transactions_clean)
    res = tech.run_kmeans_rfm(rfm, k=k)

    c1, c2, c3 = st.columns(3)
    c1.metric("Segmented Customers", f"{len(res['clustered_rfm']):,}")
    c2.metric("Inertia (SSE)", f"{res['inertia']:,.2f}")
    c3.metric("Silhouette Score", f"{res['silhouette_score']:.4f}")

    st.markdown("#### Cluster Profiles")
    st.dataframe(res["summary"], use_container_width=True, hide_index=True)

    st.markdown("#### Frequency vs. Monetary Value by Segment")
    scatter = (
        alt.Chart(res["clustered_rfm"])
        .mark_circle(size=65, opacity=0.75)
        .encode(
            x=alt.X("frequency:Q", title="Order Frequency"),
            y=alt.Y("monetary:Q", title="Total Spend (INR)"),
            color=alt.Color("segment_name:N", title="Segment"),
            tooltip=["customer_id", "segment_name", "recency", "frequency", "monetary"],
        )
        .properties(height=380)
        .interactive()
    )
    st.altair_chart(scatter, use_container_width=True)

# ---------------------------------------------------------------------------
# 3. Market Basket (Apriori)
# ---------------------------------------------------------------------------
elif module.startswith("3."):
    st.subheader("3. Market Basket Analysis (Apriori Algorithm)")

    col1, col2, col3 = st.columns(3)
    min_sup = col1.slider("Min Support", 0.01, 0.15, 0.03, step=0.005)
    min_conf = col2.slider("Min Confidence", 0.10, 0.90, 0.35, step=0.05)
    max_len = col3.slider("Max Itemset Length", 2, 3, 3)

    apriori_res = tech.run_apriori(
        transactions_clean,
        min_support=min_sup,
        min_confidence=min_conf,
        max_len=max_len,
    )

    rules = apriori_res["rules"]
    itemsets = apriori_res["frequent_itemsets"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Order Baskets", f"{apriori_res['total_baskets']:,}")
    c2.metric("Frequent Itemsets", f"{len(itemsets):,}")
    c3.metric("Association Rules", f"{len(rules):,}")

    tab1, tab2 = st.tabs(["Association Rules (by Lift)", "Frequent Itemsets"])
    with tab1:
        if rules.empty:
            st.warning("No rules found for the selected thresholds. Try lowering Min Support or Min Confidence.")
        else:
            st.dataframe(rules.head(25), use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(itemsets.head(30), use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 4. Buyer Classification
# ---------------------------------------------------------------------------
elif module.startswith("4."):
    st.subheader("4. High-Value Buyer Classification")
    st.caption("Target: Top 30% customers by total spend (High-Value Buyer = 1).")

    col1, col2 = st.columns(2)
    model_type = col1.selectbox(
        "Classifier",
        ["Decision Tree", "Gaussian Naive Bayes", "K-Nearest Neighbors (k=5)"],
    )
    test_size = col2.slider("Test Split Ratio", 0.15, 0.40, 0.20, step=0.05)

    clf_res = tech.run_classification(
        customers_clean,
        transactions_clean,
        model_type=model_type,
        test_size=test_size,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{clf_res['accuracy']:.2%}")
    c2.metric("Precision", f"{clf_res['precision']:.2%}")
    c3.metric("Recall", f"{clf_res['recall']:.2%}")
    c4.metric("F1 Score", f"{clf_res['f1_score']:.2%}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Confusion Matrix")
        cm = clf_res["confusion_matrix"]
        cm_df = pd.DataFrame(
            [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]],
            index=["Actual: Standard (0)", "Actual: High-Value (1)"],
            columns=["Predicted: Standard (0)", "Predicted: High-Value (1)"],
        )
        st.dataframe(cm_df, use_container_width=True)
        st.caption(f"High-Value spend threshold: ₹{clf_res['spend_threshold']:,.2f}")

    with col_b:
        st.markdown("#### Feature Importances")
        if not clf_res["feature_importances"].empty:
            imp_chart = (
                alt.Chart(clf_res["feature_importances"])
                .mark_bar(color="#fb641b")
                .encode(
                    x=alt.X("importance:Q", title="Normalized Gini Importance"),
                    y=alt.Y("feature:N", sort="-x", title="Feature"),
                    tooltip=["feature", "importance"],
                )
                .properties(height=240)
            )
            st.altair_chart(imp_chart, use_container_width=True)
        else:
            st.info("Feature importances are displayed for the Decision Tree classifier.")

# ---------------------------------------------------------------------------
# 5. Sales Forecasting
# ---------------------------------------------------------------------------
elif module.startswith("5."):
    st.subheader("5. Monthly Revenue Time-Series Forecasting")

    col1, col2, col3 = st.columns(3)
    horizon = col1.slider("Forecast Horizon (Months)", 1, 6, 4)
    ma_window = col2.slider("Moving Average Window", 2, 6, 3)
    alpha = col3.slider("Exponential Smoothing Alpha", 0.1, 0.9, 0.4, step=0.1)

    fc = tech.forecast_monthly_sales(monthly_sales, horizon=horizon, ma_window=ma_window, alpha=alpha)

    c1, c2, c3 = st.columns(3)
    c1.metric("Monthly Trend Slope", f"₹{fc['slope_per_month']:,.0f} / mo")
    c2.metric("Linear Trend RMSE", f"₹{fc['rmse_trend']:,.0f}")
    c3.metric("Exp. Smoothing RMSE", f"₹{fc['rmse_ses']:,.0f}")

    hist = fc["historical"][["year_month", "total_revenue", "linear_trend", "exp_smoothing"]].melt(
        id_vars="year_month",
        var_name="Series",
        value_name="Revenue",
    )
    line_chart = (
        alt.Chart(hist)
        .mark_line(point=True)
        .encode(
            x=alt.X("year_month:N", title="Month"),
            y=alt.Y("Revenue:Q", title="Revenue (INR)"),
            color=alt.Color("Series:N"),
            tooltip=["year_month", "Series", alt.Tooltip("Revenue:Q", format=",.2f")],
        )
        .properties(height=340)
    )
    st.altair_chart(line_chart, use_container_width=True)

    st.markdown("#### Future Horizon Forecast")
    st.dataframe(fc["forecast"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 6. Review Sentiment Mining
# ---------------------------------------------------------------------------
elif module.startswith("6."):
    st.subheader("6. Customer Review Sentiment & TF-IDF Text Mining")

    nlp = tech.analyze_reviews(reviews)
    st.metric("Lexicon Classifier Agreement", f"{nlp['lexicon_accuracy']:.2%}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Sentiment Distribution")
        dist_chart = (
            alt.Chart(nlp["sentiment_distribution"])
            .mark_bar()
            .encode(
                x=alt.X("sentiment_label:N", title="Sentiment"),
                y=alt.Y("count:Q", title="Review Count"),
                color=alt.Color("sentiment_label:N", legend=None),
            )
            .properties(height=260)
        )
        st.altair_chart(dist_chart, use_container_width=True)

    with col2:
        st.markdown("#### Try Live Review Scoring")
        sample_text = st.text_area(
            "Enter a product review:",
            "Amazing phone with fast delivery and great battery life!",
        )
        if sample_text.strip():
            mini_df = pd.DataFrame([{"review_text": sample_text, "sentiment_label": "Positive"}])
            mini_res = tech.analyze_reviews(mini_df)["scored_reviews"].iloc[0]
            st.write(
                f"Predicted Sentiment: **{mini_res['predicted_sentiment']}** "
                f"(Polarity Score: `{mini_res['polarity_score']}`)"
            )

    kw1, kw2 = st.columns(2)
    with kw1:
        st.markdown("#### Top Positive Keywords (TF-IDF)")
        st.dataframe(nlp["top_positive_keywords"], use_container_width=True, hide_index=True)
    with kw2:
        st.markdown("#### Top Negative Keywords (TF-IDF)")
        st.dataframe(nlp["top_negative_keywords"], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 7. Anomaly Detection
# ---------------------------------------------------------------------------
elif module.startswith("7."):
    st.subheader("7. Transaction Anomaly & Outlier Detection (Z-Score)")

    z_thresh = st.slider("Z-Score Threshold", 2.0, 5.0, 3.0, step=0.25)
    anom = tech.detect_transaction_anomalies(transactions_clean, z_threshold=z_thresh)

    c1, c2 = st.columns(2)
    c1.metric("Flagged Anomalies", f"{anom['anomaly_count']:,}")
    c2.metric("Anomaly Rate", f"{anom['anomaly_rate_pct']:.2f}%")

    scatter = (
        alt.Chart(anom["all_transactions"])
        .mark_circle(size=55, opacity=0.7)
        .encode(
            x=alt.X("quantity:Q", title="Order Quantity"),
            y=alt.Y("total_amount:Q", title="Total Amount (INR)"),
            color=alt.Color("is_anomaly:N", title="Anomalous"),
            tooltip=["order_id", "product_name", "quantity", "discount_pct", "total_amount", "max_z_score"],
        )
        .properties(height=340)
        .interactive()
    )
    st.altair_chart(scatter, use_container_width=True)

    st.markdown("#### Flagged Anomalous Transactions")
    st.dataframe(
        anom["anomalies"][["order_id", "customer_id", "product_name", "quantity", "discount_pct", "total_amount", "max_z_score"]],
        use_container_width=True,
        hide_index=True,
    )

# ---------------------------------------------------------------------------
# 8. SQL Warehouse Explorer
# ---------------------------------------------------------------------------
elif module.startswith("8."):
    st.subheader("8. SQLite Warehouse Explorer (`flipkart.db`)")
    presets = {
        "Top 10 Revenue Products": """SELECT product_name, category, SUM(quantity) AS units_sold, ROUND(SUM(total_amount), 2) AS revenue
FROM transactions
GROUP BY product_name, category
ORDER BY revenue DESC
LIMIT 10;""",
        "City-wise Revenue & Orders": """SELECT c.city, COUNT(DISTINCT t.order_id) AS orders, ROUND(SUM(t.total_amount), 2) AS total_revenue
FROM transactions t
JOIN customers c ON t.customer_id = c.customer_id
GROUP BY c.city
ORDER BY total_revenue DESC;""",
        "Payment Method Breakdown": """SELECT payment_method, COUNT(*) AS line_items, ROUND(AVG(discount_pct), 2) AS avg_discount, ROUND(SUM(total_amount), 2) AS revenue
FROM transactions
GROUP BY payment_method
ORDER BY revenue DESC;""",
    }
    choice = st.selectbox("Preset Query", list(presets.keys()))
    sql_text = st.text_area("SQL Query (Read-Only SELECT)", presets[choice], height=140)

    if st.button("Run Query", type="primary"):
        try:
            res_df = tech.run_sql_query(DB_PATH, sql_text)
            st.success(f"Returned {len(res_df)} rows.")
            st.dataframe(res_df, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Query failed: {exc}")

# ---------------------------------------------------------------------------
# 9. Tools Demonstration
# ---------------------------------------------------------------------------
else:
    st.subheader("9. Tools Demonstration")
    st.caption("Beginner-friendly walkthrough of how each Python tool works on the Flipkart datasets.")

    # 1. Pandas
    with st.expander("1. Pandas — Data Inspection & Cleaning", expanded=True):
        st.write("**Pandas** loads tabular CSV data into DataFrames, detects missing/duplicate values, and cleans them.")
        st.code(
            "df['age'] = df['age'].fillna(df['age'].median())\n"
            "transactions = transactions.drop_duplicates()",
            language="python",
        )
        raw_cust = datasets["customers"]
        c1, c2 = st.columns(2)
        c1.metric("Missing `age` Values (Raw)", int(raw_cust["age"].isna().sum()))
        c2.metric("Duplicate Rows (Transactions)", int(datasets["transactions"].duplicated().sum()))
        st.dataframe(raw_cust[raw_cust["age"].isna()].head(5), use_container_width=True, hide_index=True)

        if st.button("Clean Data", key="demo_pandas_clean", type="primary"):
            cleaned = tech.preprocess_data(datasets["customers"], datasets["transactions"])
            st.success(
                f"Cleaned! Missing `age` values reduced from "
                f"{cleaned['missing_before']['customers_age_nulls']} to "
                f"{cleaned['missing_after']['customers_age_nulls']} "
                f"(imputed with median {cleaned['median_age_imputed']:.1f})."
            )
            st.dataframe(cleaned["customers_clean"].head(5), use_container_width=True, hide_index=True)

    # 2. SQLite
    with st.expander("2. SQLite — Querying `flipkart.db`", expanded=True):
        st.write("**SQLite** stores the Flipkart tables in `data/flipkart.db` so we can run fast SQL aggregations.")
        demo_sql = (
            "SELECT category, COUNT(*) AS orders, ROUND(SUM(total_amount), 2) AS revenue\n"
            "FROM transactions\n"
            "GROUP BY category\n"
            "ORDER BY revenue DESC;"
        )
        st.code(demo_sql, language="sql")
        if st.button("Run Query", key="demo_sqlite_run", type="primary"):
            sql_df = tech.run_sql_query(DB_PATH, demo_sql)
            st.dataframe(sql_df, use_container_width=True, hide_index=True)

    # 3. Scikit-learn (Classification)
    with st.expander("3. Scikit-learn — Buyer Classification & Prediction", expanded=True):
        st.write("**Classification** predicts whether a customer is a High-Value Buyer (top 30% spend) from order behavior.")
        st.code(
            "model.fit(X_train, y_train)\n"
            "accuracy = accuracy_score(y_test, model.predict(X_test))",
            language="python",
        )
        cust_agg = transactions_clean.groupby("customer_id", as_index=False).agg(
            total_orders=("order_id", "nunique"),
            total_items=("quantity", "sum"),
            avg_discount=("discount_pct", "mean"),
            total_spend=("total_amount", "sum"),
        )
        cust_sample = customers_clean[["customer_id", "age", "is_plus_member"]].merge(
            cust_agg, on="customer_id", how="inner"
        )
        st.dataframe(cust_sample.head(5), use_container_width=True, hide_index=True)

        if st.button("Train Model", key="demo_sklearn_train", type="primary"):
            clf_demo = tech.run_classification(customers_clean, transactions_clean, model_type="Decision Tree")
            st.session_state["demo_clf_res"] = clf_demo

        if "demo_clf_res" in st.session_state:
            clf_demo = st.session_state["demo_clf_res"]
            st.success(f"Model Trained! Test Accuracy: **{clf_demo['accuracy']:.2%}** (High-Value threshold: ₹{clf_demo['spend_threshold']:,.2f})")

        st.markdown("**Try Predicting a Customer's Buyer Category:**")
        p1, p2, p3, p4 = st.columns(4)
        in_age = p1.number_input("Age", min_value=18, max_value=80, value=30, key="demo_age")
        in_plus = p2.selectbox("Flipkart Plus", [0, 1], index=1, key="demo_plus")
        in_orders = p3.number_input("Total Orders", min_value=1, max_value=50, value=5, key="demo_orders")
        in_items = p4.number_input("Total Items", min_value=1, max_value=100, value=10, key="demo_items")

        if st.button("Predict Buyer Category", key="demo_predict_btn"):
            # Estimate expected spend using average item price from transactions
            avg_item_val = float(transactions_clean["total_amount"].sum() / max(transactions_clean["quantity"].sum(), 1))
            est_spend = in_items * avg_item_val * (1.1 if in_plus else 1.0)
            threshold = float(cust_sample["total_spend"].quantile(0.70))
            pred_label = "High-Value Buyer" if (est_spend >= threshold or in_orders >= 6) else "Standard Buyer"
            st.info(f"Predicted Category: **{pred_label}** (Estimated Spend: ₹{est_spend:,.0f} vs. Threshold ₹{threshold:,.0f})")

    # 4. MLxtend (Apriori)
    with st.expander("4. MLxtend — Market Basket Analysis (Apriori)", expanded=True):
        st.write("**Apriori** finds products frequently bought together in the same order using Support, Confidence, and Lift.")
        st.code(
            "frequent_itemsets = apriori(basket, min_support=0.03, use_colnames=True)\n"
            "rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.35)",
            language="python",
        )
        st.dataframe(
            transactions_clean[["order_id", "product_name", "category", "quantity"]].head(5),
            use_container_width=True,
            hide_index=True,
        )
        if st.button("Run Apriori", key="demo_apriori_run", type="primary"):
            ap_demo = tech.run_apriori(transactions_clean, min_support=0.03, min_confidence=0.35, max_len=2)
            if ap_demo["rules"].empty:
                st.warning("No rules met the threshold.")
            else:
                st.dataframe(
                    ap_demo["rules"][["antecedent", "consequent", "support", "confidence", "lift"]].head(10),
                    use_container_width=True,
                    hide_index=True,
                )

    # 5. VADER (Sentiment Analysis)
    with st.expander("5. VADER — Review Sentiment Analysis", expanded=True):
        st.write("**Sentiment Analysis** scores customer review text into Positive, Negative, or Neutral polarity.")
        st.code(
            "scores = analyzer.polarity_scores(review_text)\n"
            "sentiment = 'Positive' if scores['compound'] > 0 else 'Negative'",
            language="python",
        )
        rev_input = st.text_input(
            "Enter a customer review:",
            "Amazing product with super fast delivery and great quality!",
            key="demo_vader_input",
        )
        if st.button("Analyse", key="demo_vader_btn", type="primary"):
            mini_df = pd.DataFrame([{"review_text": rev_input, "sentiment_label": "Positive"}])
            res_row = tech.analyze_reviews(mini_df)["scored_reviews"].iloc[0]
            st.success(f"Sentiment: **{res_row['predicted_sentiment']}** (Polarity Score: `{res_row['polarity_score']}`)")

    # 6. Plotly (Interactive Chart)
    with st.expander("6. Plotly — Interactive Sales Chart", expanded=True):
        st.write("**Interactive Charts** let users hover over data points and zoom/pan across monthly Flipkart sales.")
        st.code(
            "fig = px.line(monthly_sales, x='year_month', y='total_revenue', markers=True)\n"
            "st.plotly_chart(fig, use_container_width=True)",
            language="python",
        )
        try:
            import plotly.express as px  # type: ignore

            fig = px.line(
                monthly_sales,
                x="year_month",
                y="total_revenue",
                markers=True,
                title="Monthly Revenue (INR)",
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            sales_chart = (
                alt.Chart(monthly_sales)
                .mark_line(point=True, color="#2874f0")
                .encode(
                    x=alt.X("year_month:N", title="Month"),
                    y=alt.Y("total_revenue:Q", title="Total Revenue (INR)"),
                    tooltip=["year_month", alt.Tooltip("total_revenue:Q", format=",.2f"), "total_orders"],
                )
                .properties(height=280)
                .interactive()
            )
            st.altair_chart(sales_chart, use_container_width=True)

    # 7. Streamlit (UI Widgets)
    with st.expander("7. Streamlit — Interactive UI Controls", expanded=True):
        st.write("**Streamlit** turns Python scripts into interactive web apps using simple widgets.")
        st.code(
            "cat = st.selectbox('Category', categories)\n"
            "min_price = st.slider('Min Price', 0, 50000, 1000)\n"
            "keyword = st.text_input('Search Product')",
            language="python",
        )
        w1, w2, w3 = st.columns(3)
        sel_cat = w1.selectbox("Category", sorted(products["category"].unique()), key="demo_st_cat")
        min_p = w2.slider("Min Price (INR)", 0, 50000, 1000, step=500, key="demo_st_slider")
        kw = w3.text_input("Search Keyword", "", key="demo_st_text")
        if st.button("Filter Products", key="demo_st_btn", type="primary"):
            filtered = products[
                (products["category"] == sel_cat)
                & (products["base_price"] >= min_p)
                & (products["product_name"].str.contains(kw, case=False, na=False))
            ]
            st.dataframe(filtered[["product_name", "brand", "base_price", "avg_rating"]], use_container_width=True, hide_index=True)
