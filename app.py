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

# Flipkart-inspired blue & yellow theme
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

# Simplified 3-section sidebar navigation
with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=96)
    st.title("Flipkart DM Lab")
    st.caption("Academic E-Commerce Data Mining Demo")

    section = st.radio(
        "Navigation",
        [
            "1. Project Overview",
            "2. Tools Demonstration",
            "3. Data Mining Applications",
        ],
        index=1,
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
        <p>Practical demonstration of Python Data Mining tools &amp; libraries in an e-commerce environment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 1. Project Overview
# ---------------------------------------------------------------------------
if section.startswith("1."):
    st.subheader("1. Project Overview")
    st.write(
        "This academic project demonstrates how Python data mining tools (**Pandas, SQLite, "
        "Scikit-learn, MLxtend, VADER, Plotly, and Streamlit**) work together on synthetic "
        "Flipkart e-commerce datasets to clean data, query warehouses, segment customers, "
        "discover product bundles, forecast demand, detect anomalies, and analyze reviews."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(customers_clean):,}")
    c2.metric("Products", f"{len(products):,}")
    c3.metric("Transactions", f"{len(transactions_clean):,}")
    c4.metric("Reviews", f"{len(reviews):,}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Dataset Overview")
        ds_summary = pd.DataFrame([
            {"File": "customers.csv", "Rows": len(datasets["customers"]), "Purpose": "Customer demographics & Plus status"},
            {"File": "products.csv", "Rows": len(products), "Purpose": "Flipkart product catalog & pricing"},
            {"File": "transactions.csv", "Rows": len(transactions_clean), "Purpose": "Order line items & discounts"},
            {"File": "monthly_sales.csv", "Rows": len(monthly_sales), "Purpose": "Aggregated monthly revenue"},
            {"File": "reviews.csv", "Rows": len(reviews), "Purpose": "Customer ratings & review text"},
            {"File": "flipkart.db", "Rows": 5, "Purpose": "Indexed SQLite warehouse (5 tables)"},
        ])
        st.dataframe(ds_summary, use_container_width=True, hide_index=True)

    with col_b:
        st.markdown("#### KDD Pipeline")
        st.markdown(
            "1. **Selection:** Load raw e-commerce CSVs and SQLite tables.\n"
            "2. **Preprocessing:** Impute missing `age` values and remove duplicates.\n"
            "3. **Transformation:** Engineer RFM metrics, order baskets, and TF-IDF terms.\n"
            "4. **Data Mining:** Apply Clustering, Classification, Apriori, Forecasting, Anomaly Detection & NLP.\n"
            "5. **Interpretation:** Present actionable business insights in Streamlit."
        )
        st.markdown("#### Basic Project Architecture")
        st.code(
            "app.py (Streamlit UI)\n"
            "  └── techniques.py (Data Mining Algorithms)\n"
            "        └── data/ (*.csv + flipkart.db)",
            language="text",
        )

# ---------------------------------------------------------------------------
# 2. Tools Demonstration (MAIN SECTION)
# ---------------------------------------------------------------------------
elif section.startswith("2."):
    st.subheader("2. Tools Demonstration")
    st.caption("Interactive examples showing how each Python library operates on the Flipkart datasets.")

    # --- 1. Pandas ---
    with st.expander("1. Pandas — Data Inspection & Cleaning", expanded=True):
        st.write("**Pandas** loads CSV files into DataFrames, detects missing values and duplicates, and cleans the data.")
        st.code(
            "df['age'] = df['age'].fillna(df['age'].median())\n"
            "transactions = transactions.drop_duplicates()",
            language="python",
        )
        raw_cust = datasets["customers"]
        m1, m2 = st.columns(2)
        m1.metric("Missing `age` Values (Raw)", int(raw_cust["age"].isna().sum()))
        m2.metric("Duplicate Rows (Transactions)", int(datasets["transactions"].duplicated().sum()))
        st.dataframe(raw_cust[raw_cust["age"].isna()].head(5), use_container_width=True, hide_index=True)

        if st.button("Run Demo: Clean Data", key="demo_pandas", type="primary"):
            cleaned = tech.preprocess_data(datasets["customers"], datasets["transactions"])
            st.success(
                f"Cleaned! Missing `age` values: {cleaned['missing_before']['customers_age_nulls']} → "
                f"{cleaned['missing_after']['customers_age_nulls']} (median = {cleaned['median_age_imputed']:.1f})."
            )
            st.dataframe(cleaned["customers_clean"].head(5), use_container_width=True, hide_index=True)

    # --- 2. SQLite ---
    with st.expander("2. SQLite — Database Querying (`flipkart.db`)", expanded=True):
        st.write("**SQLite** stores the Flipkart tables in `data/flipkart.db` for fast, serverless SQL analytics.")
        demo_sql = (
            "SELECT category, COUNT(*) AS line_items, ROUND(SUM(total_amount), 2) AS revenue\n"
            "FROM transactions\n"
            "GROUP BY category\n"
            "ORDER BY revenue DESC;"
        )
        st.code(demo_sql, language="sql")
        if st.button("Run Demo: Execute SQL Query", key="demo_sqlite", type="primary"):
            sql_df = tech.run_sql_query(DB_PATH, demo_sql)
            st.dataframe(sql_df, use_container_width=True, hide_index=True)

    # --- 3. Scikit-learn ---
    with st.expander("3. Scikit-learn — Classification, Clustering & Demand Prediction", expanded=True):
        st.write(
            "**Scikit-learn** powers supervised **Decision Tree Classification**, "
            "unsupervised **K-Means Clustering**, and **Demand Prediction**."
        )
        st.code(
            "# Classification, Clustering & Demand Prediction\n"
            "clf_res = tech.run_classification(customers, transactions, model_type='Decision Tree')\n"
            "km_res = tech.run_kmeans_rfm(tech.compute_rfm(transactions), k=4)\n"
            "fc_res = tech.forecast_monthly_sales(monthly_sales, horizon=3)",
            language="python",
        )
        if st.button("Run Demo: Train Models & Predict", key="demo_sklearn", type="primary"):
            clf_res = tech.run_classification(customers_clean, transactions_clean, model_type="Decision Tree")
            rfm = tech.compute_rfm(transactions_clean)
            km_res = tech.run_kmeans_rfm(rfm, k=4)
            fc_res = tech.forecast_monthly_sales(monthly_sales, horizon=3)

            c1, c2, c3 = st.columns(3)
            c1.metric("Decision Tree Accuracy", f"{clf_res['accuracy']:.2%}")
            c2.metric("K-Means Silhouette (k=4)", f"{km_res['silhouette_score']:.4f}")
            c3.metric("Next-Month Demand Forecast", f"₹{fc_res['forecast']['trend_forecast'].iloc[0]:,.0f}")

            t1, t2, t3 = st.tabs(["Decision Tree Output", "K-Means Clusters", "Demand Prediction"])
            with t1:
                st.dataframe(clf_res["feature_importances"], use_container_width=True, hide_index=True)
            with t2:
                st.dataframe(km_res["summary"], use_container_width=True, hide_index=True)
            with t3:
                st.dataframe(fc_res["forecast"], use_container_width=True, hide_index=True)

    # --- 4. MLxtend ---
    with st.expander("4. MLxtend — Apriori Market Basket Analysis", expanded=True):
        st.write("**MLxtend (Apriori)** discovers products frequently bought together using Support, Confidence, and Lift.")
        st.code(
            "frequent_itemsets = apriori(basket, min_support=0.03, use_colnames=True)\n"
            "rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.35)",
            language="python",
        )
        if st.button("Run Demo: Run Apriori", key="demo_mlxtend", type="primary"):
            ap_res = tech.run_apriori(transactions_clean, min_support=0.03, min_confidence=0.35, max_len=2)
            if ap_res["rules"].empty:
                st.warning("No rules found.")
            else:
                st.dataframe(
                    ap_res["rules"][["antecedent", "consequent", "support", "confidence", "lift"]].head(8),
                    use_container_width=True,
                    hide_index=True,
                )

    # --- 5. VADER ---
    with st.expander("5. VADER — Customer Review Sentiment Analysis", expanded=True):
        st.write("**VADER** evaluates customer review text and classifies it as Positive, Negative, or Neutral.")
        st.code(
            "scores = analyzer.polarity_scores(review_text)\n"
            "sentiment = 'Positive' if scores['compound'] > 0 else 'Negative'",
            language="python",
        )
        rev_text = st.text_input(
            "Enter a customer review:",
            "Amazing phone with fast delivery and great battery life!",
            key="demo_vader_text",
        )
        if st.button("Run Demo: Analyse Sentiment", key="demo_vader", type="primary"):
            mini_df = pd.DataFrame([{"review_text": rev_text, "sentiment_label": "Positive"}])
            res_row = tech.analyze_reviews(mini_df)["scored_reviews"].iloc[0]
            st.success(f"Sentiment: **{res_row['predicted_sentiment']}** (Polarity Score: `{res_row['polarity_score']}`)")

    # --- 6. Plotly ---
    with st.expander("6. Plotly — Interactive Sales Visualization", expanded=True):
        st.write("**Plotly** creates interactive charts supporting hover tooltips, zooming, and panning.")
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
                title="Flipkart Monthly Revenue (Hover & Zoom Enabled)",
            )
            st.plotly_chart(fig, use_container_width=True)
        except ImportError:
            chart = (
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
            st.altair_chart(chart, use_container_width=True)

    # --- 7. Streamlit ---
    with st.expander("7. Streamlit — Interactive Web Components", expanded=True):
        st.write("**Streamlit** turns Python scripts into interactive dashboards using widgets like dropdowns, sliders, text inputs, and buttons.")
        st.code(
            "cat = st.selectbox('Category', categories)\n"
            "min_price = st.slider('Min Price', 0, 50000, 1000)\n"
            "keyword = st.text_input('Search Product')",
            language="python",
        )
        w1, w2, w3 = st.columns(3)
        sel_cat = w1.selectbox("Category", sorted(products["category"].unique()), key="demo_st_cat")
        min_p = w2.slider("Min Price (INR)", 0, 50000, 1000, step=500, key="demo_st_slider")
        kw = w3.text_input("Search Keyword", "", key="demo_st_kw")
        if st.button("Run Demo: Filter Products", key="demo_st_btn", type="primary"):
            filtered = products[
                (products["category"] == sel_cat)
                & (products["base_price"] >= min_p)
                & (products["product_name"].str.contains(kw, case=False, na=False))
            ]
            st.dataframe(filtered[["product_name", "brand", "base_price", "avg_rating"]], use_container_width=True, hide_index=True)

# ---------------------------------------------------------------------------
# 3. Data Mining Applications
# ---------------------------------------------------------------------------
else:
    st.subheader("3. Data Mining Applications in E-Commerce")
    st.caption("Concise summary of the six core techniques implemented in `techniques.py`.")

    clf_ex = tech.run_classification(customers_clean, transactions_clean, model_type="Decision Tree")
    km_ex = tech.run_kmeans_rfm(tech.compute_rfm(transactions_clean), k=4)
    ap_ex = tech.run_apriori(transactions_clean, min_support=0.03, min_confidence=0.35, max_len=2)
    fc_ex = tech.forecast_monthly_sales(monthly_sales, horizon=3)
    anom_ex = tech.detect_transaction_anomalies(transactions_clean, z_threshold=3.0)
    nlp_ex = tech.analyze_reviews(reviews)

    top_rule = (
        f"{ap_ex['rules'].iloc[0]['antecedent']} → {ap_ex['rules'].iloc[0]['consequent']} "
        f"(Lift: {ap_ex['rules'].iloc[0]['lift']})"
        if not ap_ex["rules"].empty
        else "No rules at current threshold"
    )

    apps = [
        (
            "1. Classification",
            "Assigns customers or orders to predefined categories (e.g., High-Value vs. Standard Buyer).",
            "Targets loyalty rewards, credit offers, and churn prevention campaigns.",
            "Scikit-learn (Decision Tree / Naive Bayes / KNN)",
            f"Decision Tree achieved **{clf_ex['accuracy']:.2%}** accuracy predicting top-30% spenders (threshold ₹{clf_ex['spend_threshold']:,.0f}).",
        ),
        (
            "2. Clustering",
            "Groups customers with similar Recency, Frequency, and Monetary (RFM) behavior without labels.",
            "Enables personalized marketing for Champions, Loyalists, and At-Risk shoppers.",
            "Scikit-learn / NumPy (K-Means++)",
            f"Segmented **{len(km_ex['clustered_rfm'])}** customers into 4 RFM clusters (Silhouette Score: `{km_ex['silhouette_score']:.4f}`).",
        ),
        (
            "3. Association Rule Mining",
            "Discovers items frequently co-purchased together in shopping baskets.",
            "Powers 'Frequently Bought Together' widgets and cross-sell bundle discounts.",
            "MLxtend (Apriori Algorithm)",
            f"Mined **{len(ap_ex['rules'])}** rules; top rule: **{top_rule}**.",
        ),
        (
            "4. Demand Prediction",
            "Forecasts future monthly revenue and order volume from historical time-series data.",
            "Optimizes warehouse inventory, seller stock planning, and Big Billion Days staffing.",
            "Scikit-learn / NumPy (Linear Trend & Exponential Smoothing)",
            f"Projected next-month revenue: **₹{fc_ex['forecast']['trend_forecast'].iloc[0]:,.0f}** (Trend RMSE: ₹{fc_ex['rmse_trend']:,.0f}).",
        ),
        (
            "5. Anomaly Detection",
            "Identifies unusual transactions that deviate significantly from normal order patterns.",
            "Flags bulk-order fraud, pricing glitches, and abnormal discount abuse.",
            "Scikit-learn / NumPy (Z-Score Outlier Detection)",
            f"Flagged **{anom_ex['anomaly_count']}** anomalous transactions (`{anom_ex['anomaly_rate_pct']:.2f}%` of line items) at Z > 3.0.",
        ),
        (
            "6. Sentiment Analysis",
            "Scores unstructured customer review text into Positive, Neutral, or Negative sentiment.",
            "Tracks product quality issues early and summarizes buyer feedback at scale.",
            "VADER / Lexicon & TF-IDF Text Mining",
            f"Analyzed **{len(reviews)}** reviews with **{nlp_ex['lexicon_accuracy']:.2%}** sentiment agreement.",
        ),
    ]

    for title, what, useful, tool, example in apps:
        with st.container(border=True):
            st.markdown(f"#### {title}")
            st.write(f"- **What it does:** {what}")
            st.write(f"- **E-commerce usefulness:** {useful}")
            st.write(f"- **Python tool/library:** `{tool}`")
            st.write(f"- **Project example:** {example}")
