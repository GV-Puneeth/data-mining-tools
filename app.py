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

if "ui_mode" not in st.session_state:
    st.session_state["ui_mode"] = "light"

is_light = st.session_state["ui_mode"] == "light"

if is_light:
    st.markdown(
        """
        <style>
        .stApp { background-color: #F1F3F6; color: #212121; }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF;
            border-right: 1px solid #E0E3EB;
        }
        [data-testid="stSidebar"] * { color: #212121 !important; }
        .block-container { padding-top: 3.6rem; }
        .fk-banner {
            background: linear-gradient(90deg, #2874F0 0%, #1B5BD6 100%);
            border-bottom: 4px solid #FFE500;
            color: #FFFFFF;
            padding: 1.05rem 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 6px rgba(40, 116, 240, 0.18);
            margin-bottom: 1.2rem;
        }
        .fk-banner h1 { margin: 0; font-size: 1.65rem; color: #FFE500; font-weight: 700; letter-spacing: 0.2px; }
        .fk-banner p { margin: 0.25rem 0 0 0; font-size: 0.94rem; color: #F0F5FF; }
        div.stButton > button[kind="primary"] {
            background-color: #FB641B !important;
            border-color: #FB641B !important;
            color: #FFFFFF !important;
            border-radius: 4px;
            font-weight: 600;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.15);
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #E85712 !important;
            border-color: #E85712 !important;
        }
        div.stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            border: 1px solid #2874F0 !important;
            color: #2874F0 !important;
            border-radius: 4px;
            font-weight: 600;
        }
        div.stButton > button[kind="secondary"]:hover {
            background-color: #F0F5FF !important;
            border-color: #1B5BD6 !important;
            color: #1B5BD6 !important;
        }
        [data-baseweb="tab-list"] {
            background-color: #FFFFFF;
            padding: 0.25rem 0.75rem 0 0.75rem;
            border-radius: 6px 6px 0 0;
            border-bottom: 1px solid #E0E3EB;
        }
        [data-baseweb="tab-list"] button[role="tab"] {
            color: #555962 !important;
            font-weight: 500;
        }
        [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            color: #2874F0 !important;
            font-weight: 700;
            border-bottom-color: #2874F0 !important;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E0E3EB;
            border-top: 3px solid #2874F0;
            padding: 0.8rem 1rem;
            border-radius: 6px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
            color: #212121 !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-radius: 6px;
        }
        :not(pre) > code, [data-testid="stSidebar"] code {
            background-color: #EEF3FF !important;
            color: #1B5BD6 !important;
            font-weight: 700;
            padding: 0.12rem 0.4rem;
            border-radius: 4px;
        }
        [data-stale="true"] { opacity: 1 !important; transition: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .stApp { background-color: #EBF1FD; color: #172337; }
        [data-testid="stSidebar"] {
            background-color: #172337;
            border-right: 2px solid #2874F0;
        }
        [data-testid="stSidebar"] * { color: #FFFFFF !important; }
        .block-container { padding-top: 3.6rem; }
        .fk-banner {
            background: linear-gradient(90deg, #172337 0%, #2874F0 100%);
            border-bottom: 4px solid #FFE500;
            color: white;
            padding: 1.05rem 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(23, 35, 55, 0.22);
            margin-bottom: 1.2rem;
        }
        .fk-banner h1 { margin: 0; font-size: 1.65rem; color: #FFE500; font-weight: 700; }
        .fk-banner p { margin: 0.25rem 0 0 0; font-size: 0.94rem; color: #F0F5FF; }
        div.stButton > button[kind="primary"] {
            background-color: #FB641B !important;
            border-color: #FB641B !important;
            color: #FFFFFF !important;
            border-radius: 4px;
            font-weight: 600;
        }
        div.stButton > button[kind="secondary"] {
            background-color: #FFE500 !important;
            border: 1px solid #E6CE00 !important;
            color: #172337 !important;
            border-radius: 4px;
            font-weight: 700;
        }
        [data-baseweb="tab-list"] {
            background-color: #FFFFFF;
            padding: 0.25rem 0.75rem 0 0.75rem;
            border-radius: 6px 6px 0 0;
        }
        [data-baseweb="tab-list"] button[role="tab"] {
            color: #334155 !important;
            font-weight: 500;
        }
        [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
            color: #2874F0 !important;
            font-weight: 700;
            border-bottom-color: #2874F0 !important;
        }
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D5E0F5;
            border-top: 3px solid #FFE500;
            padding: 0.8rem 1rem;
            border-radius: 6px;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricValue"], [data-testid="stMetricDelta"] {
            color: #172337 !important;
        }
        [data-testid="stSidebar"] code {
            background-color: #2874F0 !important;
            color: #FFE500 !important;
            font-weight: 700;
            padding: 0.12rem 0.4rem;
            border-radius: 4px;
        }
        :not(pre) > code {
            background-color: #E0EAFF !important;
            color: #172337 !important;
            padding: 0.12rem 0.35rem;
            border-radius: 4px;
        }
        [data-stale="true"] { opacity: 1 !important; transition: none !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def get_data() -> dict[str, pd.DataFrame]:
    return tech.load_datasets(DATA_DIR)


@st.cache_data
def get_preprocessed_data() -> dict:
    raw = get_data()
    return tech.preprocess_data(raw["customers"], raw["transactions"])


@st.cache_data
def get_rfm_table() -> pd.DataFrame:
    return tech.compute_rfm(get_preprocessed_data()["transactions_clean"])


@st.cache_data
def get_applications_summary() -> dict:
    d = get_data()
    p = get_preprocessed_data()
    cust = p["customers_clean"]
    tx = p["transactions_clean"]
    return {
        "clf": tech.run_classification(cust, tx, model_type="Decision Tree"),
        "km": tech.run_kmeans_rfm(get_rfm_table(), k=4),
        "ap": tech.run_apriori(tx, min_support=0.03, min_confidence=0.35, max_len=2),
        "fc": tech.forecast_monthly_sales(d["monthly_sales"], horizon=3),
        "anom": tech.detect_transaction_anomalies(tx, z_threshold=3.0),
        "nlp": tech.analyze_reviews(d["reviews"]),
    }


datasets = get_data()
prep = get_preprocessed_data()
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
        index=0,
        key="main_nav",
    )

    st.divider()
    st.markdown("**Dataset Snapshot**")
    st.write(f"- Customers: `{len(customers_clean):,}`")
    st.write(f"- Products: `{len(products):,}`")
    st.write(f"- Transactions: `{len(transactions_clean):,}`")
    st.write(f"- Reviews: `{len(reviews):,}`")

top_l, top_r = st.columns([5.2, 1.3])
with top_r:
    toggle_label = "✨ Bright Mode" if is_light else "🌿 Light Mode"
    if st.button(toggle_label, key="theme_toggle_btn", width="stretch"):
        st.session_state["ui_mode"] = "bright" if is_light else "light"
        st.rerun()

with top_l:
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
        st.dataframe(ds_summary, width="stretch", hide_index=True)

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
    top_l, top_r = st.columns([3, 1])
    top_l.info(
        "**How this demo works:** Pick any tool tab below, review the short code snippet, "
        "and click **Run Demo** — or click **Run All Demos** once to populate every tab."
    )
    if top_r.button("Run All Demos", type="primary", width="stretch"):
        st.session_state["demo_pandas_res"] = tech.preprocess_data(datasets["customers"], datasets["transactions"])
        st.session_state["demo_sqlite_res"] = tech.run_sql_query(
            DB_PATH,
            "SELECT category, COUNT(*) AS line_items, ROUND(SUM(total_amount), 2) AS revenue "
            "FROM transactions GROUP BY category ORDER BY revenue DESC;",
        )
        st.session_state["demo_sklearn_res"] = {
            "clf": tech.run_classification(customers_clean, transactions_clean, model_type="Decision Tree"),
            "km": tech.run_kmeans_rfm(get_rfm_table(), k=4),
            "fc": tech.forecast_monthly_sales(monthly_sales, horizon=3),
        }
        st.session_state["demo_mlxtend_res"] = tech.run_apriori(
            transactions_clean, min_support=0.03, min_confidence=0.35, max_len=2
        )
        mini_df = pd.DataFrame([{"review_text": "Amazing phone with fast delivery and great battery life!", "sentiment_label": "Positive"}])
        st.session_state["demo_vader_res"] = tech.analyze_reviews(mini_df)["scored_reviews"].iloc[0].to_dict()
        st.toast("All 7 tool demos executed!")

    tabs = st.tabs([
        "1. Pandas",
        "2. SQLite",
        "3. Scikit-learn",
        "4. MLxtend",
        "5. VADER",
        "6. Plotly",
        "7. Streamlit",
    ])

    # --- 1. Pandas ---
    with tabs[0]:
        st.markdown("**Pandas** — Loads CSVs into DataFrames, cleans missing/duplicate values, and aggregates by column.")
        pd_col_l, pd_col_r = st.columns([1.6, 1.0])
        with pd_col_l:
            pd_choice = st.radio(
                "Select Pandas Demo Query",
                ["Q1: Clean Missing / Duplicates", "Q2: Group & Count by Column", "Q3: Order & Return Stats"],
                horizontal=True,
                key="pd_q_choice",
            )
        with pd_col_r:
            if pd_choice.startswith("Q1"):
                pd_target = st.selectbox(
                    "Choose Option",
                    [
                        "age (Median Imputation)",
                        "city (Mode Imputation)",
                        "membership_tier (Mode Imputation)",
                        "gender (Mode Imputation)",
                        "transactions (Drop Duplicates)",
                        "All Columns (Full Audit)",
                    ],
                    key="pd_target_q1",
                )
            elif pd_choice.startswith("Q2"):
                pd_target = st.selectbox(
                    "Choose Column",
                    ["city", "membership_tier", "gender"],
                    key="pd_target_q2",
                )
            else:
                pd_target = st.selectbox(
                    "Choose Group Column",
                    ["category", "payment_method"],
                    key="pd_target_q3",
                )

        if pd_choice.startswith("Q1"):
            col_name = pd_target.split(" ")[0]
            if col_name == "age":
                code_str = "df['age'] = df['age'].fillna(df['age'].median())"
            elif col_name in {"city", "membership_tier", "gender"}:
                code_str = f"df['{col_name}'] = df['{col_name}'].fillna(df['{col_name}'].mode()[0])"
            elif col_name == "transactions":
                code_str = "transactions_clean = transactions.drop_duplicates()"
            else:
                code_str = "cleaned = tech.preprocess_data(customers, transactions)"
        elif pd_choice.startswith("Q2"):
            code_str = f"customers_clean['{pd_target}'].value_counts().reset_index()"
        else:
            code_str = (
                f"transactions_clean.groupby('{pd_target}', as_index=False).agg(\n"
                "    avg_order_inr=('total_amount', 'mean'), return_rate_pct=('is_returned', 'mean'))"
            )
        st.code(code_str, language="python")

        st.caption("Required Input Data Table (Before Running Query):")
        raw_cust = datasets["customers"]
        if pd_choice.startswith("Q1"):
            col_name = pd_target.split(" ")[0]
            if col_name == "age":
                m1, m2 = st.columns(2)
                m1.metric("Missing `age` Values (Raw)", int(raw_cust["age"].isna().sum()))
                m2.metric("Median `age`", f"{raw_cust['age'].median():.1f}")
                st.dataframe(raw_cust[raw_cust["age"].isna()].head(5), width="stretch", hide_index=True)
            elif col_name in {"city", "membership_tier", "gender"}:
                m1, m2 = st.columns(2)
                m1.metric(f"Missing `{col_name}` Values (Raw)", int(raw_cust[col_name].isna().sum()))
                m2.metric(f"Most Frequent `{col_name}` (Mode)", str(raw_cust[col_name].mode()[0]))
                st.dataframe(raw_cust[["customer_id", col_name, "age"]].head(5), width="stretch", hide_index=True)
            elif col_name == "transactions":
                st.metric("Duplicate Rows (Transactions)", int(datasets["transactions"].duplicated().sum()))
                st.dataframe(datasets["transactions"][["order_id", "customer_id", "product_name", "total_amount"]].head(5), width="stretch", hide_index=True)
            else:
                null_summary = pd.DataFrame({
                    "column": raw_cust.columns,
                    "missing_count": [int(raw_cust[c].isna().sum()) for c in raw_cust.columns],
                })
                st.dataframe(null_summary, width="stretch", hide_index=True)
        elif pd_choice.startswith("Q2"):
            st.dataframe(customers_clean[["customer_id", pd_target, "age"]].head(5), width="stretch", hide_index=True)
        else:
            st.dataframe(transactions_clean[["order_id", pd_target, "total_amount", "is_returned"]].head(5), width="stretch", hide_index=True)

        if st.button("Run Selected Query", key="demo_pandas", type="primary"):
            if pd_choice.startswith("Q1"):
                col_name = pd_target.split(" ")[0]
                if col_name in {"city", "membership_tier", "gender"}:
                    df_copy = raw_cust.copy()
                    mode_val = df_copy[col_name].mode()[0]
                    before_n = int(df_copy[col_name].isna().sum())
                    df_copy[col_name] = df_copy[col_name].fillna(mode_val)
                    st.session_state["demo_pandas_res"] = ("Q1_COL", col_name, {"before": before_n, "after": int(df_copy[col_name].isna().sum()), "fill_val": mode_val, "df": df_copy})
                else:
                    st.session_state["demo_pandas_res"] = ("Q1", pd_target, tech.preprocess_data(datasets["customers"], datasets["transactions"]))
            elif pd_choice.startswith("Q2"):
                grp_df = customers_clean[pd_target].value_counts().reset_index()
                grp_df.columns = [pd_target, "customer_count"]
                st.session_state["demo_pandas_res"] = ("Q2", pd_target, grp_df)
            else:
                agg_df = transactions_clean.groupby(pd_target, as_index=False).agg(
                    orders=("order_id", "nunique"),
                    avg_order_inr=("total_amount", "mean"),
                    return_rate_pct=("is_returned", lambda s: round(100 * s.mean(), 2)),
                ).round(2).sort_values("orders", ascending=False)
                st.session_state["demo_pandas_res"] = ("Q3", pd_target, agg_df)

        if "demo_pandas_res" in st.session_state:
            st.caption("Query Output:")
            res_tuple = st.session_state["demo_pandas_res"]
            if len(res_tuple) == 3:
                q_tag, q_tgt, res_obj = res_tuple
            else:
                q_tag, res_obj = res_tuple
                q_tgt = "age"
            if q_tag == "Q1":
                st.success(
                    f"Cleaned ({q_tgt})! Missing `age` values: {res_obj['missing_before']['customers_age_nulls']} → "
                    f"{res_obj['missing_after']['customers_age_nulls']} (median = {res_obj['median_age_imputed']:.1f})."
                )
                st.dataframe(res_obj["customers_clean"].head(5), width="stretch", hide_index=True)
            elif q_tag == "Q1_COL":
                st.success(
                    f"Checked & cleaned `{q_tgt}`! Missing values: {res_obj['before']} → {res_obj['after']} "
                    f"(mode = `{res_obj['fill_val']}`)."
                )
                st.dataframe(res_obj["df"][["customer_id", q_tgt, "age"]].head(5), width="stretch", hide_index=True)
            else:
                st.dataframe(res_obj, width="stretch", hide_index=True)

    # --- 2. SQLite ---
    with tabs[1]:
        st.markdown("**SQLite** — Queries structured Flipkart tables in `data/flipkart.db` using SQL.")
        sql_queries = {
            "Q1: Revenue by Category": (
                "SELECT category, COUNT(*) AS line_items, ROUND(SUM(total_amount), 2) AS revenue\n"
                "FROM transactions\n"
                "GROUP BY category\n"
                "ORDER BY revenue DESC;"
            ),
            "Q2: Top 5 Cities by Revenue": (
                "SELECT c.city, COUNT(DISTINCT t.order_id) AS orders, ROUND(SUM(t.total_amount), 2) AS revenue\n"
                "FROM transactions t\n"
                "JOIN customers c ON t.customer_id = c.customer_id\n"
                "GROUP BY c.city\n"
                "ORDER BY revenue DESC LIMIT 5;"
            ),
            "Q3: Payment Method Breakdown": (
                "SELECT payment_method, COUNT(*) AS orders, ROUND(AVG(discount_pct), 2) AS avg_discount\n"
                "FROM transactions\n"
                "GROUP BY payment_method\n"
                "ORDER BY orders DESC;"
            ),
        }
        sql_choice = st.radio("Select SQLite Demo Query", list(sql_queries.keys()), horizontal=True, key="sql_q_choice")
        st.code(sql_queries[sql_choice], language="sql")

        st.caption("Source Table Preview (`flipkart.db`):")
        if sql_choice.startswith("Q2"):
            joined_preview = transactions_clean.merge(
                customers_clean[["customer_id", "city"]], on="customer_id", how="left"
            )[["order_id", "customer_id", "city", "total_amount"]].head(5)
            st.dataframe(joined_preview, width="stretch", hide_index=True)
        else:
            st.dataframe(
                transactions_clean[["order_id", "category", "payment_method", "discount_pct", "total_amount"]].head(5),
                width="stretch",
                hide_index=True,
            )

        if st.button("Run Selected Query", key="demo_sqlite", type="primary"):
            st.session_state["demo_sqlite_res"] = tech.run_sql_query(DB_PATH, sql_queries[sql_choice])

        if "demo_sqlite_res" in st.session_state:
            st.caption("Query Output:")
            st.dataframe(st.session_state["demo_sqlite_res"], width="stretch", hide_index=True)

    # --- 3. Scikit-learn ---
    with tabs[2]:
        st.markdown("**Scikit-learn** — Runs **Decision Tree Classification**, **K-Means Clustering**, and **Demand Prediction**.")
        sk_queries = {
            "Q1: Decision Tree Classification": (
                "clf_res = tech.run_classification(customers_clean, transactions_clean, model_type='Decision Tree')"
            ),
            "Q2: K-Means RFM Clustering (k=4)": (
                "km_res = tech.run_kmeans_rfm(get_rfm_table(), k=4)"
            ),
            "Q3: Demand Prediction (4 Months)": (
                "fc_res = tech.forecast_monthly_sales(monthly_sales, horizon=4)"
            ),
        }
        sk_choice = st.radio("Select Scikit-learn Demo Query", list(sk_queries.keys()), horizontal=True, key="sk_q_choice")
        st.code(sk_queries[sk_choice], language="python")

        st.caption("Input Data Preview:")
        if sk_choice.startswith("Q1"):
            st.dataframe(customers_clean[["customer_id", "age", "is_plus_member", "city"]].head(5), width="stretch", hide_index=True)
        elif sk_choice.startswith("Q2"):
            st.dataframe(get_rfm_table().head(5), width="stretch", hide_index=True)
        else:
            st.dataframe(monthly_sales[["year_month", "total_revenue", "total_orders", "avg_discount"]].head(5), width="stretch", hide_index=True)

        if st.button("Run Selected Query", key="demo_sklearn", type="primary"):
            if sk_choice.startswith("Q1"):
                st.session_state["demo_sklearn_single"] = (
                    "Q1",
                    tech.run_classification(customers_clean, transactions_clean, model_type="Decision Tree"),
                )
            elif sk_choice.startswith("Q2"):
                st.session_state["demo_sklearn_single"] = (
                    "Q2",
                    tech.run_kmeans_rfm(get_rfm_table(), k=4),
                )
            else:
                st.session_state["demo_sklearn_single"] = (
                    "Q3",
                    tech.forecast_monthly_sales(monthly_sales, horizon=4),
                )

        if "demo_sklearn_single" in st.session_state:
            st.caption("Model Output:")
            q_tag, res = st.session_state["demo_sklearn_single"]
            if q_tag == "Q1":
                st.metric("Decision Tree Accuracy", f"{res['accuracy']:.2%}")
                st.dataframe(res["feature_importances"], width="stretch", hide_index=True)
            elif q_tag == "Q2":
                st.metric("K-Means Silhouette Score (k=4)", f"{res['silhouette_score']:.4f}")
                st.dataframe(res["summary"], width="stretch", hide_index=True)
            else:
                st.metric("Next-Month Demand Forecast", f"₹{res['forecast']['trend_forecast'].iloc[0]:,.0f}")
                st.dataframe(res["forecast"], width="stretch", hide_index=True)
        elif "demo_sklearn_res" in st.session_state:
            sk = st.session_state["demo_sklearn_res"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Decision Tree Accuracy", f"{sk['clf']['accuracy']:.2%}")
            c2.metric("K-Means Silhouette (k=4)", f"{sk['km']['silhouette_score']:.4f}")
            c3.metric("Next-Month Demand Forecast", f"₹{sk['fc']['forecast']['trend_forecast'].iloc[0]:,.0f}")

    # --- 4. MLxtend ---
    with tabs[3]:
        st.markdown("**MLxtend (Apriori)** — Finds products frequently bought together using Support, Confidence, and Lift.")
        ap_queries = {
            "Q1: Standard Rules (Sup ≥ 0.03, Conf ≥ 0.35)": (0.03, 0.35, 2),
            "Q2: High-Confidence Rules (Sup ≥ 0.02, Conf ≥ 0.50)": (0.02, 0.50, 2),
            "Q3: 3-Item Combos (Sup ≥ 0.015, Conf ≥ 0.30)": (0.015, 0.30, 3),
        }
        ap_choice = st.radio("Select Apriori Demo Query", list(ap_queries.keys()), horizontal=True, key="ap_q_choice")
        sup, conf, mlen = ap_queries[ap_choice]
        st.code(
            f"ap_res = tech.run_apriori(transactions_clean, min_support={sup}, min_confidence={conf}, max_len={mlen})",
            language="python",
        )
        st.caption("Input Order Baskets Preview (`transactions.csv`):")
        st.dataframe(transactions_clean[["order_id", "product_name", "category", "quantity"]].head(5), width="stretch", hide_index=True)

        if st.button("Run Selected Query", key="demo_mlxtend", type="primary"):
            st.session_state["demo_mlxtend_res"] = tech.run_apriori(
                transactions_clean, min_support=sup, min_confidence=conf, max_len=mlen
            )

        if "demo_mlxtend_res" in st.session_state:
            st.caption("Association Rules Output:")
            ap_res = st.session_state["demo_mlxtend_res"]
            if ap_res["rules"].empty:
                st.warning("No rules found for this threshold.")
            else:
                st.dataframe(
                    ap_res["rules"][["antecedent", "consequent", "support", "confidence", "lift"]].head(8),
                    width="stretch",
                    hide_index=True,
                )

    # --- 5. VADER ---
    with tabs[4]:
        st.markdown("**VADER** — Scores customer review text into Positive, Negative, or Neutral sentiment.")
        vader_presets = {
            "Q1: Positive Review": "Amazing phone with super fast delivery and great battery life!",
            "Q2: Negative Review": "Worst experience! Defective item, poor quality and slow support.",
            "Q3: Neutral Review": "Product is okay for the price, delivery took a bit longer.",
        }
        v_choice = st.radio("Select Sample Review Query", list(vader_presets.keys()), horizontal=True, key="vader_q_choice")
        rev_text = st.text_input("Review Text (editable):", vader_presets[v_choice], key=f"demo_vader_text_{v_choice[:2]}")
        st.code(
            "scores = analyzer.polarity_scores(review_text)\n"
            "sentiment = 'Positive' if scores['compound'] > 0 else 'Negative'",
            language="python",
        )
        st.caption("Sample Reviews Table (`reviews.csv`):")
        st.dataframe(reviews[["review_id", "product_name", "rating", "review_text"]].head(4), width="stretch", hide_index=True)

        if st.button("Run Selected Query", key="demo_vader", type="primary"):
            mini_df = pd.DataFrame([{"review_text": rev_text, "sentiment_label": "Positive"}])
            st.session_state["demo_vader_res"] = tech.analyze_reviews(mini_df)["scored_reviews"].iloc[0].to_dict()

        if "demo_vader_res" in st.session_state:
            res_row = st.session_state["demo_vader_res"]
            st.success(f"Sentiment: **{res_row['predicted_sentiment']}** (Polarity Score: `{res_row['polarity_score']}`)")

    # --- 6. Plotly ---
    with tabs[5]:
        st.markdown("**Plotly** — Interactive Line, Bar, and Circle (Donut) charts with hover tooltips & zoom.")
        pl_col_l, pl_col_r = st.columns([1.6, 1.0])
        with pl_col_l:
            pl_choice = st.radio(
                "Select Plotly Data Query",
                ["Q1: Monthly Revenue", "Q2: Monthly Order Volume", "Q3: Category Revenue"],
                horizontal=True,
                key="pl_q_choice",
            )
        with pl_col_r:
            chart_type = st.selectbox(
                "Choose Graph Type",
                ["Bar", "Line", "Circle (Donut)"],
                key="pl_chart_type",
            )

        if pl_choice.startswith("Q1"):
            plot_df, x_col, y_col, df_name = monthly_sales, "year_month", "total_revenue", "monthly_sales"
        elif pl_choice.startswith("Q2"):
            plot_df, x_col, y_col, df_name = monthly_sales, "year_month", "total_orders", "monthly_sales"
        else:
            plot_df = transactions_clean.groupby("category", as_index=False)["total_amount"].sum().sort_values("total_amount", ascending=False)
            x_col, y_col, df_name = "category", "total_amount", "cat_rev"

        kind = "circle" if chart_type.startswith("Circle") else chart_type.lower()
        if kind == "line":
            st.code(f"px.line({df_name}, x='{x_col}', y='{y_col}', markers=True)", language="python")
        elif kind == "bar":
            st.code(f"px.bar({df_name}, x='{x_col}', y='{y_col}')", language="python")
        else:
            st.code(f"px.pie({df_name}, names='{x_col}', values='{y_col}', hole=0.45)", language="python")

        st.caption("Input Data Table:")
        st.dataframe(plot_df.head(6), width="stretch", hide_index=True)

        if st.button("Run Selected Query", key="demo_plotly", type="primary"):
            st.session_state["demo_plotly_res"] = (plot_df, x_col, y_col, kind, f"{pl_choice} ({chart_type})")

        if "demo_plotly_res" in st.session_state:
            p_df, px_col, py_col, p_kind, p_title = st.session_state["demo_plotly_res"]
            try:
                import plotly.express as px  # type: ignore

                if p_kind == "line":
                    fig = px.line(p_df, x=px_col, y=py_col, markers=True, title=p_title)
                elif p_kind == "bar":
                    fig = px.bar(p_df, x=px_col, y=py_col, color=px_col, title=p_title)
                else:
                    fig = px.pie(p_df, names=px_col, values=py_col, hole=0.45, title=p_title)
                st.plotly_chart(fig, width="stretch")
            except ImportError:
                base = alt.Chart(p_df)
                if p_kind == "circle":
                    chart = (
                        base.mark_arc(innerRadius=55)
                        .encode(
                            theta=alt.Theta(f"{py_col}:Q"),
                            color=alt.Color(f"{px_col}:N", title=px_col),
                            tooltip=[px_col, alt.Tooltip(f"{py_col}:Q", format=",.2f")],
                        )
                        .properties(height=300)
                    )
                else:
                    mark = base.mark_line(point=True, color="#2874F0") if p_kind == "line" else base.mark_bar(color="#2874F0")
                    chart = (
                        mark.encode(
                            x=alt.X(f"{px_col}:N", title=px_col),
                            y=alt.Y(f"{py_col}:Q", title=py_col),
                            tooltip=[px_col, alt.Tooltip(f"{py_col}:Q", format=",.2f")],
                        )
                        .properties(height=280)
                        .interactive()
                    )
                st.altair_chart(chart, width="stretch")

    # --- 7. Streamlit ---
    with tabs[6]:
        st.markdown("**Streamlit** — Interactive UI widgets (`radio`, `selectbox`, `slider`, `text_input`) filtering `products.csv` live.")
        st_queries = {
            "Q1: Mobiles under ₹30,000": ("Mobiles", 0, 30000, ""),
            "Q2: Premium Electronics (≥ ₹20,000)": ("Electronics", 20000, 100000, ""),
            "Q3: Custom Interactive Filter": None,
        }
        st_choice = st.radio("Select Streamlit Demo Preset", list(st_queries.keys()), horizontal=True, key="st_q_choice")
        st.code(
            "cat = st.selectbox('Category', categories)\n"
            "filtered = products[(products['category'] == cat) & (products['base_price'] >= min_p)]",
            language="python",
        )
        st.caption("Source Catalog Preview (`products.csv`):")
        st.dataframe(products[["product_id", "product_name", "category", "base_price", "avg_rating"]].head(5), width="stretch", hide_index=True)

        preset = st_queries[st_choice]
        if preset is not None:
            sel_cat, min_p, max_p, kw = preset
            filtered = products[
                (products["category"] == sel_cat)
                & (products["base_price"] >= min_p)
                & (products["base_price"] <= max_p)
            ]
        else:
            w1, w2, w3 = st.columns(3)
            sel_cat = w1.selectbox("Category", sorted(products["category"].unique()), key="demo_st_cat")
            min_p = w2.slider("Min Price (INR)", 0, 50000, 1000, step=500, key="demo_st_slider")
            kw = w3.text_input("Search Keyword", "", key="demo_st_kw")
            filtered = products[
                (products["category"] == sel_cat)
                & (products["base_price"] >= min_p)
                & (products["product_name"].str.contains(kw, case=False, na=False))
            ]

        if st.button("Run Selected Query", key="demo_streamlit", type="primary"):
            st.session_state["demo_st_res"] = filtered[["product_name", "brand", "base_price", "avg_rating"]]

        if "demo_st_res" in st.session_state:
            st.caption("Filtered Output:")
            st.dataframe(st.session_state["demo_st_res"], width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# 3. Data Mining Applications
# ---------------------------------------------------------------------------
else:
    st.subheader("3. Data Mining Applications in E-Commerce")
    st.caption("Concise summary of the six core techniques implemented in `techniques.py`.")

    apps_res = get_applications_summary()
    clf_ex = apps_res["clf"]
    km_ex = apps_res["km"]
    ap_ex = apps_res["ap"]
    fc_ex = apps_res["fc"]
    anom_ex = apps_res["anom"]
    nlp_ex = apps_res["nlp"]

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
