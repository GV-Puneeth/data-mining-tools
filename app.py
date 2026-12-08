"""Flipkart E-Commerce Data Mining & Analytics Platform — Streamlit Dashboard."""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import techniques as tech
from data import loader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
DB_PATH = loader.DB_PATH

st.set_page_config(
    page_title="Flipkart E-Commerce Analytics & Data Mining",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, minimal SaaS analytics styling (off-white canvas + royal blue primary)
st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; color: #0F172A; font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
    [data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E2E8F0; }
    .block-container { padding-top: 2.2rem; padding-bottom: 2.5rem; }
    .page-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        padding: 1rem 1.25rem;
        border-radius: 8px;
        margin-bottom: 1.25rem;
    }
    .page-header h1 { margin: 0; font-size: 1.5rem; font-weight: 700; color: #0F172A; }
    .page-header p { margin: 0.25rem 0 0 0; font-size: 0.9rem; color: #475569; }
    [data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 0.85rem 1rem;
        border-radius: 8px;
    }
    [data-baseweb="tab-list"] {
        background-color: #FFFFFF;
        padding: 0.2rem 0.6rem 0 0.6rem;
        border: 1px solid #E2E8F0;
        border-bottom: none;
        border-radius: 8px 8px 0 0;
    }
    [data-baseweb="tab-list"] button[role="tab"] { color: #475569 !important; font-weight: 500; }
    [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {
        color: #2563EB !important;
        font-weight: 600;
        border-bottom-color: #2563EB !important;
    }
    [data-stale="true"] { opacity: 1 !important; transition: none !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=20, r=20, t=40, b=20),
    font=dict(family="Inter, sans-serif", color="#0F172A"),
)
ROYAL_BLUE = "#2563EB"
BLUE_PALETTE = ["#2563EB", "#3B82F6", "#60A5FA", "#93C5FD", "#1D4ED8", "#1E40AF"]


# ---------------------------------------------------------------------------
# Cached Data & Heavy Computation Helpers
# ---------------------------------------------------------------------------

@st.cache_data
def get_processed_data() -> dict[str, pd.DataFrame]:
    return tech.load_datasets(DATA_DIR)


@st.cache_data
def get_clean_data() -> dict:
    d = get_processed_data()
    return tech.preprocess_data(d["customers"], d["transactions"])


@st.cache_data
def get_orders_status_df() -> pd.DataFrame:
    return tech.run_sql_query(
        DB_PATH,
        "SELECT order_status, COUNT(*) AS orders FROM orders GROUP BY order_status ORDER BY orders DESC;",
    )


@st.cache_data
def get_rfm_df() -> pd.DataFrame:
    return tech.compute_rfm(get_clean_data()["transactions_clean"])


@st.cache_data
def get_raw_file_df(filename: str) -> pd.DataFrame:
    return tech.load_raw_csv(RAW_DIR, filename)


data = get_processed_data()
clean_bundle = get_clean_data()
customers_df = clean_bundle["customers_clean"]
tx_df = clean_bundle["transactions_clean"]
products_df = data["products"]
monthly_df = data["monthly_sales"]
reviews_df = data["reviews"]
cancelled_df = data["cancelled_orders"]

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    if os.path.exists(os.path.join(BASE_DIR, "assets", "logo.png")):
        st.image(os.path.join(BASE_DIR, "assets", "logo.png"), width=64)
    st.markdown("### Flipkart Analytics")
    st.caption("Indian E-Commerce Data Mining")

    page = st.radio(
        "Workspace",
        [
            "A. Project Overview",
            "B. Data Explorer",
            "C. Data Preprocessing",
            "D. Data Mining Applications",
            "E. Tools Demonstration",
        ],
        key="nav_page",
    )

    st.divider()
    st.markdown("**Warehouse Summary**")
    st.write(f"Active Orders: `{tx_df['order_id'].nunique():,}`")
    st.write(f"Cancelled / Unavail: `{len(cancelled_df):,}`")
    st.write(f"Unique Customers: `{customers_df['customer_unique_id'].nunique():,}`")
    st.write(f"Catalog Products: `{len(products_df):,}`")
    st.write(f"Customer Reviews: `{len(reviews_df):,}`")

st.markdown(
    """
    <div class="page-header">
        <h1>Flipkart E-Commerce Data Mining &amp; Analytics Platform</h1>
        <p>Indian E-Commerce Analytics (Real Kaggle Base, Localized to Indian States) &middot; SQLite Warehouse &middot; Scikit-learn &middot; MLxtend &middot; VADER</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# A. PROJECT OVERVIEW
# ===========================================================================
if page.startswith("A."):
    st.subheader("A. Project Overview")

    # Filters that respond across overview charts
    f1, f2 = st.columns([2, 1])
    states = ["All States"] + sorted(tx_df["customer_state"].dropna().unique().tolist())
    sel_state = f1.selectbox("Filter by Customer State", states, key="ov_state")
    min_date = tx_df["order_purchase_timestamp"].min().date()
    max_date = tx_df["order_purchase_timestamp"].max().date()
    date_range = f2.date_input("Purchase Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date, key="ov_dates")

    ov_tx = tx_df
    if sel_state != "All States":
        ov_tx = ov_tx[ov_tx["customer_state"] == sel_state]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        ov_tx = ov_tx[(ov_tx["order_purchase_timestamp"] >= start_d) & (ov_tx["order_purchase_timestamp"] < end_d)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Active Orders", f"{ov_tx['order_id'].nunique():,}")
    k2.metric("Gross Revenue (INR)", f"₹{ov_tx['total_amount'].sum():,.0f}")
    k3.metric("Unique Customers", f"{ov_tx['customer_unique_id'].nunique():,}")
    k4.metric("Products Sold", f"{ov_tx['product_id'].nunique():,}")

    c_left, c_right = st.columns([1.4, 1])
    with c_left:
        rev_trend = (
            ov_tx.groupby("year_month", as_index=False)["total_amount"]
            .sum()
            .sort_values("year_month")
        )
        fig_rev = px.line(
            rev_trend,
            x="year_month",
            y="total_amount",
            markers=True,
            title="Monthly Revenue Trend (INR)",
            labels={"year_month": "Month", "total_amount": "Revenue (₹)"},
        )
        fig_rev.update_traces(line_color=ROYAL_BLUE)
        fig_rev.update_layout(**PLOTLY_LAYOUT, height=340)
        st.plotly_chart(fig_rev, width="stretch")

    with c_right:
        pay_dist = (
            ov_tx.groupby("payment_method", as_index=False)["order_id"]
            .nunique()
            .rename(columns={"order_id": "orders"})
            .sort_values("orders", ascending=False)
        )
        fig_pay = px.pie(
            pay_dist,
            names="payment_method",
            values="orders",
            hole=0.5,
            title="Payment Method Distribution",
            color_discrete_sequence=BLUE_PALETTE,
        )
        fig_pay.update_layout(**PLOTLY_LAYOUT, height=340)
        st.plotly_chart(fig_pay, width="stretch")

    c2_left, c2_right = st.columns(2)
    with c2_left:
        cat_orders = (
            ov_tx.groupby("category", as_index=False)["order_id"]
            .nunique()
            .rename(columns={"order_id": "orders"})
            .sort_values("orders", ascending=False)
            .head(12)
        )
        fig_cat = px.bar(
            cat_orders.sort_values("orders"),
            x="orders",
            y="category",
            orientation="h",
            title="Top 12 Product Categories by Orders",
            labels={"orders": "Unique Orders", "category": "Category"},
        )
        fig_cat.update_traces(marker_color=ROYAL_BLUE)
        fig_cat.update_layout(**PLOTLY_LAYOUT, height=380)
        st.plotly_chart(fig_cat, width="stretch")

    with c2_right:
        status_df = get_orders_status_df()
        fig_stat = px.bar(
            status_df,
            x="order_status",
            y="orders",
            title="Order Status Distribution (All 99,441 Flipkart Orders)",
            labels={"order_status": "Status", "orders": "Order Count"},
        )
        fig_stat.update_traces(marker_color=ROYAL_BLUE)
        fig_stat.update_layout(**PLOTLY_LAYOUT, height=380)
        st.plotly_chart(fig_stat, width="stretch")

    st.markdown("#### Top-Selling Products (by Revenue)")
    top_prods = (
        ov_tx.groupby(["product_id", "category"], as_index=False)
        .agg(
            units_sold=("order_item_id", "count"),
            orders=("order_id", "nunique"),
            revenue_inr=("total_amount", "sum"),
        )
        .sort_values("revenue_inr", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    top_prods["revenue_inr"] = top_prods["revenue_inr"].round(2)
    st.dataframe(top_prods, width="stretch", hide_index=True)

    with st.expander("Dataset Source Attribution & Data Dictionary"):
        st.write(
            f"**Dataset:** {loader.DATASET_ATTRIBUTION['name']} ({loader.DATASET_ATTRIBUTION['source']})  \n"
            f"**URL:** {loader.DATASET_ATTRIBUTION['url']}  \n"
            f"**Period:** {loader.DATASET_ATTRIBUTION['period']}  \n"
            f"**Note:** Cancelled and unavailable orders (`{len(cancelled_df):,}`) are separated into `cancelled_orders.csv`."
        )
        st.dataframe(pd.DataFrame(loader.DATA_DICTIONARY), width="stretch", hide_index=True)


# ===========================================================================
# B. DATA EXPLORER
# ===========================================================================
elif page.startswith("B."):
    st.subheader("B. Data Explorer")
    st.caption("Inspect, filter, sort, and export the raw Kaggle Flipkart & Raw CSVs and processed warehouse tables.")

    dataset_options = {
        "Processed: Transactions (Joined Active Orders)": ("processed", "transactions"),
        "Processed: Cancelled & Unavailable Orders": ("processed", "cancelled_orders"),
        "Processed: Monthly Sales Summary": ("processed", "monthly_sales"),
        "Processed: Reviews": ("processed", "reviews"),
        **{f"Raw: {fname}": ("raw", fname) for fname in sorted(loader.EXPECTED_SCHEMAS.keys())},
    }
    chosen_label = st.selectbox("Select Dataset", list(dataset_options.keys()), key="exp_ds")
    kind, ref = dataset_options[chosen_label]

    if kind == "processed":
        exp_df = tx_df if ref == "transactions" else data[ref]
    else:
        exp_df = get_raw_file_df(ref)

    d1, d2, d3 = st.columns(3)
    d1.metric("Rows", f"{len(exp_df):,}")
    d2.metric("Columns", f"{exp_df.shape[1]}")
    d3.metric("Missing Cells", f"{int(exp_df.isna().sum().sum()):,}")

    # Contextual filters
    fc1, fc2, fc3 = st.columns(3)
    search_term = fc1.text_input("Search across text columns", "", key="exp_search")

    filtered_df = exp_df
    if "category" in filtered_df.columns:
        cats = ["All"] + sorted(filtered_df["category"].dropna().unique().tolist())
        sel_cat = fc2.selectbox("Filter by Category", cats, key="exp_cat")
        if sel_cat != "All":
            filtered_df = filtered_df[filtered_df["category"] == sel_cat]
    elif "order_status" in filtered_df.columns:
        statuses = ["All"] + sorted(filtered_df["order_status"].dropna().unique().tolist())
        sel_st = fc2.selectbox("Filter by Status", statuses, key="exp_status")
        if sel_st != "All":
            filtered_df = filtered_df[filtered_df["order_status"] == sel_st]
    else:
        sort_col = fc2.selectbox("Sort by Column", filtered_df.columns.tolist(), key="exp_sort_col")
        filtered_df = filtered_df.sort_values(sort_col, ascending=False)

    if "customer_state" in filtered_df.columns:
        st_opts = ["All"] + sorted(filtered_df["customer_state"].dropna().unique().tolist())
        sel_loc = fc3.selectbox("Filter by State", st_opts, key="exp_state")
        if sel_loc != "All":
            filtered_df = filtered_df[filtered_df["customer_state"] == sel_loc]
    elif "order_purchase_timestamp" in filtered_df.columns:
        ts = pd.to_datetime(filtered_df["order_purchase_timestamp"], errors="coerce").dropna()
        if not ts.empty:
            dr = fc3.date_input("Date Filter", value=(ts.min().date(), ts.max().date()), key="exp_date")
            if isinstance(dr, tuple) and len(dr) == 2:
                filtered_df = filtered_df[
                    (pd.to_datetime(filtered_df["order_purchase_timestamp"], errors="coerce") >= pd.Timestamp(dr[0]))
                    & (pd.to_datetime(filtered_df["order_purchase_timestamp"], errors="coerce") <= pd.Timestamp(dr[1]) + pd.Timedelta(days=1))
                ]

    if search_term.strip():
        str_cols = filtered_df.select_dtypes(include=["object", "string"]).columns
        if len(str_cols) > 0:
            mask = filtered_df[str_cols].astype(str).apply(lambda col: col.str.contains(search_term, case=False, na=False)).any(axis=1)
            filtered_df = filtered_df[mask]

    st.write(f"Showing **{min(500, len(filtered_df)):,}** of **{len(filtered_df):,}** matching rows.")
    preview_df = filtered_df.head(500)
    st.dataframe(preview_df, width="stretch", hide_index=True)

    csv_bytes = filtered_df.head(10000).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered CSV (up to 10,000 rows)",
        data=csv_bytes,
        file_name=f"{ref}_filtered.csv",
        mime="text/csv",
        type="primary",
    )


# ===========================================================================
# C. DATA PREPROCESSING
# ===========================================================================
elif page.startswith("C."):
    st.subheader("C. Data Preprocessing Pipeline")
    st.caption("End-to-end data quality audit and transformation techniques executed on real Flipkart records.")

    prep_tabs = st.tabs([
        "1. Missing & Duplicates",
        "2. Aggregation & Sampling",
        "3. Feature Engineering",
        "4. Discretization & Normalization",
        "5. Dimensionality Reduction (PCA)",
    ])

    with prep_tabs[0]:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Missing-Value Audit (Raw Transactions)")
            st.dataframe(tech.get_missing_value_audit(data["transactions"]), width="stretch", hide_index=True)
        with col2:
            st.markdown("#### Before vs. After Cleaning Summary")
            audit_cmp = pd.DataFrame([
                {"Metric": "Transactions Null Cells", "Before": clean_bundle["missing_before"]["transactions_nulls"], "After": clean_bundle["missing_after"]["transactions_nulls"]},
                {"Metric": "Duplicate Transaction Rows", "Before": clean_bundle["missing_before"]["duplicate_rows"], "After": clean_bundle["missing_after"]["duplicate_rows"]},
                {"Metric": "Customer Null Cells", "Before": clean_bundle["missing_before"]["customers_nulls"], "After": clean_bundle["missing_after"]["customers_nulls"]},
            ])
            st.dataframe(audit_cmp, width="stretch", hide_index=True)
            st.info("Remaining nulls in `order_delivered_customer_date` & `delivery_days` belong to non-delivered in-transit/invoiced orders.")

    with prep_tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Data Aggregation")
            agg_dim = st.selectbox("Aggregate Transactions By", ["customer_state", "category", "payment_method", "year_month"], key="prep_agg_dim")
            agg_out = (
                tx_df.groupby(agg_dim, as_index=False)
                .agg(orders=("order_id", "nunique"), items=("order_item_id", "count"), revenue_inr=("total_amount", "sum"))
                .sort_values("revenue_inr", ascending=False)
                .head(15)
            )
            agg_out["revenue_inr"] = agg_out["revenue_inr"].round(2)
            st.dataframe(agg_out, width="stretch", hide_index=True)

        with c2:
            st.markdown("#### Sampling (Random / Stratified)")
            samp_n = st.slider("Sample Size", 100, 2000, 300, step=100, key="prep_samp_n")
            strat = st.checkbox("Stratify by `customer_state`", value=True, key="prep_strat")
            samp_df = tech.sample_dataset(tx_df, n_rows=samp_n, stratify_col="customer_state" if strat else None)
            st.write(f"Sampled **{len(samp_df)}** rows across **{samp_df['customer_state'].nunique()}** states.")
            st.dataframe(samp_df[["order_id", "customer_state", "category", "total_amount"]].head(10), width="stretch", hide_index=True)

    with prep_tabs[2]:
        st.markdown("#### Feature Creation")
        st.write("Engineered domain features: `freight_ratio` (`freight_value / price`), `is_high_installment` (`>= 6` installments), and `is_late_delivery`.")
        feat_df = tech.create_engineered_features(tx_df.head(1000))
        st.dataframe(
            feat_df[["order_id", "price", "freight_value", "freight_ratio", "payment_installments", "is_high_installment", "is_late_delivery"]].head(15),
            width="stretch",
            hide_index=True,
        )

    with prep_tabs[3]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Discretization (Binning)")
            disc_col = st.selectbox("Column to Discretize", ["total_amount", "price", "freight_value", "delivery_days"], key="prep_disc_col")
            disc_bins = st.slider("Number of Bins", 3, 6, 4, key="prep_disc_bins")
            disc_strat = st.radio("Strategy", ["quantile", "uniform"], horizontal=True, key="prep_disc_strat")
            st.dataframe(tech.discretize_feature(tx_df, column=disc_col, bins=disc_bins, strategy=disc_strat), width="stretch", hide_index=True)

        with c2:
            st.markdown("#### Normalization (Before & After)")
            norm_method = st.radio("Scaler", ["standard", "minmax"], horizontal=True, key="prep_norm_method")
            norm_res = tech.normalize_features(tx_df, ["price", "freight_value", "total_amount"], method=norm_method)
            st.caption("Before Scaling")
            st.dataframe(norm_res["before_stats"], width="stretch", hide_index=True)
            st.caption("After Scaling")
            st.dataframe(norm_res["after_stats"], width="stretch", hide_index=True)

    with prep_tabs[4]:
        st.markdown("#### Dimensionality Reduction (PCA)")
        pca_cols = ["price", "freight_value", "total_amount", "payment_installments", "product_weight_g", "delivery_days"]
        pca_res = tech.run_pca_reduction(tx_df, pca_cols, n_components=2)
        pc1, pc2 = st.columns([1, 1.5])
        with pc1:
            st.dataframe(pca_res["variance"], width="stretch", hide_index=True)
        with pc2:
            fig_pca = px.scatter(
                pca_res["projection"].head(1500),
                x="PC1",
                y="PC2",
                opacity=0.6,
                title="2D PCA Projection of Flipkart Transaction Features (Sample)",
            )
            fig_pca.update_traces(marker_color=ROYAL_BLUE)
            fig_pca.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig_pca, width="stretch")


# ===========================================================================
# D. DATA MINING APPLICATIONS
# ===========================================================================
elif page.startswith("D."):
    st.subheader("D. Data Mining Applications")
    st.caption("Execute and inspect all six core data mining models on the real Flipkart dataset.")

    dm_tabs = st.tabs([
        "1. RFM Clustering",
        "2. Market Basket (Apriori)",
        "3. Classification",
        "4. Sales Forecasting",
        "5. Review Analysis",
        "6. Anomaly Detection",
    ])

    # 1. RFM Clustering
    with dm_tabs[0]:
        st.markdown("**RFM Customer Segmentation (K-Means)** groups unique customers by Recency, Frequency, and Monetary spend.")
        k_val = st.slider("Number of Clusters (k)", 2, 6, 4, key="dm_k")
        if st.button("Run Analysis: K-Means RFM", key="btn_dm_km", type="primary"):
            st.session_state["dm_km_res"] = tech.run_kmeans_rfm(get_rfm_df(), k=k_val)

        if "dm_km_res" in st.session_state:
            km = st.session_state["dm_km_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Unique Customers Segmented", f"{len(km['clustered_rfm']):,}")
            m2.metric("Silhouette Score", f"{km['silhouette_score']:.4f}")
            m3.metric("Inertia (SSE)", f"{km['inertia']:,.0f}")

            sample_pts = km["clustered_rfm"].sample(min(3000, len(km["clustered_rfm"])), random_state=42)
            fig_km = px.scatter(
                sample_pts,
                x="recency",
                y="monetary",
                color="segment_name",
                title="Customer Segments: Recency vs. Monetary Value (Sample of 3,000)",
                labels={"recency": "Recency (Days)", "monetary": "Total Spend (₹)"},
                color_discrete_sequence=BLUE_PALETTE,
            )
            fig_km.update_layout(**PLOTLY_LAYOUT, height=360)
            st.plotly_chart(fig_km, width="stretch")
            st.dataframe(km["summary"], width="stretch", hide_index=True)
            st.info("**Interpretation:** Champions show recent purchases and the highest average monetary value, whereas At-Risk / Hibernating customers have high recency days and lower order frequency.")

    # 2. Apriori
    with dm_tabs[1]:
        st.markdown("**Market Basket Analysis (MLxtend Apriori)** discovers product categories co-purchased in multi-category Flipkart orders.")
        a1, a2 = st.columns(2)
        min_sup = a1.slider("Minimum Support", 0.002, 0.03, 0.005, step=0.001, format="%.3f", key="dm_sup")
        min_conf = a2.slider("Minimum Confidence", 0.05, 0.60, 0.10, step=0.05, key="dm_conf")
        if st.button("Run Analysis: Apriori Rules", key="btn_dm_ap", type="primary"):
            st.session_state["dm_ap_res"] = tech.run_apriori(tx_df, min_support=min_sup, min_confidence=min_conf, max_len=2)

        if "dm_ap_res" in st.session_state:
            ap = st.session_state["dm_ap_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Orders", f"{ap['total_baskets']:,}")
            m2.metric("Multi-Category Baskets", f"{ap['multi_category_baskets']:,}")
            m3.metric("Discovered Rules", f"{len(ap['rules']):,}")
            if ap["rules"].empty:
                st.warning("No rules found at the selected thresholds. Try lowering Minimum Support or Confidence.")
            else:
                top_rules = ap["rules"].head(15).copy()
                top_rules["rule"] = top_rules["antecedent"] + " → " + top_rules["consequent"]
                fig_ap = px.bar(
                    top_rules.head(10).sort_values("lift"),
                    x="lift",
                    y="rule",
                    orientation="h",
                    title="Top 10 Association Rules by Lift",
                )
                fig_ap.update_traces(marker_color=ROYAL_BLUE)
                fig_ap.update_layout(**PLOTLY_LAYOUT, height=340)
                st.plotly_chart(fig_ap, width="stretch")
                st.dataframe(ap["rules"].head(25), width="stretch", hide_index=True)
                st.info("**Interpretation:** Rules with Lift > 1.0 indicate categories bought together significantly more often than by chance, ideal for cross-sell bundles.")

    # 3. Classification
    with dm_tabs[2]:
        st.markdown("**High-Value Order Classification** predicts top-25% revenue orders using freight, installment, weight, photo count, and delivery features.")
        c1, c2 = st.columns(2)
        clf_model = c1.selectbox("Classifier", ["Decision Tree", "Gaussian Naive Bayes", "K-Nearest Neighbors"], key="dm_clf_model")
        test_split = c2.slider("Test Split", 0.15, 0.35, 0.20, step=0.05, key="dm_clf_split")
        if st.button("Run Analysis: Train & Evaluate", key="btn_dm_clf", type="primary"):
            st.session_state["dm_clf_res"] = tech.run_classification(tx_df, model_type=clf_model, test_size=test_split)

        if "dm_clf_res" in st.session_state:
            clf = st.session_state["dm_clf_res"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Accuracy", f"{clf['accuracy']:.2%}")
            k2.metric("Precision", f"{clf['precision']:.2%}")
            k3.metric("Recall", f"{clf['recall']:.2%}")
            k4.metric("F1 Score", f"{clf['f1_score']:.2%}")

            cm = clf["confusion_matrix"]
            z_mat = [[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]]
            fig_cm = go.Figure(data=go.Heatmap(
                z=z_mat,
                x=["Predicted Standard (0)", "Predicted High-Value (1)"],
                y=["Actual Standard (0)", "Actual High-Value (1)"],
                text=z_mat,
                texttemplate="%{text}",
                colorscale="Blues",
            ))
            fig_cm.update_layout(**PLOTLY_LAYOUT, title=f"Confusion Matrix ({clf['model_type']})", height=320)

            col_l, col_r = st.columns(2)
            with col_l:
                st.plotly_chart(fig_cm, width="stretch")
            with col_r:
                if not clf["feature_importances"].empty:
                    fig_imp = px.bar(
                        clf["feature_importances"].sort_values("importance"),
                        x="importance",
                        y="feature",
                        orientation="h",
                        title="Decision Tree Feature Importances",
                    )
                    fig_imp.update_traces(marker_color=ROYAL_BLUE)
                    fig_imp.update_layout(**PLOTLY_LAYOUT, height=320)
                    st.plotly_chart(fig_imp, width="stretch")
                else:
                    st.dataframe(pd.DataFrame([cm]), width="stretch", hide_index=True)
            st.info(f"**Interpretation:** Evaluated on {clf['test_samples']:,} held-out orders (High-Value threshold: ₹{clf['amount_threshold']:,.2f}).")

    # 4. Sales Forecasting
    with dm_tabs[3]:
        st.markdown("**Monthly Sales Forecasting** projects future BRL revenue using Linear Trend, Moving Average, and Exponential Smoothing.")
        f1, f2, f3 = st.columns(3)
        horizon = f1.slider("Horizon (Months)", 1, 6, 4, key="dm_fc_h")
        ma_win = f2.slider("Moving Avg Window", 2, 6, 3, key="dm_fc_ma")
        alpha = f3.slider("Smoothing Alpha", 0.1, 0.9, 0.4, step=0.1, key="dm_fc_alpha")
        if st.button("Run Analysis: Forecast Revenue", key="btn_dm_fc", type="primary"):
            st.session_state["dm_fc_res"] = tech.forecast_monthly_sales(monthly_df, horizon=horizon, ma_window=ma_win, alpha=alpha)

        if "dm_fc_res" in st.session_state:
            fc = st.session_state["dm_fc_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Monthly Trend Slope", f"₹{fc['slope_per_month']:,.0f}/mo")
            m2.metric("Linear Trend RMSE", f"₹{fc['rmse_trend']:,.0f}")
            m3.metric("Exp. Smoothing RMSE", f"₹{fc['rmse_ses']:,.0f}")

            hist = fc["historical"][["year_month", "total_revenue", "linear_trend", "exp_smoothing"]].melt(
                id_vars="year_month", var_name="Series", value_name="Revenue"
            )
            fig_fc = px.line(hist, x="year_month", y="Revenue", color="Series", markers=True, title="Historical Revenue & Fitted Trend")
            fig_fc.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig_fc, width="stretch")
            st.dataframe(fc["forecast"], width="stretch", hide_index=True)
            st.info("**Interpretation:** Positive monthly slope reflects Flipkart's marketplace growth across 2017–2018.")

    # 5. Review Analysis
    with dm_tabs[4]:
        st.markdown("**Customer Review Analysis** evaluates real Olist 1–5 star ratings, VADER sentiment polarity, and TF-IDF terms.")
        if st.button("Run Analysis: Analyze Reviews", key="btn_dm_nlp", type="primary"):
            st.session_state["dm_nlp_res"] = tech.analyze_reviews(reviews_df)

        if "dm_nlp_res" in st.session_state:
            nlp = st.session_state["dm_nlp_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Reviews", f"{nlp['total_reviews']:,}")
            m2.metric("Reviews with Text", f"{nlp['commented_reviews']:,}")
            m3.metric("Average Rating", f"{nlp['avg_rating']:.2f} / 5.0")

            fig_sc = px.bar(nlp["score_distribution"], x="review_score", y="count", title="Flipkart Review Score Distribution (1–5 Stars)")
            fig_sc.update_traces(marker_color=ROYAL_BLUE)
            fig_sc.update_layout(**PLOTLY_LAYOUT, height=300)
            st.plotly_chart(fig_sc, width="stretch")

            t1, t2 = st.columns(2)
            with t1:
                st.caption("Top Positive Review Terms (TF-IDF)")
                st.dataframe(nlp["top_positive_terms"], width="stretch", hide_index=True)
            with t2:
                st.caption("Top Negative Review Terms (TF-IDF)")
                st.dataframe(nlp["top_negative_terms"], width="stretch", hide_index=True)
            st.dataframe(nlp["vader_sample"], width="stretch", hide_index=True)
            st.info("**Interpretation:** Majority of Flipkart orders receive 4–5 star ratings; negative comments strongly correlate with delivery delays and wrong/damaged items.")

    # 6. Anomaly Detection
    with dm_tabs[5]:
        st.markdown("**Transaction Anomaly Detection** flags extreme price, freight, and total order values using Z-Score thresholds.")
        z_th = st.slider("Z-Score Threshold", 2.0, 5.0, 3.0, step=0.25, key="dm_z")
        if st.button("Run Analysis: Detect Anomalies", key="btn_dm_anom", type="primary"):
            st.session_state["dm_anom_res"] = tech.detect_transaction_anomalies(tx_df, z_threshold=z_th)

        if "dm_anom_res" in st.session_state:
            anom = st.session_state["dm_anom_res"]
            m1, m2 = st.columns(2)
            m1.metric("Flagged Anomalies", f"{anom['anomaly_count']:,}")
            m2.metric("Anomaly Rate", f"{anom['anomaly_rate_pct']:.2f}%")

            sample_anom = anom["all_transactions"].sample(min(3000, len(anom["all_transactions"])), random_state=42)
            fig_anom = px.scatter(
                sample_anom,
                x="price",
                y="freight_value",
                color="is_anomaly",
                title="Price vs. Freight Value (Anomalies Highlighted, Sample of 3,000)",
                color_discrete_map={False: "#93C5FD", True: "#DC2626"},
            )
            fig_anom.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig_anom, width="stretch")
            st.dataframe(
                anom["anomalies"][["order_id", "category", "customer_state", "price", "freight_value", "total_amount", "max_z_score"]].head(25),
                width="stretch",
                hide_index=True,
            )
            st.info("**Interpretation:** Flagged outliers represent high-ticket luxury items, heavy-freight bulk shipments, or potential pricing anomalies.")


# ===========================================================================
# E. TOOLS DEMONSTRATION
# ===========================================================================
else:
    st.subheader("E. Tools Demonstration")
    st.caption("Beginner-friendly walkthrough of Pandas, SQLite, Scikit-learn, MLxtend, VADER, and Plotly on the real Flipkart dataset.")

    tool_tabs = st.tabs(["1. Pandas", "2. SQLite", "3. Scikit-learn", "4. MLxtend", "5. VADER", "6. Plotly"])

    with tool_tabs[0]:
        st.write("**Pandas** loads, audits, cleans, and aggregates Flipkart tables.")
        pd_q = st.radio("Select Pandas Demo", ["Q1: Clean Missing & Duplicates", "Q2: Top 5 States by Orders", "Q3: Top 5 Categories by Revenue"], horizontal=True, key="td_pd_q")
        st.dataframe(tx_df[["order_id", "customer_state", "category", "price", "freight_value", "total_amount"]].head(5), width="stretch", hide_index=True)
        if st.button("Run Demo", key="td_pd_btn", type="primary"):
            if pd_q.startswith("Q1"):
                st.success(f"Cleaned {len(tx_df):,} active transaction rows; separated {len(cancelled_df):,} cancelled orders.")
                st.dataframe(tech.get_missing_value_audit(tx_df).head(6), width="stretch", hide_index=True)
            elif pd_q.startswith("Q2"):
                st.dataframe(tx_df.groupby("customer_state", as_index=False)["order_id"].nunique().sort_values("order_id", ascending=False).head(5), width="stretch", hide_index=True)
            else:
                st.dataframe(tx_df.groupby("category", as_index=False)["total_amount"].sum().sort_values("total_amount", ascending=False).head(5).round(2), width="stretch", hide_index=True)

    with tool_tabs[1]:
        st.write("**SQLite** executes SQL queries directly against `data/processed/olist.db`.")
        sql_presets = {
            "Q1: Revenue by Payment Method": "SELECT payment_method, COUNT(DISTINCT order_id) AS orders, ROUND(SUM(total_amount), 2) AS revenue FROM transactions GROUP BY payment_method ORDER BY revenue DESC;",
            "Q2: Top 5 Indian States": "SELECT customer_state, COUNT(DISTINCT order_id) AS orders, ROUND(SUM(total_amount), 2) AS revenue FROM transactions GROUP BY customer_state ORDER BY revenue DESC LIMIT 5;",
            "Q3: Cancelled Order Statuses": "SELECT order_status, COUNT(*) AS count FROM cancelled_orders GROUP BY order_status;",
        }
        sql_c = st.radio("Select SQL Query", list(sql_presets.keys()), horizontal=True, key="td_sql_q")
        sql_input = st.text_area("SQL Query (Read-Only SELECT)", sql_presets[sql_c], height=90, key="td_sql_txt")
        if st.button("Run Demo", key="td_sql_btn", type="primary"):
            st.dataframe(tech.run_sql_query(DB_PATH, sql_input), width="stretch", hide_index=True)

    with tool_tabs[2]:
        st.write("**Scikit-learn** trains KMeans clustering and Decision Tree classification on real Flipkart records.")
        sk_q = st.radio("Select Scikit-learn Demo", ["Q1: Decision Tree Classification", "Q2: K-Means RFM Clustering"], horizontal=True, key="td_sk_q")
        if st.button("Run Demo", key="td_sk_btn", type="primary"):
            if sk_q.startswith("Q1"):
                res = tech.run_classification(tx_df, model_type="Decision Tree", sample_limit=10000)
                st.metric("Test Accuracy", f"{res['accuracy']:.2%}")
                st.dataframe(res["feature_importances"], width="stretch", hide_index=True)
            else:
                res = tech.run_kmeans_rfm(get_rfm_df(), k=4)
                st.metric("Silhouette Score", f"{res['silhouette_score']:.4f}")
                st.dataframe(res["summary"], width="stretch", hide_index=True)

    with tool_tabs[3]:
        st.write("**MLxtend** mines co-purchased category rules with Support, Confidence, and Lift.")
        if st.button("Run Demo: Apriori", key="td_ap_btn", type="primary"):
            ap = tech.run_apriori(tx_df, min_support=0.005, min_confidence=0.10, max_len=2)
            st.dataframe(ap["rules"].head(10), width="stretch", hide_index=True)

    with tool_tabs[4]:
        st.write("**VADER** scores review text polarity into Positive, Neutral, or Negative sentiment.")
        rev_in = st.text_input("Enter review text:", "Great product quality and super fast delivery!", key="td_vader_in")
        if st.button("Run Demo: Score Sentiment", key="td_vader_btn", type="primary"):
            sc = tech.score_single_review(rev_in)
            st.success(f"Sentiment: **{sc['predicted_sentiment']}** (Compound: `{sc['compound']}`)")

    with tool_tabs[5]:
        st.write("**Plotly** renders interactive Line, Bar, and Donut charts on Flipkart sales data.")
        pl_type = st.radio("Chart Type", ["Line", "Bar", "Donut"], horizontal=True, key="td_pl_type")
        if st.button("Run Demo: Render Chart", key="td_pl_btn", type="primary"):
            cat_top = tx_df.groupby("category", as_index=False)["total_amount"].sum().sort_values("total_amount", ascending=False).head(8)
            if pl_type == "Line":
                fig = px.line(monthly_df, x="year_month", y="total_revenue", markers=True, title="Flipkart Monthly Revenue")
            elif pl_type == "Bar":
                fig = px.bar(cat_top, x="category", y="total_amount", title="Top 8 Categories by Revenue")
            else:
                fig = px.pie(cat_top, names="category", values="total_amount", hole=0.45, title="Top 8 Categories Revenue Share")
            fig.update_layout(**PLOTLY_LAYOUT, height=340)
            st.plotly_chart(fig, width="stretch")
