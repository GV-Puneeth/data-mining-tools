"""Flipkart-Inspired E-Commerce Data Mining & Analytics Platform — SaaS Streamlit Dashboard."""

from __future__ import annotations

import math
import os
import time

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import techniques as tech
import ui_theme as ui
from data import loader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
LOGO_PATH = os.path.join(BASE_DIR, "assets", "logo.png")
DB_PATH = loader.DB_PATH

st.set_page_config(
    page_title="Flipkart-Inspired E-Commerce Analytics (INR)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Persistent Dark / Light Theme State (Dark SaaS foundation by default)
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Dark"

is_dark = st.session_state["theme_mode"] == "Dark"
ui.inject_theme_css(is_dark)

ROYAL_BLUE = "#3B82F6" if is_dark else "#2563EB"
NAVY_BLUE = "#60A5FA" if is_dark else "#0F172A"
PALETTE = ui.get_palette(is_dark)


def _pl(height: int = 340, title: str | None = None) -> dict:
    return ui.get_plotly_layout(is_dark=is_dark, height=height, title=title)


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


@st.cache_data
def get_model_cmp() -> pd.DataFrame:
    tx = get_clean_data()["transactions_clean"]
    rows = []
    for m in ["Decision Tree", "Gaussian Naive Bayes", "K-Nearest Neighbors"]:
        r = tech.run_classification(tx, model_type=m, sample_limit=10000)
        rows.append({
            "model": m,
            "accuracy": r["accuracy"],
            "precision": r["precision"],
            "recall": r["recall"],
            "f1_score": r["f1_score"],
        })
    return pd.DataFrame(rows)


@st.cache_data
def get_nlp_eval() -> dict:
    return tech.analyze_reviews(get_processed_data()["reviews"], max_rows=8000)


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
NAV_PAGES = [
    "🏠 Project Overview",
    "🗂️ Data Explorer",
    "🧹 Data Preprocessing",
    "🧠 Data Mining Applications",
    "🛠️ Tools Demonstration",
]

with st.sidebar:
    if os.path.exists(LOGO_PATH):
        st.image(LOGO_PATH, width=52)
    st.markdown(
        """
        <div class="sidebar-brand">
            <h3>Flipkart-Inspired BI</h3>
            <p>E-Commerce Data Mining Platform</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio("Navigation", NAV_PAGES, key="nav_page")

    st.divider()
    st.markdown("**Appearance**")
    st.session_state.setdefault("sidebar_theme_radio", st.session_state["theme_mode"])

    def _on_sidebar_theme() -> None:
        st.session_state["theme_mode"] = st.session_state["sidebar_theme_radio"]

    st.radio(
        "Theme",
        ["Light", "Dark"],
        horizontal=True,
        key="sidebar_theme_radio",
        on_change=_on_sidebar_theme,
    )

    st.divider()
    st.markdown("**Warehouse Summary**")
    st.write(f"Active Orders: `{tx_df['order_id'].nunique():,}`")
    st.write(f"Cancelled Orders: `{len(cancelled_df):,}`")
    st.write(f"Unique Customers: `{customers_df['customer_unique_id'].nunique():,}`")
    st.write(f"Catalog Products: `{len(products_df):,}`")
    st.write(f"Customer Reviews: `{len(reviews_df):,}`")

    st.divider()
    st.caption(f"FX Rate: `1 BRL = ₹{loader.BRL_TO_INR_RATE:.2f} INR`\nDate: `{loader.CONVERSION_DATE}`")

# ---------------------------------------------------------------------------
# Top Utility Bar (Theme Toggle + Refresh)
# ---------------------------------------------------------------------------
util_l, util_m, util_r = st.columns([5.2, 1.0, 1.0])
with util_m:
    def _toggle_theme() -> None:
        nxt = "Dark" if st.session_state["theme_mode"] == "Light" else "Light"
        st.session_state["theme_mode"] = nxt
        st.session_state["sidebar_theme_radio"] = nxt

    st.button("🌙 Dark" if not is_dark else "☀️ Light", key="top_theme_btn", width="stretch", on_click=_toggle_theme)
with util_r:
    if st.button("↻ Refresh", key="top_refresh_btn", width="stretch"):
        st.cache_data.clear()
        st.toast("Cache cleared and data refreshed.")
        st.rerun()


# ===========================================================================
# PAGE A – PROJECT OVERVIEW
# ===========================================================================
if page == NAV_PAGES[0]:
    ui.render_header(
        "Executive Analytics Overview",
        "Real-time KPIs, revenue trends, category performance, payment mix, and regional sales",
        "Project Overview",
        loader.BRL_TO_INR_RATE,
        loader.CONVERSION_DATE,
    )

    f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
    states = ["All States"] + sorted(tx_df["customer_state"].dropna().unique().tolist())
    sel_state = f1.selectbox("Indian State (Simulated Mapping)", states, key="ov_state")
    cats = ["All Categories"] + sorted(tx_df["category"].dropna().unique().tolist())
    sel_cat = f2.selectbox("Product Category", cats, key="ov_cat")
    min_d = tx_df["order_purchase_timestamp"].min().date()
    max_d = tx_df["order_purchase_timestamp"].max().date()
    date_range = f3.date_input("Purchase Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="ov_dates")

    ov_tx = tx_df
    if sel_state != "All States":
        ov_tx = ov_tx[ov_tx["customer_state"] == sel_state]
    if sel_cat != "All Categories":
        ov_tx = ov_tx[ov_tx["category"] == sel_cat]
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + pd.Timedelta(days=1)
        ov_tx = ov_tx[(ov_tx["order_purchase_timestamp"] >= start_d) & (ov_tx["order_purchase_timestamp"] < end_d)]

    if ov_tx.empty:
        st.warning("No transactions match the selected filters. Adjust State, Category, or Date Range.")
    else:
        total_orders = int(ov_tx["order_id"].nunique())
        total_rev = float(ov_tx["total_amount_inr"].sum())
        total_custs = int(ov_tx["customer_unique_id"].nunique())
        total_prods = int(ov_tx["product_id"].nunique())
        total_items = int(len(ov_tx))
        aov = total_rev / max(total_orders, 1)

        k1, k2, k3 = st.columns(3)
        k1.metric("💰 Total Revenue", ui.format_inr(total_rev, 0))
        k2.metric("🧾 Total Orders", f"{total_orders:,}")
        k3.metric("👥 Total Customers", f"{total_custs:,}")

        k4, k5, k6 = st.columns(3)
        k4.metric("📦 Total Products Sold", f"{total_prods:,}")
        k5.metric("🏷️ Avg Order Value", ui.format_inr(aov, 2))
        k6.metric("🛒 Total Order Items", f"{total_items:,}")

        c1, c2 = st.columns([1.4, 1])
        with c1:
            rev_trend = ov_tx.groupby("year_month", as_index=False)["total_amount_inr"].sum().sort_values("year_month")
            fig_rev = px.line(rev_trend, x="year_month", y="total_amount_inr", markers=True, labels={"year_month": "Month", "total_amount_inr": "Revenue (₹)"})
            fig_rev.update_traces(line_color=ROYAL_BLUE, line_width=2.5)
            fig_rev.update_layout(**_pl(330, "Monthly Revenue Trend (INR)"))
            st.plotly_chart(fig_rev, width="stretch")

        with c2:
            pay_dist = ov_tx.groupby("payment_method", as_index=False)["order_id"].nunique().rename(columns={"order_id": "orders"})
            pay_total = max(int(pay_dist["orders"].sum()), 1)
            pay_labels = [f"{v / pay_total * 100:.1f}%" if v / pay_total >= 0.04 else "" for v in pay_dist["orders"]]
            fig_pay = px.pie(pay_dist, names="payment_method", values="orders", hole=0.55, color_discrete_sequence=PALETTE)
            fig_pay.update_traces(
                text=pay_labels,
                textinfo="text",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>Orders: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            fig_pay.update_layout(**_pl(330, "Payment Distribution"))
            st.plotly_chart(fig_pay, width="stretch")

        c3, c4 = st.columns(2)
        with c3:
            cat_rev = ov_tx.groupby("category", as_index=False)["total_amount_inr"].sum().sort_values("total_amount_inr", ascending=False).head(10)
            fig_cat = px.bar(cat_rev, x="category", y="total_amount_inr", labels={"category": "Category", "total_amount_inr": "Revenue (₹)"})
            fig_cat.update_traces(marker_color=ROYAL_BLUE)
            fig_cat.update_layout(**_pl(340, "Top 10 Categories by Revenue (INR)"))
            st.plotly_chart(fig_cat, width="stretch")

        with c4:
            status_df = get_orders_status_df()
            stat_total = max(int(status_df["orders"].sum()), 1)
            stat_labels = [f"{v / stat_total * 100:.1f}%" if v / stat_total >= 0.04 else "" for v in status_df["orders"]]
            fig_stat = px.pie(status_df, names="order_status", values="orders", hole=0.52, color_discrete_sequence=PALETTE)
            fig_stat.update_traces(
                text=stat_labels,
                textinfo="text",
                textposition="inside",
                hovertemplate="<b>%{label}</b><br>Orders: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
            fig_stat.update_layout(**_pl(340, "Order Status Distribution (All 99,441 Orders)"))
            st.plotly_chart(fig_stat, width="stretch")

        c5, c6 = st.columns(2)
        with c5:
            top_prods = (
                ov_tx.groupby(["product_id", "category"], as_index=False)
                .agg(units_sold=("order_item_id", "count"), revenue_inr=("total_amount_inr", "sum"))
                .sort_values("revenue_inr", ascending=False)
                .head(10)
            )
            fig_tp = px.bar(top_prods.sort_values("revenue_inr"), x="revenue_inr", y="product_id", orientation="h", labels={"revenue_inr": "Revenue (₹)", "product_id": "Product ID"})
            fig_tp.update_traces(marker_color=ROYAL_BLUE)
            fig_tp.update_layout(**_pl(340, "Top 10 Products by Revenue (INR)"))
            st.plotly_chart(fig_tp, width="stretch")

        with c6:
            st_sales = ov_tx.groupby("customer_state", as_index=False)["total_amount_inr"].sum().sort_values("total_amount_inr", ascending=False).head(12)
            fig_st = px.bar(st_sales, x="customer_state", y="total_amount_inr", labels={"customer_state": "Indian State (Simulated)", "total_amount_inr": "Revenue (₹)"})
            fig_st.update_traces(marker_color=NAVY_BLUE)
            fig_st.update_layout(**_pl(340, "State-wise Sales (INR, Simulated Mapping)"))
            st.plotly_chart(fig_st, width="stretch")

        st.markdown("#### Top-Performing Products Table")
        top_prods["formatted_revenue"] = top_prods["revenue_inr"].apply(lambda v: ui.format_inr(v, 2))
        st.dataframe(top_prods[["product_id", "category", "units_sold", "formatted_revenue"]].rename(columns={"formatted_revenue": "revenue_inr"}), width="stretch", hide_index=True)
        st.download_button("Download Top Products CSV (INR)", top_prods[["product_id", "category", "units_sold", "revenue_inr"]].to_csv(index=False).encode("utf-8"), "top_products_inr.csv", "text/csv")

    with st.expander("Dataset Attribution, Currency Conversion & Data Dictionary"):
        st.write(
            f"**Dataset:** {loader.DATASET_ATTRIBUTION['name']}  \n"
            f"**Original Source:** {loader.DATASET_ATTRIBUTION['source']}  \n"
            f"**URL:** {loader.DATASET_ATTRIBUTION['url']}  \n"
            f"**Currency Disclosure:** {loader.DATASET_ATTRIBUTION['currency_note']}  \n"
            f"**Geography Disclosure:** {loader.DATASET_ATTRIBUTION['geo_note']}"
        )
        st.dataframe(pd.DataFrame(loader.DATA_DICTIONARY), width="stretch", hide_index=True)


# ===========================================================================
# PAGE B – DATA EXPLORER
# ===========================================================================
elif page == NAV_PAGES[1]:
    ui.render_header(
        "Data Explorer",
        "Inspect, search, filter, sort, select columns, paginate, and export all warehouse datasets",
        "Data Explorer",
        loader.BRL_TO_INR_RATE,
        loader.CONVERSION_DATE,
    )

    dataset_options = {
        "Processed: Transactions (INR)": ("processed", "transactions"),
        "Processed: Monthly Sales (INR)": ("processed", "monthly_sales"),
        "Processed: Cancelled & Unavailable Orders": ("processed", "cancelled_orders"),
        "Processed: Customer Reviews": ("processed", "reviews"),
        **{f"Raw Source: {fname}": ("raw", fname) for fname in sorted(loader.EXPECTED_SCHEMAS.keys())},
    }
    chosen_label = st.selectbox("Select Dataset", list(dataset_options.keys()), key="exp_ds")
    kind, ref = dataset_options[chosen_label]
    exp_df = (tx_df if ref == "transactions" else data[ref]) if kind == "processed" else get_raw_file_df(ref)

    d1, d2, d3 = st.columns(3)
    d1.metric("Total Rows", f"{len(exp_df):,}")
    d2.metric("Total Columns", f"{exp_df.shape[1]}")
    d3.metric("Missing Cells", f"{int(exp_df.isna().sum().sum()):,}")

    # Default INR-friendly columns for processed transactions
    default_cols = exp_df.columns.tolist()
    if kind == "processed" and ref == "transactions":
        default_cols = [c for c in [
            "order_id", "order_date", "order_status", "customer_state", "category",
            "payment_method", "payment_installments", "price_inr", "freight_value_inr",
            "total_amount_inr", "delivery_days",
        ] if c in exp_df.columns]

    fc1, fc2, fc3, fc4 = st.columns(4)
    search_term = fc1.text_input("Search text columns", "", key="exp_search")

    filtered_df = exp_df
    if "category" in filtered_df.columns:
        sel_cat = fc2.selectbox("Category", ["All"] + sorted(filtered_df["category"].dropna().unique().tolist()), key="exp_cat")
        if sel_cat != "All":
            filtered_df = filtered_df[filtered_df["category"] == sel_cat]
    elif "order_status" in filtered_df.columns:
        sel_st = fc2.selectbox("Status", ["All"] + sorted(filtered_df["order_status"].dropna().unique().tolist()), key="exp_status")
        if sel_st != "All":
            filtered_df = filtered_df[filtered_df["order_status"] == sel_st]
    else:
        fc2.caption("No category/status column")

    if "customer_state" in filtered_df.columns:
        sel_loc = fc3.selectbox("Indian State (Simulated)", ["All"] + sorted(filtered_df["customer_state"].dropna().unique().tolist()), key="exp_state")
        if sel_loc != "All":
            filtered_df = filtered_df[filtered_df["customer_state"] == sel_loc]
    elif "order_purchase_timestamp" in filtered_df.columns:
        ts = pd.to_datetime(filtered_df["order_purchase_timestamp"], errors="coerce").dropna()
        if not ts.empty:
            dr = fc3.date_input("Date Filter", value=(ts.min().date(), ts.max().date()), key="exp_date")
            if isinstance(dr, tuple) and len(dr) == 2:
                ts_col = pd.to_datetime(filtered_df["order_purchase_timestamp"], errors="coerce")
                filtered_df = filtered_df[(ts_col >= pd.Timestamp(dr[0])) & (ts_col <= pd.Timestamp(dr[1]) + pd.Timedelta(days=1))]

    sort_col = fc4.selectbox("Sort By", filtered_df.columns.tolist(), key="exp_sort_col")
    sort_asc = fc4.checkbox("Ascending", value=False, key="exp_sort_asc")

    selected_cols = st.multiselect("Visible Columns", exp_df.columns.tolist(), default=default_cols, key=f"exp_cols_{ref}")
    if not selected_cols:
        selected_cols = default_cols

    if search_term.strip():
        str_cols = filtered_df.select_dtypes(include=["object", "string"]).columns
        if len(str_cols) > 0:
            mask = filtered_df[str_cols].astype(str).apply(lambda col: col.str.contains(search_term, case=False, na=False)).any(axis=1)
            filtered_df = filtered_df[mask]

    if filtered_df.empty:
        st.warning("No matching records found for the current filters.")
    else:
        filtered_df = filtered_df.sort_values(sort_col, ascending=sort_asc, kind="mergesort")
        p1, p2 = st.columns([1, 1])
        page_size = p1.selectbox("Rows per Page", [25, 50, 100, 250], index=1, key="exp_page_size")
        total_pages = max(1, math.ceil(len(filtered_df) / page_size))
        page_num = p2.number_input("Page", min_value=1, max_value=total_pages, value=1, step=1, key="exp_page_num")
        start_idx = (page_num - 1) * page_size
        end_idx = start_idx + page_size

        st.caption(f"Showing rows **{start_idx + 1:,}–{min(end_idx, len(filtered_df)):,}** of **{len(filtered_df):,}** (Page {page_num}/{total_pages}).")
        st.dataframe(filtered_df[selected_cols].iloc[start_idx:end_idx], width="stretch", hide_index=True)

        csv_bytes = filtered_df[selected_cols].head(10000).to_csv(index=False).encode("utf-8")
        st.download_button("Download Filtered CSV (up to 10,000 rows)", data=csv_bytes, file_name=f"{ref}_filtered_inr.csv", mime="text/csv", type="primary")


# ===========================================================================
# PAGE C – DATA PREPROCESSING LABORATORY
# ===========================================================================
elif page == NAV_PAGES[2]:
    ui.render_header(
        "Data Preprocessing Laboratory",
        "Interactive execution, before/after comparison, and visualization of all 7 preprocessing techniques plus quality audit",
        "Data Preprocessing",
        loader.BRL_TO_INR_RATE,
        loader.CONVERSION_DATE,
    )

    prep_tabs = st.tabs([
        "1. Missing & Duplicates",
        "2. Aggregation",
        "3. Sampling",
        "4. PCA Reduction",
        "5. Feature Selection",
        "6. Feature Creation",
        "7. Discretization & Binarization",
        "8. Attribute Transformation",
    ])

    with prep_tabs[0]:
        ui.render_tool_card("🧹", "Missing-Value Analysis & Duplicate Removal", "Audit null counts per column and remove duplicate transaction rows.")
        if st.button("Run Preprocessing Audit", key="btn_prep_audit", type="primary"):
            st.session_state["prep_audit_res"] = True
        if st.session_state.get("prep_audit_res", True):
            c1, c2 = st.columns(2)
            with c1:
                audit_df = tech.get_missing_value_audit(data["transactions"])
                st.dataframe(audit_df, width="stretch", hide_index=True)
            with c2:
                cmp_df = pd.DataFrame([
                    {"Check": "Transactions Null Cells", "Before": clean_bundle["missing_before"]["transactions_nulls"], "After": clean_bundle["missing_after"]["transactions_nulls"]},
                    {"Check": "Duplicate Rows", "Before": clean_bundle["missing_before"]["duplicate_rows"], "After": clean_bundle["missing_after"]["duplicate_rows"]},
                    {"Check": "Customer Null Cells", "Before": clean_bundle["missing_before"]["customers_nulls"], "After": clean_bundle["missing_after"]["customers_nulls"]},
                ])
                st.dataframe(cmp_df, width="stretch", hide_index=True)
                miss_only = audit_df[audit_df["missing_count"] > 0]
                if not miss_only.empty:
                    fig_null = px.bar(miss_only, x="column", y="missing_count")
                    fig_null.update_traces(marker_color=ROYAL_BLUE)
                    fig_null.update_layout(**_pl(260, "Columns with Missing Values"))
                    st.plotly_chart(fig_null, width="stretch")

    with prep_tabs[1]:
        ui.render_tool_card("📊", "Data Aggregation", "Summarize transaction line items in INR across state, category, payment method, or month.")
        agg_dim = st.selectbox("Group By Dimension", ["customer_state", "category", "payment_method", "year_month"], key="prep_agg_dim")
        if st.button("Run Aggregation", key="btn_prep_agg", type="primary"):
            agg_out = (
                tx_df.groupby(agg_dim, as_index=False)
                .agg(orders=("order_id", "nunique"), items=("order_item_id", "count"), revenue_inr=("total_amount_inr", "sum"))
                .sort_values("revenue_inr", ascending=False)
                .head(15)
            )
            agg_out["revenue_inr"] = agg_out["revenue_inr"].round(2)
            st.session_state["prep_agg_res"] = (agg_dim, agg_out)
        if "prep_agg_res" in st.session_state:
            dim_name, agg_out = st.session_state["prep_agg_res"]
            fig_agg = px.bar(agg_out, x=dim_name, y="revenue_inr", labels={"revenue_inr": "Revenue (₹)"})
            fig_agg.update_traces(marker_color=ROYAL_BLUE)
            fig_agg.update_layout(**_pl(300, f"Top {dim_name} by Revenue (INR)"))
            st.plotly_chart(fig_agg, width="stretch")
            st.dataframe(agg_out, width="stretch", hide_index=True)

    with prep_tabs[2]:
        ui.render_tool_card("🎯", "Sampling", "Extract a representative subset using random or stratified sampling by Indian state.")
        samp_n = st.slider("Sample Size", 100, 2000, 300, step=100, key="prep_samp_n")
        strat = st.checkbox("Stratify by `customer_state`", value=True, key="prep_strat")
        if st.button("Run Sampling", key="btn_prep_samp", type="primary"):
            st.session_state["prep_samp_res"] = tech.sample_dataset(tx_df, n_rows=samp_n, stratify_col="customer_state" if strat else None)
        if "prep_samp_res" in st.session_state:
            sdf = st.session_state["prep_samp_res"]
            st.success(f"Sampled {len(sdf):,} rows from {len(tx_df):,} records across {sdf['customer_state'].nunique()} states.")
            dist = sdf["customer_state"].value_counts().head(10).reset_index()
            dist.columns = ["state", "count"]
            fig_s = px.bar(dist, x="state", y="count")
            fig_s.update_traces(marker_color=ROYAL_BLUE)
            fig_s.update_layout(**_pl(280, "Sampled State Distribution (Top 10)"))
            st.plotly_chart(fig_s, width="stretch")
            st.dataframe(sdf[["order_id", "customer_state", "category", "total_amount_inr"]].head(15), width="stretch", hide_index=True)

    with prep_tabs[3]:
        ui.render_tool_card("📐", "Dimensionality Reduction (PCA)", "Project 6 standardized numeric attributes (in INR) onto 2 principal components.")
        if st.button("Run PCA Reduction", key="btn_prep_pca", type="primary"):
            with st.spinner("Running PCA..."):
                pca_cols = ["price_inr", "freight_value_inr", "total_amount_inr", "payment_installments", "product_weight_g", "delivery_days"]
                st.session_state["prep_pca_res"] = tech.run_pca_reduction(tx_df, pca_cols, n_components=2)
        if "prep_pca_res" in st.session_state:
            pca_res = st.session_state["prep_pca_res"]
            c1, c2 = st.columns([1, 1.5])
            with c1:
                st.dataframe(pca_res["variance"], width="stretch", hide_index=True)
            with c2:
                fig_pca = px.scatter(pca_res["projection"].head(1500), x="PC1", y="PC2", opacity=0.6)
                fig_pca.update_traces(marker_color=ROYAL_BLUE)
                fig_pca.update_layout(**_pl(320, "2D PCA Projection (Sample)"))
                st.plotly_chart(fig_pca, width="stretch")

    with prep_tabs[4]:
        ui.render_tool_card("🔎", "Feature Subset Selection (SelectKBest)", "Rank candidate predictors of `total_amount_inr` using ANOVA F-scores.")
        k_feats = st.slider("Top k Features to Select", 2, 7, 4, key="prep_sel_k")
        if st.button("Run Feature Selection", key="btn_prep_fs", type="primary"):
            st.session_state["prep_fs_res"] = tech.select_feature_subset(tx_df, k=k_feats)
        if "prep_fs_res" in st.session_state:
            fs_df = st.session_state["prep_fs_res"]
            fig_fs = px.bar(fs_df.sort_values("f_score"), x="f_score", y="feature", color="selected", orientation="h")
            fig_fs.update_layout(**_pl(320, "Feature F-Scores vs. Order Amount (INR)"))
            st.plotly_chart(fig_fs, width="stretch")
            st.dataframe(fs_df, width="stretch", hide_index=True)

    with prep_tabs[5]:
        ui.render_tool_card("✨", "Feature Creation", "Engineer `freight_ratio`, `is_high_installment`, and `is_late_delivery` from raw attributes.")
        if st.button("Run Feature Creation", key="btn_prep_fc", type="primary"):
            st.session_state["prep_fc_res"] = tech.create_engineered_features(tx_df.head(2000))
        if "prep_fc_res" in st.session_state:
            fdf = st.session_state["prep_fc_res"]
            fig_fr = px.histogram(fdf[fdf["freight_ratio"] <= 2.0], x="freight_ratio", nbins=30)
            fig_fr.update_traces(marker_color=ROYAL_BLUE)
            fig_fr.update_layout(**_pl(280, "Distribution of Engineered `freight_ratio` (<= 2.0)"))
            st.plotly_chart(fig_fr, width="stretch")
            st.dataframe(fdf[["order_id", "price_inr", "freight_value_inr", "freight_ratio", "payment_installments", "is_high_installment", "is_late_delivery"]].head(15), width="stretch", hide_index=True)

    with prep_tabs[6]:
        ui.render_tool_card("📏", "Discretization & Binarization", "Convert continuous INR amounts or delivery days into discrete bins or binary 0/1 flags.")
        disc_col = st.selectbox("Column", ["total_amount_inr", "price_inr", "freight_value_inr", "delivery_days"], key="prep_disc_col")
        disc_bins = st.slider("Bins", 3, 6, 4, key="prep_disc_bins")
        disc_strat = st.radio("Strategy", ["quantile", "uniform"], horizontal=True, key="prep_disc_strat")
        if st.button("Run Discretization & Binarization", key="btn_prep_db", type="primary"):
            st.session_state["prep_db_res"] = (
                tech.discretize_feature(tx_df, column=disc_col, bins=disc_bins, strategy=disc_strat),
                tech.binarize_feature(tx_df, column=disc_col),
            )
        if "prep_db_res" in st.session_state:
            d_df, b_res = st.session_state["prep_db_res"]
            c1, c2 = st.columns(2)
            with c1:
                fig_d = px.bar(d_df, x="bucket", y="count")
                fig_d.update_traces(marker_color=ROYAL_BLUE)
                fig_d.update_layout(**_pl(280, f"Discretized `{disc_col}` ({disc_strat})"))
                st.plotly_chart(fig_d, width="stretch")
                st.dataframe(d_df, width="stretch", hide_index=True)
            with c2:
                st.metric("Binarizer Threshold (Median)", f"{b_res['threshold']:,.2f}")
                st.dataframe(b_res["summary"], width="stretch", hide_index=True)
                st.dataframe(b_res["sample"], width="stretch", hide_index=True)

    with prep_tabs[7]:
        ui.render_tool_card("⚙️", "Attribute Transformation", "Apply Standard Z-Score, Min-Max, or Log1p scaling on INR attributes and compare before/after statistics.")
        norm_method = st.radio("Transformation", ["standard", "minmax", "log1p"], horizontal=True, key="prep_norm_method")
        if st.button("Run Transformation", key="btn_prep_norm", type="primary"):
            st.session_state["prep_norm_res"] = tech.normalize_features(tx_df, ["price_inr", "freight_value_inr", "total_amount_inr"], method=norm_method)
        if "prep_norm_res" in st.session_state:
            nres = st.session_state["prep_norm_res"]
            c1, c2 = st.columns(2)
            with c1:
                st.caption("Before Transformation")
                st.dataframe(nres["before_stats"], width="stretch", hide_index=True)
            with c2:
                st.caption(f"After `{norm_method}` Transformation")
                st.dataframe(nres["after_stats"], width="stretch", hide_index=True)


# ===========================================================================
# PAGE D – DATA MINING APPLICATIONS
# ===========================================================================
elif page == NAV_PAGES[3]:
    ui.render_header(
        "Data Mining Applications",
        "Run and interpret all six core data mining algorithms on INR-converted transaction and review records",
        "Data Mining Applications",
        loader.BRL_TO_INR_RATE,
        loader.CONVERSION_DATE,
    )

    dm_tabs = st.tabs([
        "1. RFM Clustering",
        "2. Market Basket (Apriori)",
        "3. Classification",
        "4. Sales Forecasting",
        "5. Review Analysis",
        "6. Anomaly Detection",
    ])

    with dm_tabs[0]:
        ui.render_tool_card("🧩", "Customer Segmentation (K-Means RFM)", "Segment unique customers by Recency, Frequency, and Monetary spend (INR).")
        k_val = st.slider("Number of Clusters (k)", 2, 6, 4, key="dm_k")
        if st.button("Run Analysis: K-Means RFM", key="btn_dm_km", type="primary"):
            with st.spinner("Clustering 94k+ customers..."):
                st.session_state["dm_km_res"] = tech.run_kmeans_rfm(get_rfm_df(), k=k_val)
        if "dm_km_res" in st.session_state:
            km = st.session_state["dm_km_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Unique Customers", f"{len(km['clustered_rfm']):,}")
            m2.metric("Silhouette Score", f"{km['silhouette_score']:.4f}")
            m3.metric("Inertia (SSE)", f"{km['inertia']:,.0f}")
            sample_pts = km["clustered_rfm"].sample(min(3000, len(km["clustered_rfm"])), random_state=42)
            fig_km = px.scatter(sample_pts, x="recency", y="monetary", color="segment_name", labels={"recency": "Recency (Days)", "monetary": "Total Spend (₹)"}, color_discrete_sequence=PALETTE)
            fig_km.update_layout(**_pl(350, "Customer Segments: Recency vs. Monetary Value (INR)"))
            st.plotly_chart(fig_km, width="stretch")
            summary_inr = km["summary"].rename(columns={"avg_monetary": "avg_monetary_inr"})
            st.dataframe(summary_inr, width="stretch", hide_index=True)
            st.download_button("Download Cluster Summary CSV (INR)", summary_inr.to_csv(index=False).encode("utf-8"), "rfm_clusters_inr.csv", "text/csv")
            st.info("**Interpretation:** Champions show recent purchases and the highest average INR spend; At-Risk / Hibernating segments show high recency days and low repeat frequency.")

    with dm_tabs[1]:
        ui.render_tool_card("🧺", "Market Basket Analysis (Apriori)", "Discover product categories co-purchased in multi-category orders.")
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
                st.warning("No rules found at the selected thresholds.")
            else:
                top_rules = ap["rules"].head(15).copy()
                top_rules["rule"] = top_rules["antecedent"] + " → " + top_rules["consequent"]
                fig_ap = px.bar(top_rules.head(10).sort_values("lift"), x="lift", y="rule", orientation="h")
                fig_ap.update_traces(marker_color=ROYAL_BLUE)
                fig_ap.update_layout(**_pl(340, "Top 10 Association Rules by Lift"))
                st.plotly_chart(fig_ap, width="stretch")
                st.dataframe(ap["rules"].head(25), width="stretch", hide_index=True)
                st.download_button("Download Rules CSV", ap["rules"].to_csv(index=False).encode("utf-8"), "apriori_rules.csv", "text/csv")

    with dm_tabs[2]:
        ui.render_tool_card("🎯", "High-Value Order Classification", "Predict top-25% INR revenue orders using freight, installment, weight, photo count, and delivery features.")
        c1, c2 = st.columns(2)
        clf_model = c1.selectbox("Classifier", ["Decision Tree", "Gaussian Naive Bayes", "K-Nearest Neighbors"], key="dm_clf_model")
        test_split = c2.slider("Test Split", 0.15, 0.35, 0.20, step=0.05, key="dm_clf_split")
        if st.button("Run Analysis: Train & Evaluate", key="btn_dm_clf", type="primary"):
            with st.spinner(f"Training {clf_model}..."):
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
                z=z_mat, x=["Pred Standard (0)", "Pred High-Value (1)"], y=["Actual Standard (0)", "Actual High-Value (1)"],
                text=z_mat, texttemplate="%{text}", colorscale="Blues",
            ))
            fig_cm.update_layout(**_pl(320, f"Confusion Matrix ({clf['model_type']})"))
            col_l, col_r = st.columns(2)
            with col_l:
                st.plotly_chart(fig_cm, width="stretch")
            with col_r:
                if not clf["feature_importances"].empty:
                    fig_imp = px.bar(clf["feature_importances"].sort_values("importance"), x="importance", y="feature", orientation="h")
                    fig_imp.update_traces(marker_color=ROYAL_BLUE)
                    fig_imp.update_layout(**_pl(320, "Decision Tree Feature Importances"))
                    st.plotly_chart(fig_imp, width="stretch")
                else:
                    st.dataframe(pd.DataFrame([cm]), width="stretch", hide_index=True)
            st.info(f"**Interpretation:** Evaluated on {clf['test_samples']:,} held-out orders (High-Value threshold: {ui.format_inr(clf['amount_threshold'], 2)}).")

    with dm_tabs[3]:
        ui.render_tool_card("📈", "Monthly Sales Forecasting (INR)", "Project future monthly revenue using Linear Trend, Moving Average, and Exponential Smoothing.")
        f1, f2, f3 = st.columns(3)
        horizon = f1.slider("Horizon (Months)", 1, 6, 4, key="dm_fc_h")
        ma_win = f2.slider("Moving Avg Window", 2, 6, 3, key="dm_fc_ma")
        alpha = f3.slider("Smoothing Alpha", 0.1, 0.9, 0.4, step=0.1, key="dm_fc_alpha")
        if st.button("Run Analysis: Forecast Revenue", key="btn_dm_fc", type="primary"):
            st.session_state["dm_fc_res"] = tech.forecast_monthly_sales(monthly_df, horizon=horizon, ma_window=ma_win, alpha=alpha)
        if "dm_fc_res" in st.session_state:
            fc = st.session_state["dm_fc_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Monthly Trend Slope", f"{ui.format_inr(fc['slope_per_month'], 0)}/mo")
            m2.metric("Linear Trend RMSE", ui.format_inr(fc["rmse_trend"], 0))
            m3.metric("Exp. Smoothing RMSE", ui.format_inr(fc["rmse_ses"], 0))
            hist = fc["historical"][["year_month", "total_revenue_inr", "linear_trend_inr", "exp_smoothing_inr"]].melt(
                id_vars="year_month", var_name="Series", value_name="Revenue (₹)"
            )
            fig_fc = px.line(hist, x="year_month", y="Revenue (₹)", color="Series", markers=True)
            fig_fc.update_layout(**_pl(340, "Historical Revenue & Fitted Trend (INR)"))
            st.plotly_chart(fig_fc, width="stretch")
            st.dataframe(fc["forecast"], width="stretch", hide_index=True)
            st.download_button("Download Forecast CSV (INR)", fc["forecast"].to_csv(index=False).encode("utf-8"), "sales_forecast_inr.csv", "text/csv")

    with dm_tabs[4]:
        ui.render_tool_card("💬", "Customer Review Sentiment Analysis", "Evaluate 1–5 star ratings, VADER polarity, and TF-IDF terms.")
        if st.button("Run Analysis: Analyze Reviews", key="btn_dm_nlp", type="primary"):
            with st.spinner("Analyzing reviews..."):
                st.session_state["dm_nlp_res"] = tech.analyze_reviews(reviews_df)
        if "dm_nlp_res" in st.session_state:
            nlp = st.session_state["dm_nlp_res"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Reviews", f"{nlp['total_reviews']:,}")
            m2.metric("Reviews with Text", f"{nlp['commented_reviews']:,}")
            m3.metric("Average Rating", f"{nlp['avg_rating']:.2f} / 5.0")
            fig_sc = px.bar(nlp["score_distribution"], x="review_score", y="count")
            fig_sc.update_traces(marker_color=ROYAL_BLUE)
            fig_sc.update_layout(**_pl(300, "Review Score Distribution (1–5 Stars)"))
            st.plotly_chart(fig_sc, width="stretch")
            t1, t2 = st.columns(2)
            with t1:
                st.caption("Top Positive Terms (TF-IDF)")
                st.dataframe(nlp["top_positive_terms"], width="stretch", hide_index=True)
            with t2:
                st.caption("Top Negative Terms (TF-IDF)")
                st.dataframe(nlp["top_negative_terms"], width="stretch", hide_index=True)
            st.dataframe(nlp["vader_sample"], width="stretch", hide_index=True)

    with dm_tabs[5]:
        ui.render_tool_card("🚨", "Transaction Anomaly Detection", "Flag extreme INR price, freight, and total order values using Z-Score thresholds.")
        z_th = st.slider("Z-Score Threshold", 2.0, 5.0, 3.0, step=0.25, key="dm_z")
        if st.button("Run Analysis: Detect Anomalies", key="btn_dm_anom", type="primary"):
            st.session_state["dm_anom_res"] = tech.detect_transaction_anomalies(tx_df, z_threshold=z_th)
        if "dm_anom_res" in st.session_state:
            anom = st.session_state["dm_anom_res"]
            m1, m2 = st.columns(2)
            m1.metric("Flagged Anomalies", f"{anom['anomaly_count']:,}")
            m2.metric("Anomaly Rate", f"{anom['anomaly_rate_pct']:.2f}%")
            sample_anom = anom["all_transactions"].sample(min(3000, len(anom["all_transactions"])), random_state=42)
            fig_anom = px.scatter(sample_anom, x="price_inr", y="freight_value_inr", color="is_anomaly", labels={"price_inr": "Price (₹)", "freight_value_inr": "Freight (₹)"}, color_discrete_map={False: "#93C5FD", True: "#DC2626"})
            fig_anom.update_layout(**_pl(340, "Price vs. Freight Value (INR, Anomalies Highlighted)"))
            st.plotly_chart(fig_anom, width="stretch")
            anom_top = anom["anomalies"][["order_id", "category", "customer_state", "price_inr", "freight_value_inr", "total_amount_inr", "max_z_score"]].head(25)
            st.dataframe(anom_top, width="stretch", hide_index=True)
            st.download_button("Download Top Anomalies CSV (INR)", anom_top.to_csv(index=False).encode("utf-8"), "anomalies_inr.csv", "text/csv")


# ===========================================================================
# PAGE E – TOOLS DEMONSTRATION LAB (7 Tools, 29 Interactive Demos)
# ===========================================================================
else:
    ui.render_header(
        "Tools Demonstration Laboratory",
        "7 core engineering tools with 29 selectable interactive demonstrations on real INR-converted data",
        "Tools Demonstration",
        loader.BRL_TO_INR_RATE,
        loader.CONVERSION_DATE,
    )

    tool_tabs = st.tabs([
        "1. Pandas",
        "2. SQLite",
        "3. Scikit-learn",
        "4. MLxtend",
        "5. VADER",
        "6. Plotly",
        "7. Streamlit",
    ])

    # 1. PANDAS (4 Options)
    with tool_tabs[0]:
        ui.render_tool_card("🐼", "Pandas — Data Inspection & Cleaning", "Load CSVs, inspect schemas, audit missing/duplicate values, filter, and aggregate real records.")
        pd_opt = st.radio("Select Demonstration", ["Option 1: Data Inspection", "Option 2: Missing Value Analysis", "Option 3: Duplicate Detection & Cleaning", "Option 4: Data Filtering & Grouping"], horizontal=True, key="lab_pd_opt")
        ds_map = {
            "Transactions (INR)": tx_df[[c for c in ["order_id", "order_date", "order_status", "customer_state", "customer_city", "category", "payment_method", "payment_installments", "price_inr", "freight_value_inr", "payment_value_inr", "total_amount_inr", "delivery_days"] if c in tx_df.columns]],
            "Customers (Indian States)": customers_df,
            "Products": products_df,
            "Monthly Sales (INR)": monthly_df[[c for c in ["year_month", "total_revenue_inr", "total_orders", "total_items", "avg_freight_inr"] if c in monthly_df.columns]],
            "Reviews": reviews_df,
            "Cancelled Orders": cancelled_df,
        }
        if pd_opt.startswith("Option 1"):
            ds_name = st.selectbox("Select Dataset", list(ds_map.keys()), key="lab_pd_ds1")
            if st.button("Run Demo", key="lab_pd_run1", type="primary"):
                df_sel = ds_map[ds_name]
                m1, m2, m3 = st.columns(3)
                m1.metric("Rows", f"{df_sel.shape[0]:,}")
                m2.metric("Columns", f"{df_sel.shape[1]}")
                m3.metric("Missing Cells", f"{int(df_sel.isna().sum().sum()):,}")
                st.dataframe(pd.DataFrame({"column": df_sel.columns, "dtype": [str(t) for t in df_sel.dtypes]}), width="stretch", hide_index=True)
                t1, t2, t3 = st.tabs(["First 5 Rows (head)", "Last 5 Rows (tail)", "Statistical Summary (describe)"])
                with t1:
                    st.dataframe(df_sel.head(5), width="stretch", hide_index=True)
                with t2:
                    st.dataframe(df_sel.tail(5), width="stretch", hide_index=True)
                with t3:
                    st.dataframe(df_sel.describe(include="number").round(2).reset_index(), width="stretch", hide_index=True)
        elif pd_opt.startswith("Option 2"):
            ds_name = st.selectbox("Select Dataset", list(ds_map.keys()), key="lab_pd_ds2")
            if st.button("Run Demo", key="lab_pd_run2", type="primary"):
                df_sel = ds_map[ds_name]
                audit = tech.get_missing_value_audit(df_sel)
                st.dataframe(audit, width="stretch", hide_index=True)
                miss_only = audit[audit["missing_count"] > 0]
                if miss_only.empty:
                    st.success(f"Zero missing values found in `{ds_name}`.")
                else:
                    fig = px.bar(miss_only, x="column", y="missing_count")
                    fig.update_traces(marker_color=ROYAL_BLUE)
                    fig.update_layout(**_pl(280, f"Missing Values in {ds_name}"))
                    st.plotly_chart(fig, width="stretch")
        elif pd_opt.startswith("Option 3"):
            ds_name = st.selectbox("Select Dataset", list(ds_map.keys()), key="lab_pd_ds3")
            if st.button("Run Demo", key="lab_pd_run3", type="primary"):
                df_sel = ds_map[ds_name]
                dup_count = int(df_sel.duplicated().sum())
                after_df = df_sel.drop_duplicates()
                c1, c2, c3 = st.columns(3)
                c1.metric("Rows Before", f"{len(df_sel):,}")
                c2.metric("Duplicates Found", f"{dup_count:,}")
                c3.metric("Rows After", f"{len(after_df):,}")
                if dup_count > 0:
                    st.dataframe(df_sel[df_sel.duplicated(keep=False)].head(10), width="stretch", hide_index=True)
                else:
                    st.success(f"`{ds_name}` has no exact duplicate rows.")
        else:
            c1, c2 = st.columns(2)
            grp_col = c1.selectbox("Group By", ["category", "customer_state", "payment_method"], key="lab_pd_grp")
            min_amt = c2.number_input("Filter: Min `total_amount_inr` (₹)", min_value=0.0, max_value=50000.0, value=0.0, step=100.0, key="lab_pd_min")
            if st.button("Run Demo", key="lab_pd_run4", type="primary"):
                sub = tx_df[tx_df["total_amount_inr"] >= min_amt]
                out = sub.groupby(grp_col, as_index=False).agg(count=("order_id", "count"), total_inr=("total_amount_inr", "sum"), mean_inr=("total_amount_inr", "mean")).round(2).sort_values("total_inr", ascending=False).head(15)
                st.dataframe(out, width="stretch", hide_index=True)
                st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8"), f"pandas_{grp_col}.csv", "text/csv")

    # 2. SQLITE (4 Options)
    with tool_tabs[1]:
        ui.render_tool_card("🗄️", "SQLite — Database Querying", "Execute validated read-only SQL queries directly against `data/processed/olist.db`.")
        sql_opt = st.radio("Select Demonstration", ["Option 1: Category-wise Sales", "Option 2: Top-Selling Products", "Option 3: Monthly Revenue Analysis", "Option 4: Custom SQL Playground"], horizontal=True, key="lab_sql_opt")
        if sql_opt.startswith("Option 1"):
            if st.button("Run Demo", key="lab_sql_run1", type="primary"):
                q = "SELECT category, COUNT(*) AS line_items, ROUND(SUM(total_amount_inr), 2) AS revenue_inr FROM transactions GROUP BY category ORDER BY revenue_inr DESC LIMIT 15;"
                df_q = tech.run_sql_query(DB_PATH, q)
                st.code(q, language="sql")
                fig = px.bar(df_q, x="category", y="revenue_inr")
                fig.update_traces(marker_color=ROYAL_BLUE)
                fig.update_layout(**_pl(300, "Top 15 Categories by Revenue (INR)"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(df_q, width="stretch", hide_index=True)
        elif sql_opt.startswith("Option 2"):
            top_n = st.slider("Number of Top Products", 5, 25, 10, key="lab_sql_topn")
            if st.button("Run Demo", key="lab_sql_run2", type="primary"):
                q = f"SELECT product_id, category, COUNT(*) AS quantity, ROUND(SUM(total_amount_inr), 2) AS revenue_inr FROM transactions GROUP BY product_id, category ORDER BY revenue_inr DESC LIMIT {int(top_n)};"
                df_q = tech.run_sql_query(DB_PATH, q)
                st.code(q, language="sql")
                fig = px.bar(df_q, x="product_id", y="revenue_inr", color="category", color_discrete_sequence=PALETTE)
                fig.update_layout(**_pl(300, f"Top {top_n} Products by Revenue (INR)"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(df_q, width="stretch", hide_index=True)
        elif sql_opt.startswith("Option 3"):
            if st.button("Run Demo", key="lab_sql_run3", type="primary"):
                q = "SELECT year_month, COUNT(DISTINCT order_id) AS orders, ROUND(SUM(total_amount_inr), 2) AS revenue_inr, ROUND(SUM(total_amount_inr) / COUNT(DISTINCT order_id), 2) AS aov_inr FROM transactions GROUP BY year_month ORDER BY year_month;"
                df_q = tech.run_sql_query(DB_PATH, q)
                st.code(q, language="sql")
                fig = px.line(df_q, x="year_month", y="revenue_inr", markers=True, hover_data=["orders", "aov_inr"])
                fig.update_traces(line_color=ROYAL_BLUE)
                fig.update_layout(**_pl(300, "Monthly Revenue (INR)"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(df_q, width="stretch", hide_index=True)
        else:
            default_q = "SELECT customer_state, COUNT(DISTINCT order_id) AS orders, ROUND(SUM(total_amount_inr), 2) AS revenue_inr\nFROM transactions\nGROUP BY customer_state\nORDER BY revenue_inr DESC LIMIT 10;"
            user_sql = st.text_area("Read-Only SQL Query (`SELECT` only)", default_q, height=110, key="lab_sql_custom")
            if st.button("Run Demo", key="lab_sql_run4", type="primary"):
                try:
                    t0 = time.perf_counter()
                    df_q = tech.run_sql_query(DB_PATH, user_sql)
                    st.success(f"Returned **{len(df_q):,}** rows in **{(time.perf_counter() - t0) * 1000.0:.1f} ms** (read-only mode enforced).")
                    st.dataframe(df_q, width="stretch", hide_index=True)
                except Exception as exc:
                    st.error(f"Blocked / SQL Error: {exc}")

    # 3. SCIKIT-LEARN (4 Options)
    with tool_tabs[2]:
        ui.render_tool_card("🤖", "Scikit-learn — Machine Learning", "Train and compare classification, clustering, and forecasting models on INR-converted records.")
        sk_opt = st.radio("Select Demonstration", ["Option 1: Classification", "Option 2: Customer/Order Clustering", "Option 3: Demand Prediction", "Option 4: Model Comparison"], horizontal=True, key="lab_sk_opt")
        if sk_opt.startswith("Option 1"):
            c1, c2 = st.columns(2)
            m_choice = c1.selectbox("Model", ["Decision Tree", "Gaussian Naive Bayes", "K-Nearest Neighbors"], key="lab_sk_model")
            tsplit = c2.slider("Test Split", 0.15, 0.35, 0.20, step=0.05, key="lab_sk_split")
            if st.button("Run Demo", key="lab_sk_run1", type="primary"):
                res = tech.run_classification(tx_df, model_type=m_choice, test_size=tsplit, sample_limit=12000)
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Accuracy", f"{res['accuracy']:.2%}")
                k2.metric("Precision", f"{res['precision']:.2%}")
                k3.metric("Recall", f"{res['recall']:.2%}")
                k4.metric("F1 Score", f"{res['f1_score']:.2%}")
                cm = res["confusion_matrix"]
                fig_cm = go.Figure(data=go.Heatmap(z=[[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]], x=["Pred Standard (0)", "Pred High-Value (1)"], y=["Actual Standard (0)", "Actual High-Value (1)"], text=[[cm["TN"], cm["FP"]], [cm["FN"], cm["TP"]]], texttemplate="%{text}", colorscale="Blues"))
                fig_cm.update_layout(**_pl(300, f"Confusion Matrix — {m_choice}"))
                st.plotly_chart(fig_cm, width="stretch")
        elif sk_opt.startswith("Option 2"):
            k_val = st.slider("Number of Clusters (k)", 2, 6, 4, key="lab_sk_k")
            if st.button("Run Demo", key="lab_sk_run2", type="primary"):
                res = tech.run_kmeans_rfm(get_rfm_df(), k=k_val)
                m1, m2 = st.columns(2)
                m1.metric("Silhouette Score", f"{res['silhouette_score']:.4f}")
                m2.metric("Inertia (SSE)", f"{res['inertia']:,.0f}")
                samp = res["clustered_rfm"].sample(min(2500, len(res["clustered_rfm"])), random_state=42)
                fig = px.scatter(samp, x="recency", y="monetary", color="segment_name", labels={"monetary": "Total Spend (₹)"}, color_discrete_sequence=PALETTE)
                fig.update_layout(**_pl(320, "RFM Clusters (Recency vs. Monetary INR)"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(res["summary"].rename(columns={"avg_monetary": "avg_monetary_inr"}), width="stretch", hide_index=True)
        elif sk_opt.startswith("Option 3"):
            c1, c2, c3 = st.columns(3)
            hor = c1.slider("Horizon (Months)", 1, 6, 3, key="lab_sk_h")
            maw = c2.slider("Moving Avg Window", 2, 6, 3, key="lab_sk_ma")
            alp = c3.slider("Smoothing Alpha", 0.1, 0.9, 0.4, step=0.1, key="lab_sk_alpha")
            if st.button("Run Demo", key="lab_sk_run3", type="primary"):
                fc = tech.forecast_monthly_sales(monthly_df, horizon=hor, ma_window=maw, alpha=alp)
                st.metric("Next-Month Demand Forecast", ui.format_inr(fc["forecast"]["trend_forecast_inr"].iloc[0], 0))
                hist = fc["historical"][["year_month", "total_revenue_inr", "linear_trend_inr", "exp_smoothing_inr"]].melt(id_vars="year_month", var_name="Series", value_name="Revenue (₹)")
                fig = px.line(hist, x="year_month", y="Revenue (₹)", color="Series", markers=True)
                fig.update_layout(**_pl(320, "Actual vs. Fitted Trend (INR)"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(fc["forecast"], width="stretch", hide_index=True)
        else:
            if st.button("Run Demo", key="lab_sk_run4", type="primary"):
                cmp_df = get_model_cmp()
                st.dataframe(cmp_df, width="stretch", hide_index=True)
                fig = px.bar(cmp_df.melt(id_vars="model", var_name="metric", value_name="score"), x="metric", y="score", color="model", barmode="group", color_discrete_sequence=PALETTE)
                fig.update_layout(**_pl(320, "Model Performance Comparison"))
                st.plotly_chart(fig, width="stretch")

    # 4. MLXTEND (4 Options)
    with tool_tabs[3]:
        ui.render_tool_card("🧺", "MLxtend — Apriori Market Basket Analysis", "Discover frequently co-purchased product categories using real order IDs.")
        ap_opt = st.radio("Select Demonstration", ["Option 1: Frequent Itemsets", "Option 2: Association Rules", "Option 3: Top Product Combinations", "Option 4: Parameter Comparison"], horizontal=True, key="lab_ap_opt")
        if ap_opt.startswith("Option 1"):
            ms = st.slider("Minimum Support", 0.002, 0.03, 0.005, step=0.001, format="%.3f", key="lab_ap_sup1")
            if st.button("Run Demo", key="lab_ap_run1", type="primary"):
                res = tech.run_apriori(tx_df, min_support=ms, min_confidence=0.10, max_len=2)
                if not res["frequent_itemsets"].empty:
                    fig = px.bar(res["frequent_itemsets"].head(12), x="itemset", y="support")
                    fig.update_traces(marker_color=ROYAL_BLUE)
                    fig.update_layout(**_pl(300, "Top Frequent Itemsets by Support"))
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(res["frequent_itemsets"].head(20), width="stretch", hide_index=True)
        elif ap_opt.startswith("Option 2"):
            c1, c2 = st.columns(2)
            mc = c1.slider("Minimum Confidence", 0.05, 0.60, 0.10, step=0.05, key="lab_ap_conf2")
            ml = c2.slider("Minimum Lift", 0.5, 5.0, 1.0, step=0.25, key="lab_ap_lift2")
            if st.button("Run Demo", key="lab_ap_run2", type="primary"):
                res = tech.run_apriori(tx_df, min_support=0.005, min_confidence=mc, max_len=2)
                rules = res["rules"][res["rules"]["lift"] >= ml] if not res["rules"].empty else pd.DataFrame()
                st.dataframe(rules[["antecedent", "consequent", "support", "confidence", "lift"]].head(20), width="stretch", hide_index=True)
        elif ap_opt.startswith("Option 3"):
            if st.button("Run Demo", key="lab_ap_run3", type="primary"):
                res = tech.run_apriori(tx_df, min_support=0.003, min_confidence=0.05, max_len=2)
                pairs = res["frequent_itemsets"][res["frequent_itemsets"]["length"] == 2].head(12)
                if not pairs.empty:
                    fig = px.bar(pairs.sort_values("support"), x="support", y="itemset", orientation="h")
                    fig.update_traces(marker_color=ROYAL_BLUE)
                    fig.update_layout(**_pl(320, "Top Co-Purchased Category Pairs"))
                    st.plotly_chart(fig, width="stretch")
                    st.dataframe(pairs, width="stretch", hide_index=True)
        else:
            c1, c2 = st.columns(2)
            sup_a = c1.slider("Setting A Min Support", 0.002, 0.02, 0.004, step=0.001, format="%.3f", key="lab_ap_sa")
            sup_b = c2.slider("Setting B Min Support", 0.002, 0.02, 0.010, step=0.001, format="%.3f", key="lab_ap_sb")
            if st.button("Run Demo", key="lab_ap_run4", type="primary"):
                ra = tech.run_apriori(tx_df, min_support=sup_a, min_confidence=0.10, max_len=2)
                rb = tech.run_apriori(tx_df, min_support=sup_b, min_confidence=0.10, max_len=2)
                st.dataframe(pd.DataFrame([
                    {"setting": f"A (support >= {sup_a})", "frequent_itemsets": len(ra["frequent_itemsets"]), "rules": len(ra["rules"])},
                    {"setting": f"B (support >= {sup_b})", "frequent_itemsets": len(rb["frequent_itemsets"]), "rules": len(rb["rules"])},
                ]), width="stretch", hide_index=True)

    # 5. VADER (4 Options)
    with tool_tabs[4]:
        ui.render_tool_card("💬", "VADER — Customer Review Sentiment Analysis", "Score review text polarity and compare against actual 1–5 star ratings.")
        st.warning("**Language Note:** VADER is designed primarily for English text. Real Olist review comments are mostly in Portuguese, so dataset-level VADER scores are shown alongside actual 1–5 star rating labels.")
        vd_opt = st.radio("Select Demonstration", ["Option 1: Individual Review Analysis", "Option 2: Review Dataset Analysis", "Option 3: Sentiment by Review Score", "Option 4: Keyword Analysis"], horizontal=True, key="lab_vd_opt")
        if vd_opt.startswith("Option 1"):
            rev_in = st.text_input("Enter an English review:", "Amazing product quality and super fast delivery!", key="lab_vd_in")
            if st.button("Run Demo", key="lab_vd_run1", type="primary"):
                sc = tech.score_single_review(rev_in)
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Sentiment", sc["predicted_sentiment"])
                c2.metric("Compound", f"{sc['compound']:.4f}")
                c3.metric("Positive", f"{sc['pos']:.3f}")
                c4.metric("Negative", f"{sc['neg']:.3f}")
        elif vd_opt.startswith("Option 2"):
            if st.button("Run Demo", key="lab_vd_run2", type="primary"):
                nlp = get_nlp_eval()
                dist = nlp["sentiment_distribution"].copy()
                dist["pct"] = (100.0 * dist["count"] / max(dist["count"].sum(), 1)).round(2)
                fig = px.pie(dist, names="sentiment_label", values="count", hole=0.5, color_discrete_sequence=PALETTE)
                fig.update_layout(**_pl(300, "Rating-Based Sentiment Distribution"))
                st.plotly_chart(fig, width="stretch")
                st.dataframe(dist, width="stretch", hide_index=True)
        elif vd_opt.startswith("Option 3"):
            if st.button("Run Demo", key="lab_vd_run3", type="primary"):
                nlp = get_nlp_eval()
                ct = pd.crosstab(nlp["vader_sample"]["review_score"], nlp["vader_sample"]["vader_sentiment"]).reset_index()
                st.dataframe(ct, width="stretch", hide_index=True)
                fig = px.bar(ct.melt(id_vars="review_score", var_name="vader_sentiment", value_name="count"), x="review_score", y="count", color="vader_sentiment", barmode="stack")
                fig.update_layout(**_pl(300, "VADER Sentiment vs. Star Rating (Sample)"))
                st.plotly_chart(fig, width="stretch")
        else:
            if st.button("Run Demo", key="lab_vd_run4", type="primary"):
                nlp = get_nlp_eval()
                c1, c2 = st.columns(2)
                with c1:
                    fig_p = px.bar(nlp["top_positive_terms"].sort_values("tfidf_score"), x="tfidf_score", y="term", orientation="h")
                    fig_p.update_traces(marker_color=ROYAL_BLUE)
                    fig_p.update_layout(**_pl(280, "Top Positive Terms (TF-IDF)"))
                    st.plotly_chart(fig_p, width="stretch")
                with c2:
                    fig_n = px.bar(nlp["top_negative_terms"].sort_values("tfidf_score"), x="tfidf_score", y="term", orientation="h")
                    fig_n.update_traces(marker_color="#DC2626")
                    fig_n.update_layout(**_pl(280, "Top Negative Terms (TF-IDF)"))
                    st.plotly_chart(fig_n, width="stretch")

    # 6. PLOTLY (5 Options)
    with tool_tabs[5]:
        ui.render_tool_card("📈", "Plotly — Interactive Data Visualization", "Explore interactive line, bar, donut, regional, and custom charts built from real INR data.")
        pl_opt = st.radio("Select Demonstration", ["Option 1: Monthly Revenue Trend", "Option 2: Category-wise Sales", "Option 3: Payment Distribution", "Option 4: State-wise Sales", "Option 5: Custom Chart Builder"], horizontal=True, key="lab_pl_opt")
        if pl_opt.startswith("Option 1"):
            fig = px.line(monthly_df, x="year_month", y="total_revenue_inr", markers=True, hover_data=["total_orders"], labels={"total_revenue_inr": "Revenue (₹)"})
            fig.update_traces(line_color=ROYAL_BLUE)
            fig.update_layout(**_pl(340, "Monthly Revenue Trend (INR)"))
            st.plotly_chart(fig, width="stretch")
        elif pl_opt.startswith("Option 2"):
            metric_sel = st.radio("Metric", ["Revenue (INR)", "Item Quantity"], horizontal=True, key="lab_pl_metric")
            if metric_sel.startswith("Revenue"):
                cat_df = tx_df.groupby("category", as_index=False)["total_amount_inr"].sum().sort_values("total_amount_inr", ascending=False).head(12)
                fig = px.bar(cat_df, x="category", y="total_amount_inr", labels={"total_amount_inr": "Revenue (₹)"})
            else:
                cat_df = tx_df.groupby("category", as_index=False)["order_item_id"].count().rename(columns={"order_item_id": "quantity"}).sort_values("quantity", ascending=False).head(12)
                fig = px.bar(cat_df, x="category", y="quantity")
            fig.update_traces(marker_color=ROYAL_BLUE)
            fig.update_layout(**_pl(340, f"Top 12 Categories by {metric_sel}"))
            st.plotly_chart(fig, width="stretch")
        elif pl_opt.startswith("Option 3"):
            pay_df = tx_df.groupby("payment_method", as_index=False)["total_amount_inr"].sum().sort_values("total_amount_inr", ascending=False)
            fig = px.pie(pay_df, names="payment_method", values="total_amount_inr", hole=0.5, color_discrete_sequence=PALETTE)
            fig.update_layout(**_pl(340, "Payment Distribution by INR Value"))
            st.plotly_chart(fig, width="stretch")
        elif pl_opt.startswith("Option 4"):
            st.caption("Note: Indian state labels are simulated mappings from original Olist Brazilian states.")
            st_df = tx_df.groupby("customer_state", as_index=False)["total_amount_inr"].sum().sort_values("total_amount_inr", ascending=False).head(12)
            fig = px.bar(st_df, x="customer_state", y="total_amount_inr", labels={"total_amount_inr": "Revenue (₹)"})
            fig.update_traces(marker_color=NAVY_BLUE)
            fig.update_layout(**_pl(340, "Top 12 States by Revenue (INR, Simulated Mapping)"))
            st.plotly_chart(fig, width="stretch")
        else:
            c1, c2, c3, c4 = st.columns(4)
            x_col = c1.selectbox("X-Axis", ["category", "customer_state", "payment_method", "year_month"], key="lab_cb_x")
            y_col = c2.selectbox("Y-Axis", ["total_amount_inr", "price_inr", "freight_value_inr", "delivery_days"], key="lab_cb_y")
            agg_fn = c3.selectbox("Aggregation", ["sum", "mean", "count"], key="lab_cb_agg")
            c_type = c4.selectbox("Chart Type", ["Bar", "Line", "Scatter", "Pie", "Donut", "Histogram", "Box", "Heatmap"], key="lab_cb_type")
            if st.button("Run Demo", key="lab_pl_run5", type="primary"):
                samp_cb = tx_df.sample(min(5000, len(tx_df)), random_state=42)
                if c_type in {"Bar", "Line", "Pie", "Donut"}:
                    gdf = samp_cb.groupby(x_col, as_index=False)[y_col].agg(agg_fn).sort_values(y_col, ascending=False).head(12)
                    if c_type == "Bar":
                        fig = px.bar(gdf, x=x_col, y=y_col)
                    elif c_type == "Line":
                        fig = px.line(gdf.sort_values(x_col), x=x_col, y=y_col, markers=True)
                    elif c_type == "Pie":
                        fig = px.pie(gdf, names=x_col, values=y_col, color_discrete_sequence=PALETTE)
                    else:
                        fig = px.pie(gdf, names=x_col, values=y_col, hole=0.5, color_discrete_sequence=PALETTE)
                elif c_type == "Scatter":
                    fig = px.scatter(samp_cb.head(1500), x="price_inr", y=y_col, color="payment_method", color_discrete_sequence=PALETTE)
                elif c_type == "Histogram":
                    fig = px.histogram(samp_cb, x=y_col, nbins=30)
                elif c_type == "Box":
                    top_x = samp_cb[x_col].value_counts().head(8).index
                    fig = px.box(samp_cb[samp_cb[x_col].isin(top_x)], x=x_col, y=y_col)
                else:
                    num_cols = ["price_inr", "freight_value_inr", "total_amount_inr", "payment_installments", "delivery_days"]
                    fig = px.imshow(samp_cb[num_cols].corr().round(2), text_auto=True, color_continuous_scale="Blues")
                fig.update_layout(**_pl(360, f"Custom {c_type}: {y_col} by {x_col}"))
                st.plotly_chart(fig, width="stretch")

    # 7. STREAMLIT (4 Options)
    with tool_tabs[6]:
        ui.render_tool_card("⚡", "Streamlit — Interactive Web Components", "Test reactive filters, searchable tables, KPI cards, and user input widgets.")
        st_opt = st.radio("Select Demonstration", ["Option 1: Dynamic Product Filter", "Option 2: Interactive Data Table", "Option 3: KPI Dashboard", "Option 4: User Input Components"], horizontal=True, key="lab_st_opt")
        if st_opt.startswith("Option 1"):
            c1, c2, c3 = st.columns(3)
            cat_s = c1.selectbox("Category", sorted(tx_df["category"].unique().tolist()), key="lab_st_cat1")
            pr_range = c2.slider("Price Range (INR)", 0, 50000, (500, 10000), step=500, key="lab_st_pr1")
            kw = c3.text_input("Keyword (State / Order ID)", "", key="lab_st_kw1")
            if st.button("Run Demo", key="lab_st_run1", type="primary"):
                sub = tx_df[(tx_df["category"] == cat_s) & (tx_df["price_inr"].between(pr_range[0], pr_range[1]))]
                if kw.strip():
                    sub = sub[sub["customer_state"].str.contains(kw, case=False, na=False) | sub["order_id"].str.contains(kw, case=False, na=False)]
                st.write(f"Matched **{len(sub):,}** records.")
                st.dataframe(sub[["order_id", "product_id", "category", "customer_state", "price_inr", "total_amount_inr"]].head(25), width="stretch", hide_index=True)
        elif st_opt.startswith("Option 2"):
            c1, c2, c3 = st.columns(3)
            ds_sel = c1.selectbox("Dataset", ["Transactions (INR)", "Monthly Sales", "Cancelled Orders"], key="lab_st_ds2")
            srch = c2.text_input("Search", "", key="lab_st_srch2")
            base_t = tx_df[["order_id", "customer_state", "category", "payment_method", "total_amount_inr"]].head(5000) if ds_sel.startswith("Trans") else (monthly_df if ds_sel.startswith("Monthly") else cancelled_df)
            scol = c3.selectbox("Sort Column", base_t.columns.tolist(), key="lab_st_scol2")
            if srch.strip():
                str_c = base_t.select_dtypes(include=["object", "string"]).columns
                if len(str_c) > 0:
                    base_t = base_t[base_t[str_c].astype(str).apply(lambda c: c.str.contains(srch, case=False, na=False)).any(axis=1)]
            base_t = base_t.sort_values(scol, ascending=False)
            st.dataframe(base_t.head(200), width="stretch", hide_index=True)
            st.download_button("Download CSV", base_t.head(5000).to_csv(index=False).encode("utf-8"), "streamlit_table.csv", "text/csv")
        elif st_opt.startswith("Option 3"):
            c1, c2 = st.columns(2)
            cat_k = c1.selectbox("Category", ["All"] + sorted(tx_df["category"].unique().tolist()), key="lab_st_cat3")
            min_d, max_d = tx_df["order_purchase_timestamp"].min().date(), tx_df["order_purchase_timestamp"].max().date()
            dr = c2.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d, key="lab_st_dr3")
            sub = tx_df if cat_k == "All" else tx_df[tx_df["category"] == cat_k]
            if isinstance(dr, tuple) and len(dr) == 2:
                sub = sub[(sub["order_purchase_timestamp"] >= pd.Timestamp(dr[0])) & (sub["order_purchase_timestamp"] <= pd.Timestamp(dr[1]) + pd.Timedelta(days=1))]
            ords = int(sub["order_id"].nunique())
            rev = float(sub["total_amount_inr"].sum())
            k1, k2, k3 = st.columns(3)
            k1.metric("Revenue (INR)", ui.format_inr(rev, 0))
            k2.metric("Orders", f"{ords:,}")
            k3.metric("Avg Order Value (INR)", ui.format_inr(rev / max(ords, 1), 2))
        else:
            w1, w2, w3, w4 = st.columns(4)
            sel_pay = w1.selectbox("Payment (selectbox)", ["All"] + sorted(tx_df["payment_method"].unique().tolist()), key="lab_w_sel")
            sel_sts = w2.multiselect("States (multiselect)", sorted(tx_df["customer_state"].unique().tolist()), default=["Maharashtra", "Karnataka"], key="lab_w_ms")
            min_inst = w3.number_input("Min Installments (number_input)", 1, 24, 1, key="lab_w_num")
            only_hi = w4.checkbox("High-Value Only > ₹ 2,500 (checkbox)", value=False, key="lab_w_chk")
            if st.button("Run Demo", key="lab_st_run4", type="primary"):
                sub = tx_df[tx_df["payment_installments"] >= min_inst]
                if sel_pay != "All":
                    sub = sub[sub["payment_method"] == sel_pay]
                if sel_sts:
                    sub = sub[sub["customer_state"].isin(sel_sts)]
                if only_hi:
                    sub = sub[sub["total_amount_inr"] > 2500]
                st.success(f"Filtered down to **{len(sub):,}** rows.")
                st.dataframe(sub[["order_id", "customer_state", "category", "payment_method", "payment_installments", "total_amount_inr"]].head(15), width="stretch", hide_index=True)
