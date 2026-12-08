# Flipkart E-Commerce Data Mining & Analytics Platform

A professional SaaS-style E-Commerce Data Mining and Business Intelligence platform built with **Streamlit**, **Pandas**, **SQLite**, **Scikit-learn**, **MLxtend**, **VADER**, and **Plotly**, powered by real e-commerce transaction data (Kaggle Olist base) localized to **Indian States**.

## Dataset Attribution

- **Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — customer & seller states deterministically mapped to Indian states/cities.
- **Scale:** 99,441 real orders, 112,650 order items, 99,224 customer reviews, 32,951 products, and 3,095 sellers (2016–2018).
- **Warehouse Design:** Raw CSVs are preserved in `data/raw/`. `data/loader.py` validates schemas, translates categories to English, separates 1,234 cancelled/unavailable orders into `cancelled_orders.csv`, joins active order tables, and builds the indexed SQLite warehouse at `data/processed/olist.db`.

## Project Structure

```text
flipkart-data-mining-lab/
│
├── app.py                  # 5-page SaaS analytics dashboard (Streamlit + Plotly)
├── techniques.py           # Preprocessing & 6 Data Mining algorithms
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation & setup
├── .streamlit/
│   └── config.toml         # Clean off-white & royal blue theme
│
└── data/
    ├── loader.py           # Olist validator, joiner & SQLite warehouse builder
    ├── raw/                # 9 original Kaggle Olist CSV files
    └── processed/          # Joined CSVs + indexed olist.db
```

## Dashboard Pages

- **A. Project Overview:** KPIs (orders, BRL revenue, customers, products), state & date filters, monthly revenue trend, payment distribution donut, category orders, order status breakdown, and top-selling products.
- **B. Data Explorer:** Inspect all 9 raw Olist CSVs and processed tables with search, category/state/date filters, dimensions, and CSV export.
- **C. Data Preprocessing:** Missing-value audit, duplicate removal, aggregation, stratified/random sampling, feature engineering, discretization, normalization (before/after), and PCA dimensionality reduction.
- **D. Data Mining Applications:** Interactive execution & interpretation for K-Means RFM Segmentation, MLxtend Apriori Rules, Decision Tree / Naive Bayes / KNN Classification (with Confusion Matrix), Monthly Sales Forecasting, VADER & TF-IDF Review Analysis, and Z-Score Anomaly Detection.
- **E. Tools Demonstration:** Beginner-friendly demos of Pandas, SQLite, Scikit-learn, MLxtend, VADER, and Plotly on real Olist data.

## Setup & Run

```bash
cd flipkart-data-mining-lab
pip install -r requirements.txt

# 1. Download the real Olist CSVs into data/raw/ (via kagglehub)
python3 -c "import os, shutil, kagglehub; p=kagglehub.dataset_download('olistbr/brazilian-ecommerce'); os.makedirs('data/raw', exist_ok=True); [shutil.copy2(os.path.join(p,f), os.path.join('data/raw',f)) for f in os.listdir(p) if f.endswith('.csv')]"

# 2. Build data/processed/ CSVs and data/processed/olist.db
python3 data/loader.py

# 3. Launch the Streamlit platform
streamlit run app.py
```
