# Flipkart-Inspired E-Commerce Data Mining & Analytics Platform

A professional SaaS-style E-Commerce Data Mining and Business Intelligence platform built with **Streamlit**, **Pandas**, **NumPy**, **SQLite**, **Scikit-learn**, **MLxtend**, **VADER**, and **Plotly**, powered by the **real Brazilian E-Commerce Public Dataset by Olist (Kaggle)**.

## Dataset Attribution & Integrity Disclosure

- **Original Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Scale:** 99,441 real orders, 112,650 order items, 103,886 payments, 99,224 customer reviews, 32,951 products, 3,095 sellers, 1,000,163 geolocation records, and 71 English category translations (2016–2018).
- **Geography & Currency Disclosure:**
  - The underlying transaction data is from the Brazilian Olist marketplace.
  - Monetary values are converted from **Brazilian Real (BRL)** to **Indian Rupees (INR ₹)** for demonstration purposes using the configurable rate **`1 BRL = ₹16.06 INR`** (Xe.com mid-market reference rate, `2026-12-13`), while preserving all original BRL columns in `data/raw/`.
  - Customer and seller state/city labels are **simulated deterministic mappings** to Indian states/cities, **not** actual Flipkart customer locations.
- **Warehouse Design:** Original Kaggle CSVs are preserved untouched in `data/raw/`. `data/loader.py` validates schemas, separates `1,234` cancelled/unavailable orders into `data/processed/cancelled_orders.csv`, joins active order tables (`112,101` rows), aggregates geolocation into `geolocation_summary`, and builds the indexed SQLite warehouse at `data/processed/olist.db`.

## Project Architecture

```text
flipkart-data-mining-lab/
│
├── app.py                  # 5-page SaaS analytics dashboard (Streamlit + Plotly)
├── techniques.py           # Preprocessing & 6 Data Mining algorithms
├── pyproject.toml          # Type-checker & interpreter configuration
├── requirements.txt        # Python dependencies
├── README.md               # Documentation, data dictionary & setup
├── .streamlit/
│   └── config.toml         # Clean off-white & royal blue SaaS theme
├── assets/
│   └── logo.png            # Flipkart-inspired brand icon
└── data/
    ├── loader.py           # Olist validator, joiner & SQLite warehouse builder
    ├── generate_data.py    # Archived legacy synthetic generator (unused)
    ├── raw/                # 9 original Kaggle Olist CSV files (gitignored)
    └── processed/          # Joined CSVs + indexed olist.db (gitignored)
```

## Dashboard Pages

- **A. Project Overview:** Total Orders, Total Revenue, Total Customers, Total Products, Average Order Value (AOV), state/date/currency filters, monthly revenue trend, payment distribution donut, category orders, order status distribution, top-selling products, and data dictionary.
- **B. Data Explorer:** Explore all 9 raw Olist CSVs and processed tables with search, column sorting, category/status/state/date filters, dataset dimensions, and CSV download.
- **C. Data Preprocessing:** Missing-value & duplicate audit, aggregation, random/stratified sampling, PCA dimensionality reduction, `SelectKBest` feature subset selection, feature creation, discretization & binarization, and attribute transformation (`standard`, `minmax`, `log1p`).
- **D. Data Mining Applications:** K-Means RFM Segmentation, MLxtend Apriori Rules, Decision Tree / Naive Bayes / KNN Classification (with Confusion Matrix heatmap), Monthly Sales Forecasting, VADER & TF-IDF Review Sentiment Analysis, and Z-Score Anomaly Detection.
- **E. Tools Demonstration:** Hands-on demos of Pandas, NumPy, SQLite, Scikit-learn, MLxtend, VADER, Plotly, and Streamlit using actual project data.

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

## Security & Academic Context

- **Security Hardening:** See [SECURITY.md](SECURITY.md) for read-only SQLite URI (`?mode=ro`) query guards, raw CSV filename allowlisting, and Streamlit XSRF/CORS settings.
- **Course:** Data Mining and Data Warehousing (`BCSDM504`), Dept. of CSE, Vidyavardhaka College of Engineering (VVCE), Mysuru (`2026-27`).
- **Tools Laboratory:** Page E provides 29 interactive demonstrations across 7 core tools (Pandas, SQLite, Scikit-learn, MLxtend, VADER, Plotly, and Streamlit).
