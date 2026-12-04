# Data Mining Tools

An interactive e-commerce Data Mining workbench (inspired by Flipkart) built with **Streamlit**, **Pandas**, **NumPy**, **Altair**, and **SQLite**.

## Project Structure

```text
flipkart-data-mining-lab/
│
├── app.py                  # Interactive Streamlit dashboard
├── techniques.py           # Data mining algorithms (NumPy/Pandas/SQLite)
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── data/
│   ├── generate_data.py    # Synthetic Flipkart dataset & SQLite DB generator
│   ├── customers.csv
│   ├── transactions.csv
│   ├── products.csv
│   ├── monthly_sales.csv
│   ├── reviews.csv
│   └── flipkart.db
│
└── assets/
    └── logo.png
```

## Implemented Techniques

1. **Overview & Preprocessing**: Missing-value audit, median imputation, duplicate removal, and category revenue analysis.
2. **RFM & K-Means++ Clustering**: Customer segmentation on Recency, Frequency, and Monetary value with Silhouette Score & Inertia.
3. **Market Basket Analysis (Apriori)**: Frequent itemset mining and association rules ranked by Support, Confidence, Lift, and Leverage.
4. **Buyer Classification**: Predict High-Value Buyers using **Decision Tree (CART)**, **Gaussian Naive Bayes**, and **K-Nearest Neighbors (KNN)** with confusion matrix and feature importances.
5. **Sales Forecasting**: Monthly revenue forecasting via Linear Trend, Moving Average, and Simple Exponential Smoothing.
6. **Review Sentiment & Text Mining**: Lexicon polarity scoring and TF-IDF keyword extraction.
7. **Anomaly Detection**: Z-Score outlier detection across order quantity, discount, and transaction amount.
8. **SQL Warehouse Explorer**: Read-only analytical SQL queries against `data/flipkart.db`.

## Quick Start

```bash
cd flipkart-data-mining-lab
pip install -r requirements.txt

# (Optional) Regenerate synthetic datasets and flipkart.db
python3 data/generate_data.py

# Launch the interactive dashboard
streamlit run app.py
```
