"""
src/data_loader.py
==================
Loads and merges all Olist tables into a single order-level DataFrame.
"""

import os
import pandas as pd

# ── canonical CSV filenames (as Kaggle ships them) ──────────────────────────
FILE_MAP = {
    "orders":    "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "items":     "olist_order_items_dataset.csv",
    "payments":  "olist_order_payments_dataset.csv",
    "products":  "olist_products_dataset.csv",
    "reviews":   "olist_order_reviews_dataset.csv",
    "sellers":   "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "translation": "product_category_name_translation.csv",
}


def load_raw(raw_dir: str) -> dict[str, pd.DataFrame]:
    """Load all Olist CSVs from raw_dir. Returns a dict of DataFrames."""
    tables = {}
    for key, fname in FILE_MAP.items():
        fpath = os.path.join(raw_dir, fname)
        if os.path.exists(fpath):
            tables[key] = pd.read_csv(fpath)
            print(f"  ✅ Loaded {key:12s} → {tables[key].shape}")
        else:
            print(f"  ⚠️  Missing {fname} (skipping)")
    return tables


def build_order_level(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Merge tables into one order-level DataFrame.

    Relationships followed:
        customers.customer_id → orders.customer_id
        orders.order_id       → payments.order_id   (aggregated: sum payment_value)
        orders.order_id       → items.order_id       (aggregated: sum price+freight, count items)
        items.product_id      → products.product_id  → translation (English category name)
    """
    orders    = tables["orders"].copy()
    customers = tables["customers"].copy()
    payments  = tables["payments"].copy()
    items     = tables["items"].copy()

    # ── datetime parsing ────────────────────────────────────────────────────
    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    orders["order_delivered_customer_date"] = pd.to_datetime(
        orders["order_delivered_customer_date"], errors="coerce"
    )

    # ── keep only delivered orders ──────────────────────────────────────────
    orders = orders[orders["order_status"] == "delivered"].copy()

    # ── aggregate payments per order ────────────────────────────────────────
    pay_agg = (
        payments.groupby("order_id")
        .agg(payment_value=("payment_value", "sum"),
             payment_installments=("payment_installments", "mean"))
        .reset_index()
    )

    # ── aggregate items per order ───────────────────────────────────────────
    item_agg = (
        items.groupby("order_id")
        .agg(
            num_items=("order_item_id", "count"),
            total_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
        )
        .reset_index()
    )
    item_agg["freight_ratio"] = (
        item_agg["total_freight"] / (item_agg["total_price"] + 1e-6)
    )

    # ── most common product category per order ──────────────────────────────
    products = tables.get("products")
    translation = tables.get("translation")
    if products is not None and translation is not None:
        products = products.merge(
            translation.rename(columns={
                "product_category_name": "product_category_name",
                "product_category_name_english": "category_en"
            }),
            on="product_category_name",
            how="left",
        )
        items_cat = items.merge(
            products[["product_id", "category_en"]],
            on="product_id",
            how="left",
        )
        top_cat = (
            items_cat.groupby("order_id")["category_en"]
            .agg(lambda x: x.dropna().mode().iloc[0] if x.notna().any() else "unknown")
            .reset_index()
            .rename(columns={"category_en": "top_category"})
        )
    else:
        top_cat = None

    # ── merge chain ─────────────────────────────────────────────────────────
    df = orders.merge(customers[["customer_id", "customer_unique_id",
                                  "customer_city", "customer_state"]],
                      on="customer_id", how="left")
    df = df.merge(pay_agg,  on="order_id", how="left")
    df = df.merge(item_agg, on="order_id", how="left")
    if top_cat is not None:
        df = df.merge(top_cat, on="order_id", how="left")

    # ── delivery time (hours) ───────────────────────────────────────────────
    df["delivery_days"] = (
        df["order_delivered_customer_date"] - df["order_purchase_timestamp"]
    ).dt.days

    print(f"\n✅ Order-level DataFrame: {df.shape}")
    return df


def build_customer_level(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate order-level DataFrame to customer level.
    Features:
        Recency, Frequency, Monetary, AvgOrderValue, Lifespan,
        AvgGap, AvgFreightRatio, AvgDeliveryDays,
        UniqueCategoriesOrdered, AvgInstallments
    """
    snapshot = df["order_purchase_timestamp"].max() + pd.Timedelta(days=1)

    # ── sort for gap calculation ────────────────────────────────────────────
    df = df.sort_values(["customer_unique_id", "order_purchase_timestamp"])
    df["inter_purchase_gap"] = (
        df.groupby("customer_unique_id")["order_purchase_timestamp"]
        .diff()
        .dt.days
    )

    grp = df.groupby("customer_unique_id")

    rfm = grp.agg(
        Recency=("order_purchase_timestamp",
                 lambda x: (snapshot - x.max()).days),
        Frequency=("order_id", "count"),
        Monetary=("payment_value", "sum"),
        AvgOrderValue=("payment_value", "mean"),
        Lifespan=(
            "order_purchase_timestamp",
            lambda x: (x.max() - x.min()).days,
        ),
        AvgGap=("inter_purchase_gap", "mean"),
        AvgFreightRatio=("freight_ratio", "mean"),
        AvgDeliveryDays=("delivery_days", "mean"),
        AvgInstallments=("payment_installments", "mean"),
    ).reset_index().rename(columns={"customer_unique_id": "CustomerID"})

    # ── unique categories ordered ───────────────────────────────────────────
    if "top_category" in df.columns:
        cat_counts = (
            df.groupby("customer_unique_id")["top_category"]
            .nunique()
            .reset_index()
            .rename(columns={"customer_unique_id": "CustomerID",
                              "top_category": "UniqueCategoriesOrdered"})
        )
        rfm = rfm.merge(cat_counts, on="CustomerID", how="left")
    else:
        rfm["UniqueCategoriesOrdered"] = 1

    # ── churn label ─────────────────────────────────────────────────────────
    rfm["Churn"] = (rfm["Recency"] > 90).astype(int)

    # ── fill NaNs (single-order customers have no gap/lifespan) ───────────
    rfm["AvgGap"] = rfm["AvgGap"].fillna(0)
    rfm["Lifespan"] = rfm["Lifespan"].fillna(0)

    print(f"\n✅ Customer-level DataFrame: {rfm.shape}")
    print(f"   Churn rate: {rfm['Churn'].mean():.1%}")
    return rfm
