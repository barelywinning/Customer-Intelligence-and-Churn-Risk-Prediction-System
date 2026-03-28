"""
src/feature_engineer.py
========================
Transforms raw customer-level features for ML.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ── columns used for ML ──────────────────────────────────────────────────────
FEATURE_COLS = [
    # "Recency" intentionally excluded — Churn is defined as Recency > 90,
    # keeping it would be direct target leakage (AUC trivially = 1.0).
    "Frequency",
    "Monetary",
    "AvgOrderValue",
    "Lifespan",
    "AvgGap",
    "AvgFreightRatio",
    "AvgDeliveryDays",
    "UniqueCategoriesOrdered",
    "AvgInstallments",
]

LOG_TRANSFORM_COLS = ["Monetary", "Frequency", "AvgOrderValue", "Lifespan"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all feature transformations in-place.

    Steps:
    1. Cap extreme outliers at 99th percentile
    2. Log-transform right-skewed columns
    3. Fill remaining NaNs with 0

    Returns the transformed DataFrame (same object).
    """
    df = df.copy()

    # ── 1. Cap outliers ──────────────────────────────────────────────────────
    for col in FEATURE_COLS:
        if col in df.columns:
            cap = df[col].quantile(0.99)
            df[col] = df[col].clip(upper=cap)

    # ── 2. Log-transform skewed cols ─────────────────────────────────────────
    for col in LOG_TRANSFORM_COLS:
        if col in df.columns:
            df[col] = np.log1p(df[col].clip(lower=0))

    # ── 3. Fill NaN ───────────────────────────────────────────────────────────
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

    return df


def get_X_y(df: pd.DataFrame, scale: bool = True):
    """
    Extract feature matrix X and target y.

    Returns
    -------
    X : pd.DataFrame   (scaled if scale=True)
    y : pd.Series
    scaler : StandardScaler | None
    feature_names : list[str]
    """
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].copy()
    y = df["Churn"]

    scaler = None
    if scale:
        scaler = StandardScaler()
        X[available] = scaler.fit_transform(X[available])

    return X, y, scaler, available
