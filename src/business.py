"""
src/business.py
===============
Business impact calculations for churn predictions.
"""

import pandas as pd
import numpy as np


def revenue_at_risk(customer_df: pd.DataFrame,
                    y_pred: pd.Series | np.ndarray) -> float:
    """Total Monetary value of customers predicted to churn."""
    churners = customer_df[y_pred == 1]
    return churners["Monetary"].sum()


def segment_customers(customer_df: pd.DataFrame,
                      churn_proba: np.ndarray) -> pd.DataFrame:
    """
    Assign retention tier based on churn probability.

    Tiers:
        High Risk   : proba >= 0.70
        Medium Risk : proba >= 0.40
        Low Risk    : proba <  0.40
    """
    df = customer_df.copy()
    df["ChurnProba"] = churn_proba
    df["Tier"] = pd.cut(
        df["ChurnProba"],
        bins=[-0.001, 0.40, 0.70, 1.001],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    return df


def build_segment_summary(segmented_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise count, revenue, and avg monetary by tier."""
    summary = (
        segmented_df.groupby("Tier", observed=False)
        .agg(
            Customers=("CustomerID", "count"),
            TotalRevenue=("Monetary", "sum"),
            AvgMonetary=("Monetary", "mean"),
            AvgChurnProba=("ChurnProba", "mean"),
        )
        .reset_index()
    )
    summary["TotalRevenue"] = summary["TotalRevenue"].round(2)
    summary["AvgMonetary"]  = summary["AvgMonetary"].round(2)
    summary["AvgChurnProba"] = summary["AvgChurnProba"].round(3)
    return summary


def retention_roi(
    at_risk_revenue: float,
    intervention_cost_per_customer: float,
    n_customers_targeted: int,
    retention_rate: float = 0.20,
) -> dict:
    """
    Simple retention ROI model.

    Parameters
    ----------
    at_risk_revenue              : total revenue from churning customers
    intervention_cost_per_customer : e.g. coupon cost = $5
    n_customers_targeted          : how many churners you target
    retention_rate                : fraction you actually retain (default 20%)

    Returns
    -------
    dict with saved_revenue, total_cost, net_roi, roi_ratio
    """
    saved_revenue = at_risk_revenue * retention_rate
    total_cost    = intervention_cost_per_customer * n_customers_targeted
    net_roi       = saved_revenue - total_cost
    roi_ratio     = (net_roi / total_cost) if total_cost > 0 else float("inf")

    return {
        "saved_revenue":  round(saved_revenue, 2),
        "total_cost":     round(total_cost, 2),
        "net_roi":        round(net_roi, 2),
        "roi_ratio":      round(roi_ratio, 2),
    }
