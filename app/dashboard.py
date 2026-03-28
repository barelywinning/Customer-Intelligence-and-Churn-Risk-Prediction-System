"""
app/dashboard.py
================
Streamlit dashboard for the Olist Churn Prediction project.

Run:  streamlit run app/dashboard.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import shap
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

from src.feature_engineer import get_X_y, engineer_features, FEATURE_COLS
from src.business import (
    revenue_at_risk, segment_customers,
    build_segment_summary, retention_roi,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Olist Churn Prediction",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

html, body, [class*='css'] { font-family: 'Inter', sans-serif; }

.metric-card {
    background: linear-gradient(135deg, #1e1e2e 0%, #2a2a3e 100%);
    border: 1px solid #3a3a5c;
    border-radius: 12px;
    padding: 20px 24px;
    margin: 6px 0;
    color: white;
}
.metric-card h3 { color: #a9b4d4; font-size: 0.85rem; font-weight: 400; margin: 0 0 6px 0; letter-spacing: 0.05em; text-transform: uppercase; }
.metric-card .val { font-size: 1.8rem; font-weight: 700; color: white; }
.metric-card .delta { font-size: 0.8rem; margin-top: 4px; }
.metric-card .delta.pos { color: #2ecc71; }
.metric-card .delta.neg { color: #e74c3c; }

.tier-high   { background: linear-gradient(135deg, #e74c3c22, #e74c3c11); border: 1px solid #e74c3c55; border-radius: 8px; padding: 14px; }
.tier-medium { background: linear-gradient(135deg, #f39c1222, #f39c1211); border: 1px solid #f39c1255; border-radius: 8px; padding: 14px; }
.tier-low    { background: linear-gradient(135deg, #2ecc7122, #2ecc7111); border: 1px solid #2ecc7155; border-radius: 8px; padding: 14px; }

section[data-testid="stSidebar"] { background: #0f0f1a; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { background: #1a1a2e; border-radius: 8px; color: #888; padding: 8px 18px; }
.stTabs [aria-selected="true"] { background: linear-gradient(135deg, #667eea, #764ba2) !important; color: white !important; }
</style>
""", unsafe_allow_html=True)


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE    = os.path.dirname(os.path.dirname(__file__))
PROC    = os.path.join(BASE, "data", "processed")
MODELS  = os.path.join(BASE, "models")


@st.cache_resource
def load_artifacts():
    model      = joblib.load(os.path.join(MODELS, "best_model.pkl"))
    scaler     = joblib.load(os.path.join(MODELS, "scaler.pkl"))
    feat_names = joblib.load(os.path.join(MODELS, "feature_names.pkl"))
    return model, scaler, feat_names


@st.cache_data
def load_data():
    eng = pd.read_csv(os.path.join(PROC, "customer_features.csv"))
    raw = pd.read_csv(os.path.join(PROC, "customer_features_raw.csv"))
    return eng, raw


def metric_card(label: str, value: str, delta: str = "", positive: bool = True):
    delta_class = "pos" if positive else "neg"
    delta_html  = f'<div class="delta {delta_class}">{delta}</div>' if delta else ""
    st.markdown(f"""
    <div class="metric-card">
        <h3>{label}</h3>
        <div class="val">{value}</div>
        {delta_html}
    </div>""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🛒 Olist Churn")
    st.markdown("**Brazilian E-Commerce**")
    st.markdown("---")
    st.markdown("### Navigation")
    st.markdown("""
- 📊 **Overview** — Dataset stats & RFM
- 🤖 **Model Performance** — ROC, CM, F1
- 🔍 **SHAP Explanations** — Feature importance
- 💰 **Business Impact** — Revenue & ROI
- 🔮 **Predict** — Score new customers
    """)
    st.markdown("---")
    threshold = st.slider("Churn probability threshold", 0.1, 0.9, 0.5, 0.05)
    st.caption("Change the classification threshold above.")


# ── Check artifacts exist ─────────────────────────────────────────────────────
artifacts_ready = (
    os.path.exists(os.path.join(MODELS, "best_model.pkl")) and
    os.path.exists(os.path.join(PROC,   "customer_features.csv"))
)

if not artifacts_ready:
    st.error("""
    ⚠️ **Model artefacts not found.**

    Please run the notebooks in order first:
    1. `notebooks/01_data_pipeline.ipynb`
    2. `notebooks/02_feature_engineering.ipynb`
    3. `notebooks/03_model_training.ipynb`
    4. `notebooks/04_business_analytics.ipynb`
    """)
    st.stop()

model, scaler, feat_names = load_artifacts()
eng_df, raw_df = load_data()

X, y, _, _ = get_X_y(eng_df, scale=True)
churn_proba = model.predict_proba(X)[:, 1]
churn_pred  = (churn_proba >= threshold).astype(int)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🤖 Model Performance",
    "🔍 SHAP Explanations",
    "💰 Business Impact",
    "🔮 Predict",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("📊 Dataset Overview")

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Total Customers", f"{len(raw_df):,}")
    with c2: metric_card("Churn Rate", f"{raw_df['Churn'].mean():.1%}", "Recency > 90d", False)
    with c3: metric_card("Total Revenue", f"R${raw_df['Monetary'].sum():,.0f}")
    with c4: metric_card("Avg Order Value", f"R${raw_df['AvgOrderValue'].mean():.2f}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Churn Label Distribution")
        counts = raw_df["Churn"].value_counts().rename({0: "Retained", 1: "Churned"})
        fig = px.pie(
            values=counts.values, names=counts.index,
            color=counts.index,
            color_discrete_map={"Retained": "#4e9af1", "Churned": "#e74c3c"},
            hole=0.45,
        )
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="white", showlegend=True, height=300)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("RFM Feature Distributions")
        feat_sel = st.selectbox("Select feature", ["Recency", "Frequency", "Monetary",
                                                    "AvgOrderValue", "Lifespan"])
        plot_data = raw_df[feat_sel].clip(upper=raw_df[feat_sel].quantile(0.99))
        fig = px.histogram(raw_df, x=feat_sel, color="Churn",
                           barmode="overlay", nbins=50,
                           color_discrete_map={0: "#4e9af1", 1: "#e74c3c"},
                           labels={"Churn": "Churn"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font_color="white", height=300)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Feature Summary Statistics")
    st.dataframe(raw_df[["Recency","Frequency","Monetary","AvgOrderValue","Lifespan",
                           "AvgGap","AvgFreightRatio","Churn"]]
                 .describe().round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("🤖 Model Performance")

    from sklearn.metrics import (
        precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    )

    auc = roc_auc_score(y, churn_proba)
    prec = precision_score(y, churn_pred, zero_division=0)
    rec  = recall_score(y, churn_pred, zero_division=0)
    f1   = f1_score(y, churn_pred, zero_division=0)

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("ROC-AUC",   f"{auc:.4f}")
    with c2: metric_card("Precision", f"{prec:.4f}")
    with c3: metric_card("Recall",    f"{rec:.4f}")
    with c4: metric_card("F1 Score",  f"{f1:.4f}")

    st.markdown("---")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("ROC Curve")
        fpr, tpr, _ = roc_curve(y, churn_proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={auc:.3f})",
                                 line=dict(color="#667eea", width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random",
                                 line=dict(color="gray", dash="dash")))
        fig.update_layout(xaxis_title="FPR", yaxis_title="TPR",
                           paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y, churn_pred)
        labels = ["Retained", "Churned"]
        fig = px.imshow(cm, text_auto=True, x=labels, y=labels,
                        color_continuous_scale="Blues",
                        labels=dict(x="Predicted", y="Actual"))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="white", height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Churn Probability Distribution")
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=churn_proba[y == 0], name="Retained",
                               marker_color="#4e9af1", opacity=0.7, nbinsx=50))
    fig.add_trace(go.Histogram(x=churn_proba[y == 1], name="Churned",
                               marker_color="#e74c3c", opacity=0.7, nbinsx=50))
    fig.add_vline(x=threshold, line_color="yellow", line_dash="dash",
                  annotation_text=f"Threshold={threshold}")
    fig.update_layout(barmode="overlay", xaxis_title="Churn Probability",
                       paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       font_color="white", height=350)
    st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SHAP
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.header("🔍 SHAP Feature Explanations")

    @st.cache_resource
    def compute_shap_cached(model_name):
        from src.model import compute_shap
        sv = compute_shap(model, X, X, type(model).__name__)
        return sv

    with st.spinner("Computing SHAP values…"):
        shap_vals = compute_shap_cached(type(model).__name__)

    col_a, col_b = st.columns([1.2, 1])

    with col_a:
        st.subheader("Global Feature Importance")
        fig, ax = plt.subplots(figsize=(7, 5))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        shap.plots.bar(shap_vals, show=False, ax=ax)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("white")
        ax.set_title("Mean |SHAP value|", color="white")
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_b:
        st.subheader("Individual Explanation")
        idx = st.number_input("Customer index", 0, len(X) - 1, int(churn_proba.argmax()))
        st.caption(f"Churn probability: **{churn_proba[idx]:.1%}**")
        fig, ax = plt.subplots(figsize=(6, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        shap.plots.waterfall(shap_vals[int(idx)], show=False)
        st.pyplot(plt.gcf(), use_container_width=True)
        plt.close("all")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — BUSINESS IMPACT
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.header("💰 Business Impact")

    at_risk = revenue_at_risk(raw_df, churn_pred)
    total   = raw_df["Monetary"].sum()

    c1, c2, c3 = st.columns(3)
    with c1: metric_card("Revenue at Risk",   f"R${at_risk:,.0f}", f"{at_risk/total:.1%} of total", False)
    with c2: metric_card("Predicted Churners", f"{churn_pred.sum():,}")
    with c3: metric_card("Safe Revenue",       f"R${total - at_risk:,.0f}", "Protected", True)

    st.markdown("---")
    segmented = segment_customers(raw_df, churn_proba)
    summary   = build_segment_summary(segmented)

    col_a, col_b = st.columns(2)
    tier_colors = {"High Risk": "#e74c3c", "Medium Risk": "#f39c12", "Low Risk": "#2ecc71"}

    with col_a:
        st.subheader("Customer Tier Breakdown")
        fig = px.bar(summary, x="Tier", y="Customers", color="Tier",
                     color_discrete_map=tier_colors, text="Customers")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white", showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)

    with col_b:
        st.subheader("Revenue by Tier")
        fig = px.bar(summary, x="Tier", y="TotalRevenue", color="Tier",
                     color_discrete_map=tier_colors,
                     text=summary["TotalRevenue"].apply(lambda v: f"R${v:,.0f}"))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           font_color="white", showlegend=False, height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("📈 Retention ROI Calculator")
    col1, col2 = st.columns(2)
    with col1:
        cost_per = st.slider("Intervention cost per customer (R$)", 1, 50, 10)
        ret_rate = st.slider("Estimated retention rate", 0.05, 0.50, 0.20, 0.05)
    high_risk_rev = segmented[segmented["Tier"] == "High Risk"]["Monetary"].sum()
    n_targeted    = int((segmented["Tier"] == "High Risk").sum())
    roi = retention_roi(high_risk_rev, cost_per, n_targeted, ret_rate)

    with col2:
        st.markdown("**Scenario Results (High Risk tier):**")
        c1, c2 = st.columns(2)
        with c1:
            metric_card("Revenue Saved",  f"R${roi['saved_revenue']:,.0f}")
            metric_card("Campaign Cost",  f"R${roi['total_cost']:,.0f}")
        with c2:
            metric_card("Net ROI",        f"R${roi['net_roi']:,.0f}", positive=roi["net_roi"] > 0)
            metric_card("ROI Ratio",      f"{roi['roi_ratio']:.1f}×", positive=roi["roi_ratio"] > 0)

    st.markdown("---")
    st.subheader("Customer Segment Table")
    st.dataframe(
        segmented[["CustomerID", "Recency", "Frequency", "Monetary",
                   "ChurnProba", "Tier"]]
        .sort_values("ChurnProba", ascending=False)
        .reset_index(drop=True)
        .head(200),
        use_container_width=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.header("🔮 Predict Churn for New Customers")
    st.markdown("Upload a CSV with the same columns as `customer_features_raw.csv` to score new customers.")

    template_cols = ["CustomerID"] + FEATURE_COLS
    template_df = pd.DataFrame(columns=template_cols)
    st.download_button(
        "⬇️ Download template CSV",
        data=template_df.to_csv(index=False),
        file_name="churn_prediction_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
    if uploaded:
        try:
            new_df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(new_df):,} customers")
            new_eng = engineer_features(new_df)
            new_X, _, _, _ = get_X_y(new_eng, scale=True)
            new_proba = model.predict_proba(new_X)[:, 1]
            new_pred  = (new_proba >= threshold).astype(int)

            result_df = new_df[["CustomerID"]].copy() if "CustomerID" in new_df.columns else new_df.head(0).copy()
            result_df["ChurnProbability"] = new_proba.round(4)
            result_df["Prediction"]       = np.where(new_pred == 1, "⚠️ Churner", "✅ Retained")
            result_df["Tier"] = pd.cut(
                new_proba,
                bins=[-0.001, 0.40, 0.70, 1.001],
                labels=["Low Risk", "Medium Risk", "High Risk"],
            )
            result_df = result_df.sort_values("ChurnProbability", ascending=False)

            st.dataframe(result_df, use_container_width=True)

            fig = px.histogram(result_df, x="ChurnProbability", color="Prediction",
                               nbins=40, barmode="overlay",
                               color_discrete_map={"⚠️ Churner": "#e74c3c", "✅ Retained": "#4e9af1"})
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font_color="white")
            st.plotly_chart(fig, use_container_width=True)

            st.download_button(
                "⬇️ Download predictions CSV",
                data=result_df.to_csv(index=False),
                file_name="churn_predictions.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.error(f"Error: {e}")

    else:
        st.info("👆 Upload a CSV above to get started. Or explore the other tabs to see model results on the training dataset.")
