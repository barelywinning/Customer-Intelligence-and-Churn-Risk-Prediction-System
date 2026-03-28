"""
src/model.py
============
Train, evaluate, and save churn prediction models.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    ConfusionMatrixDisplay,
)
from xgboost import XGBClassifier


# ── model registry ────────────────────────────────────────────────────────────
def get_models() -> dict:
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            eval_metric="logloss", random_state=42,
            use_label_encoder=False, n_jobs=-1
        ),
    }


PARAM_GRIDS = {
    "RandomForest": {
        "n_estimators": [100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5],
    },
    "XGBoost": {
        "n_estimators": [100, 200],
        "max_depth": [3, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
    },
}


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=random_state)


def tune_model(name: str, model, X_train, y_train):
    """Run GridSearchCV if param grid exists; otherwise return model as-is."""
    if name not in PARAM_GRIDS:
        return model
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    gs = GridSearchCV(model, PARAM_GRIDS[name], cv=cv,
                      scoring="roc_auc", n_jobs=-1, verbose=0)
    gs.fit(X_train, y_train)
    print(f"   Best params ({name}): {gs.best_params_}")
    print(f"   CV ROC-AUC:          {gs.best_score_:.4f}")
    return gs.best_estimator_


def evaluate(name: str, model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    auc     = roc_auc_score(y_test, y_proba)

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=["Retained", "Churned"]))
    print(f"  ROC-AUC : {auc:.4f}")

    return {
        "name":    name,
        "model":   model,
        "y_pred":  y_pred,
        "y_proba": y_proba,
        "auc":     auc,
    }


def plot_roc_curves(results: list[dict], y_test, save_path: str = None):
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
        ax.plot(fpr, tpr, lw=2, label=f"{r['name']} (AUC={r['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Churn Prediction")
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_confusion_matrix(result: dict, y_test, save_path: str = None):
    cm = confusion_matrix(y_test, result["y_pred"])
    fig, ax = plt.subplots(figsize=(5, 4))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Retained", "Churned"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {result['name']}")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def compute_shap(model, X_train, X_test, model_name: str,
                 max_samples: int = 200) -> shap.Explanation:
    """Compute SHAP values. Uses TreeExplainer for tree models, Linear for LR.

    max_samples caps the rows passed to the explainer — SHAP is for
    visualisation so 200 rows is more than enough and runs in seconds.
    """
    # Subsample for speed — full X_test can take 10+ minutes
    if len(X_test) > max_samples:
        X_explain = X_test.sample(max_samples, random_state=42)
    else:
        X_explain = X_test

    if model_name == "LogisticRegression":
        explainer = shap.LinearExplainer(model, X_train)
    else:
        explainer = shap.TreeExplainer(model)

    shap_values = explainer(X_explain)

    # If multi-output (binary classifiers return shape [n_samples, n_features, 2]),
    # slice to class 1 (churn) so plots receive a 2-D Explanation object.
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    return shap_values


def save_model(model, path: str):
    joblib.dump(model, path)
    print(f"✅ Model saved → {path}")


def load_model(path: str):
    return joblib.load(path)
