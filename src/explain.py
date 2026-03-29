"""
explain.py
SHAP-based explainability for the bot detector model.
Run this after training to understand what drives predictions.

Usage:
    python explain.py
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from config import RAW_CSV, MODEL_PATH, TFIDF_PATH, FEATURES_PATH, COL_BOT_LABEL
from data_loader import load_raw
from features import build_full_feature_matrix


def explain_global(n_samples: int = 500):
    """
    Global SHAP summary — which features matter most overall.
    Samples n_samples rows from the dataset for speed.
    """
    print("[explain] Loading artifacts and data...")
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(TFIDF_PATH)
    feat_names = joblib.load(FEATURES_PATH)

    df = load_raw(RAW_CSV)

    # Sample for speed (SHAP on full dataset can be slow)
    sample = df.sample(n=min(n_samples, len(df)), random_state=42)
    X, _, _ = build_full_feature_matrix(sample, vectorizer=vectorizer, fit=False)
    X_dense  = X.toarray()

    print("[explain] Computing SHAP values (this may take a minute)...")
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_dense)

    # Summary bar plot
    plt.figure()
    shap.summary_plot(
        shap_values, X_dense,
        feature_names=feat_names,
        plot_type="bar",
        max_display=20,
        show=False
    )
    plt.title("Global Feature Importance (SHAP)")
    plt.tight_layout()
    plt.savefig("models/shap_global_bar.png", dpi=120)
    print("[explain] Saved → models/shap_global_bar.png")

    # Beeswarm (shows direction of effect)
    plt.figure()
    shap.summary_plot(
        shap_values, X_dense,
        feature_names=feat_names,
        max_display=20,
        show=False
    )
    plt.title("SHAP Beeswarm — Feature Direction & Magnitude")
    plt.tight_layout()
    plt.savefig("models/shap_beeswarm.png", dpi=120)
    print("[explain] Saved → models/shap_beeswarm.png")

    return shap_values, feat_names


def explain_single(account_idx: int = 0):
    """
    Local SHAP explanation for a single account —
    shows exactly why the model gave this account its bot score.
    """
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(TFIDF_PATH)
    feat_names = joblib.load(FEATURES_PATH)

    df   = load_raw(RAW_CSV)
    row  = df.iloc[[account_idx]]
    X, _, _ = build_full_feature_matrix(row, vectorizer=vectorizer, fit=False)
    X_dense  = X.toarray()

    prob = model.predict_proba(X_dense)[0][1]
    print(f"\n[explain] Account index {account_idx}")
    print(f"  Bot probability: {prob:.3f}  →  {'BOT' if prob >= 0.5 else 'HUMAN'}")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_dense)

    # Waterfall plot — best for single-instance explanation
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values[0],
            base_values=explainer.expected_value,
            data=X_dense[0],
            feature_names=feat_names
        ),
        show=False
    )
    plt.title(f"Account {account_idx} — Why it scored {prob:.2f}")
    plt.tight_layout()
    plt.savefig(f"models/shap_account_{account_idx}.png", dpi=120, bbox_inches="tight")
    print(f"[explain] Saved → models/shap_account_{account_idx}.png")


if __name__ == "__main__":
    explain_global(n_samples=500)
    explain_single(account_idx=0)
    explain_single(account_idx=1)
