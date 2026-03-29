"""
train.py
Full training pipeline for the airt-ml/twitter-human-bots dataset.
"""

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    ConfusionMatrixDisplay, RocCurveDisplay
)
from xgboost import XGBClassifier

from config import (
    RAW_CSV, MODEL_PATH, TFIDF_PATH, FEATURES_PATH,
    TEST_SIZE, RANDOM_STATE, XGB_PARAMS, FIG_DIR
)
from data_loader import load_raw
from features import build_full_feature_matrix


def train():
    # ── 1. Load ───────────────────────────────────────────────────────────────
    df = load_raw(RAW_CSV)
    X, vectorizer, tab_names = build_full_feature_matrix(df, fit=True)
    y = df["label"].values

    # ── 2. Drop zero-variance tabular features ────────────────────────────────
    DEAD_FEATURES = []  # add names here if any show 100% zeros in notebook
    dead_idx  = [tab_names.index(f) for f in DEAD_FEATURES if f in tab_names]
    keep_idx  = [i for i in range(X.shape[1]) if i not in dead_idx]
    X         = X[:, keep_idx]
    kept_tabs = [n for n in tab_names if n not in DEAD_FEATURES]
    tfidf_names    = [f"tfidf_{t}" for t in vectorizer.get_feature_names_out()]
    all_feat_names = kept_tabs + tfidf_names
    print(f"[train] Feature matrix: {X.shape}")

    # ── 3. Split ──────────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[train] Train: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}")

    # ── 4. Class balance check ────────────────────────────────────────────────
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    print(f"[train] scale_pos_weight: {scale_pos_weight:.3f}")

    # ── 5. Train XGBoost ──────────────────────────────────────────────────────
    print("[train] Training XGBoost...")
    model = XGBClassifier(**XGB_PARAMS, scale_pos_weight=scale_pos_weight)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50
    )

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)

    print("\n" + "="*55)
    print("EVALUATION")
    print("="*55)
    print(classification_report(y_test, y_pred, target_names=["Human", "Bot"]))
    print(f"AUC-ROC: {auc:.4f}")

    # ── 7. Plots ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["Human", "Bot"], ax=axes[0]
    )
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[1])
    axes[1].set_title(f"ROC Curve (AUC = {auc:.3f})")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "train_evaluation.png", dpi=120)
    print(f"[train] Saved → {FIG_DIR / 'train_evaluation.png'}")

    # Feature importance
    importances = model.feature_importances_
    imp_df = pd.DataFrame({
        "feature":    all_feat_names[:len(importances)],
        "importance": importances
    }).sort_values("importance", ascending=False)

    print("\nTop 20 features:")
    print(imp_df.head(20).to_string(index=False))

    fig2, ax2 = plt.subplots(figsize=(8, 7))
    imp_df.head(20).sort_values("importance").plot(
        kind="barh", x="feature", y="importance", ax=ax2, legend=False
    )
    ax2.set_title("Top 20 Feature Importances")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=120)
    print(f"[train] Saved → {FIG_DIR / 'feature_importance.png'}")

    # ── 8. Save artifacts ─────────────────────────────────────────────────────
    joblib.dump(model,          MODEL_PATH)
    joblib.dump(vectorizer,     TFIDF_PATH)
    joblib.dump(all_feat_names, FEATURES_PATH)
    print(f"\n[train] Model     → {MODEL_PATH}")
    print(f"[train] Vectorizer → {TFIDF_PATH}")
    print(f"[train] Features   → {FEATURES_PATH}")


if __name__ == "__main__":
    train()