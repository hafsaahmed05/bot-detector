"""
predict.py
Score new accounts using the trained model.

Usage (CLI):
    python predict.py --input data/raw/twitter_bot_dataset.csv --output results.csv

Usage (as a module):
    from predict import load_artifacts, score_dataframe, score_one
"""

import argparse
import joblib
import pandas as pd

from config import MODEL_PATH, TFIDF_PATH, BOT_THRESHOLD
from data_loader import load_raw
from features import build_full_feature_matrix


# ── Load saved artifacts ───────────────────────────────────────────────────────

def load_artifacts():
    model      = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(TFIDF_PATH)
    return model, vectorizer


# ── Score a full DataFrame ─────────────────────────────────────────────────────

def score_dataframe(df: pd.DataFrame, model, vectorizer) -> pd.DataFrame:
    """
    Takes a cleaned DataFrame (same columns as training data).
    Returns the DataFrame with two new columns:
      - bot_probability  (float 0–1)
      - bot_prediction   (0 or 1)
      - bot_label        ("BOT" or "HUMAN")
    """
    X, _, _ = build_full_feature_matrix(df, vectorizer=vectorizer, fit=False)
    probs    = model.predict_proba(X)[:, 1]
    preds    = (probs >= BOT_THRESHOLD).astype(int)

    out = df.copy()
    out["bot_probability"] = probs.round(4)
    out["bot_prediction"]  = preds
    out["bot_label"]       = ["BOT" if p == 1 else "HUMAN" for p in preds]
    return out


# ── Score a single account dict ────────────────────────────────────────────────

def score_one(account: dict, model, vectorizer) -> dict:
    """
    Score a single account passed as a plain dict.
    Keys should match the column names in config.py.
    """
    df  = pd.DataFrame([account])
    out = score_dataframe(df, model, vectorizer)

    return {
        "bot_probability": float(out["bot_probability"].iloc[0]),
        "bot_prediction":  int(out["bot_prediction"].iloc[0]),
        "label":           out["bot_label"].iloc[0],
    }


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Score Twitter accounts for bot probability")
    parser.add_argument("--input",  required=True, help="Path to input CSV")
    parser.add_argument("--output", default="results.csv", help="Path to output CSV")
    args = parser.parse_args()

    print("[predict] Loading model artifacts...")
    model, vectorizer = load_artifacts()

    print(f"[predict] Loading input from {args.input}...")
    df = load_raw(args.input)

    print(f"[predict] Scoring {len(df):,} accounts...")
    results = score_dataframe(df, model, vectorizer)

    # Only save useful columns + scores
    save_cols = [
        "screen_name", "followers_count", "friends_count",
        "statuses_count", "average_tweets_per_day", "account_age_days",
        "verified", "account_type",
        "bot_probability", "bot_prediction", "bot_label"
    ]
    save_cols = [c for c in save_cols if c in results.columns]
    results[save_cols].to_csv(args.output, index=False)
    print(f"[predict] Results saved → {args.output}")

    # Summary
    n_bots   = results["bot_prediction"].sum()
    n_humans = len(results) - n_bots
    print(f"\n  Predicted bots:   {n_bots:,}")
    print(f"  Predicted humans: {n_humans:,}")
    print(f"  Bot rate:         {n_bots / len(results):.1%}")

    # Accuracy if labels are available
    if "label" in results.columns:
        correct = (results["bot_prediction"] == results["label"]).sum()
        print(f"  Accuracy:         {correct / len(results):.1%}")


if __name__ == "__main__":
    main()