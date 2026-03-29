"""
data_loader.py
Load and validate the airt-ml/twitter-human-bots dataset.
Label column is "account_type" with values "bot" / "human".
"""

import pandas as pd
from pathlib import Path
from config import (
    COL_CREATED_AT, COL_DEFAULT_PROF, COL_DEFAULT_IMG,
    COL_FAVOURITES, COL_FOLLOWERS, COL_FRIENDS, COL_GEO,
    COL_STATUSES, COL_VERIFIED, COL_AVG_TWEETS, COL_AGE_DAYS,
    COL_LABEL, COL_DESCRIPTION, COL_SCREEN_NAME, COL_LOCATION
)

EXPECTED_COLUMNS = [
    COL_CREATED_AT, COL_DEFAULT_PROF, COL_DEFAULT_IMG,
    COL_DESCRIPTION, COL_FAVOURITES, COL_FOLLOWERS, COL_FRIENDS,
    COL_GEO, COL_STATUSES, COL_VERIFIED, COL_AVG_TWEETS,
    COL_AGE_DAYS, COL_LABEL, COL_SCREEN_NAME, COL_LOCATION
]

BOOL_COLS = [
    COL_DEFAULT_PROF, COL_DEFAULT_IMG, COL_GEO, COL_VERIFIED
]

NUMERIC_COLS = [
    COL_FAVOURITES, COL_FOLLOWERS, COL_FRIENDS,
    COL_STATUSES, COL_AVG_TWEETS, COL_AGE_DAYS
]


def _parse_bool(series: pd.Series) -> pd.Series:
    """Convert TRUE/FALSE strings or booleans to int."""
    if series.dtype == object:
        return series.str.upper().map({"TRUE": 1, "FALSE": 0}).fillna(0).astype(int)
    return series.fillna(0).astype(int)


def load_raw(path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    print(f"[data_loader] Loaded {len(df):,} rows from {path}")

    # ── Column check ──────────────────────────────────────────────────────────
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # ── Parse dates ───────────────────────────────────────────────────────────
    df[COL_CREATED_AT] = pd.to_datetime(df[COL_CREATED_AT], errors="coerce")

    # ── Numeric columns ───────────────────────────────────────────────────────
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ── Boolean columns ───────────────────────────────────────────────────────
    for col in BOOL_COLS:
        df[col] = _parse_bool(df[col])

    # ── Encode label: bot=1, human=0 ─────────────────────────────────────────
    before = len(df)
    df = df.dropna(subset=[COL_LABEL])
    df["label"] = (df[COL_LABEL].str.lower().str.strip() == "bot").astype(int)
    print(f"[data_loader] Dropped {before - len(df)} rows with missing labels")

    # ── Class balance ─────────────────────────────────────────────────────────
    counts = df["label"].value_counts()
    print(f"[data_loader] Humans: {counts.get(0, 0):,}  Bots: {counts.get(1, 0):,}")

    # ── Drop unused columns ───────────────────────────────────────────────────
    UNUSED_COLS = [
        "lang", "profile_background_image_url",
        "profile_image_url", "id", "Unnamed: 0"
    ]
    df = df.drop(columns=[c for c in UNUSED_COLS if c in df.columns])

    return df


if __name__ == "__main__":
    from config import RAW_CSV
    df = load_raw(RAW_CSV)
    print(df[["screen_name", "followers_count", "average_tweets_per_day",
              "account_type", "label"]].head(10))