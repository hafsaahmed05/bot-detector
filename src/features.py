"""
features.py
Feature engineering for the airt-ml/twitter-human-bots dataset.
This dataset has rich account-level features — no tweet text,
but description (bio) text gives us an NLP signal.
"""

import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import hstack, csr_matrix

from config import (
    COL_FOLLOWERS, COL_FRIENDS, COL_STATUSES, COL_FAVOURITES,
    COL_AVG_TWEETS, COL_AGE_DAYS, COL_VERIFIED, COL_DEFAULT_PROF,
    COL_DEFAULT_IMG, COL_GEO, COL_SCREEN_NAME, COL_DESCRIPTION,
    COL_LOCATION, COL_CREATED_AT,
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE
)


# ── Text helpers ───────────────────────────────────────────────────────────────

def username_digit_ratio(name: str) -> float:
    name = str(name)
    if not name:
        return 0.0
    return sum(c.isdigit() for c in name) / len(name)

def username_underscore_count(name: str) -> int:
    return str(name).count("_")

def desc_has_url(text: str) -> int:
    return int(bool(re.search(r"http[s]?://\S+", str(text))))

def desc_has_mention(text: str) -> int:
    return int(bool(re.search(r"@\w+", str(text))))

def desc_has_hashtag(text: str) -> int:
    return int(bool(re.search(r"#\w+", str(text))))


# ── Tabular features ───────────────────────────────────────────────────────────

def build_tabular_features(df: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=df.index)

    # ── Raw counts (direct signal) ─────────────────────────────────────────
    feats["followers_count"]      = df[COL_FOLLOWERS].fillna(0)
    feats["friends_count"]        = df[COL_FRIENDS].fillna(0)
    feats["statuses_count"]       = df[COL_STATUSES].fillna(0)
    feats["favourites_count"]     = df[COL_FAVOURITES].fillna(0)
    feats["average_tweets_per_day"] = df[COL_AVG_TWEETS].fillna(0)
    feats["account_age_days"]     = df[COL_AGE_DAYS].fillna(0)

    # ── Boolean account flags (very strong bot signals) ────────────────────
    feats["verified"]             = df[COL_VERIFIED].fillna(0).astype(int)
    feats["default_profile"]      = df[COL_DEFAULT_PROF].fillna(0).astype(int)
    feats["default_profile_image"]= df[COL_DEFAULT_IMG].fillna(0).astype(int)
    feats["geo_enabled"]          = df[COL_GEO].fillna(0).astype(int)

    # ── Ratio features ─────────────────────────────────────────────────────
    # Bots often follow many but have few followers (high friends/followers)
    feats["friends_to_followers"] = (
        df[COL_FRIENDS] / (df[COL_FOLLOWERS] + 1)
    ).fillna(0)

    # Bots tweet a lot relative to how long they've existed
    feats["tweets_per_day_ratio"] = (
        df[COL_STATUSES] / (df[COL_AGE_DAYS] + 1)
    ).fillna(0)

    # Bots rarely favourite anything — they just post
    feats["favourites_per_day"] = (
        df[COL_FAVOURITES] / (df[COL_AGE_DAYS] + 1)
    ).fillna(0)

    # Follower to following ratio — bots often have extreme values
    feats["followers_to_friends"] = (
        df[COL_FOLLOWERS] / (df[COL_FRIENDS] + 1)
    ).fillna(0)

    # ── Username features ──────────────────────────────────────────────────
    names = df[COL_SCREEN_NAME].fillna("").astype(str)
    feats["username_length"]        = names.str.len()
    feats["username_digit_ratio"]   = names.apply(username_digit_ratio)
    feats["username_underscore"]    = names.apply(username_underscore_count)

    # ── Description (bio) features ─────────────────────────────────────────
    desc = df[COL_DESCRIPTION].fillna("").astype(str)
    feats["desc_length"]      = desc.str.len()
    feats["desc_word_count"]  = desc.str.split().str.len().fillna(0)
    feats["desc_has_url"]     = desc.apply(desc_has_url)
    feats["desc_has_mention"] = desc.apply(desc_has_mention)
    feats["desc_has_hashtag"] = desc.apply(desc_has_hashtag)
    feats["desc_is_empty"]    = (desc.str.strip() == "").astype(int)

    # ── Location features ──────────────────────────────────────────────────
    loc = df[COL_LOCATION].fillna("").astype(str)
    feats["has_location"]     = (loc.str.strip().str.lower() != "unknown").astype(int)
    feats["location_length"]  = loc.str.len()

    # ── Time features ──────────────────────────────────────────────────────
    created = pd.to_datetime(df[COL_CREATED_AT], errors="coerce")
    feats["created_hour"] = created.dt.hour.fillna(-1)
    feats["created_dow"]  = created.dt.dayofweek.fillna(-1)
    feats["created_year"] = created.dt.year.fillna(0)

    return feats.fillna(0)


# ── TF-IDF on bio descriptions ─────────────────────────────────────────────────

def fit_tfidf(texts: pd.Series):
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        ngram_range=TFIDF_NGRAM_RANGE,
        stop_words="english",
        sublinear_tf=True,
    )
    X_text = vectorizer.fit_transform(texts.fillna("").astype(str))
    print(f"[features] TF-IDF matrix: {X_text.shape}")
    return X_text, vectorizer


def transform_tfidf(texts: pd.Series, vectorizer):
    return vectorizer.transform(texts.fillna("").astype(str))


# ── Full feature matrix ────────────────────────────────────────────────────────

def build_full_feature_matrix(df, vectorizer=None, fit=True):
    tab      = build_tabular_features(df)
    tab_names = tab.columns.tolist()
    X_tab    = csr_matrix(tab.values)

    desc = df[COL_DESCRIPTION].fillna("").astype(str)
    if fit:
        X_text, vectorizer = fit_tfidf(desc)
    else:
        assert vectorizer is not None
        X_text = transform_tfidf(desc, vectorizer)

    X = hstack([X_tab, X_text])
    print(f"[features] Full matrix: {X.shape}")
    return X, vectorizer, tab_names


if __name__ == "__main__":
    from data_loader import load_raw
    from config import RAW_CSV

    df = load_raw(RAW_CSV)
    X, vec, names = build_full_feature_matrix(df, fit=True)
    print("Tabular features:", names)
    print("Total features:  ", X.shape[1])