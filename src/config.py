"""
config.py
Central configuration for the bot detector project.
Dataset: airt-ml/twitter-human-bots (HuggingFace)
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT_DIR  = Path(__file__).resolve().parent.parent
DATA_DIR  = ROOT_DIR / "data" / "raw"
MODEL_DIR = ROOT_DIR / "models"
FIG_DIR   = ROOT_DIR / "figures"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

RAW_CSV       = DATA_DIR / "twitter_bot_dataset.csv"
MODEL_PATH    = MODEL_DIR / "bot_detector.joblib"
TFIDF_PATH    = MODEL_DIR / "tfidf_vectorizer.joblib"
FEATURES_PATH = MODEL_DIR / "feature_names.joblib"

# ── Column names (exact CSV headers) ──────────────────────────────────────────
COL_INDEX         = "Unnamed: 0"
COL_CREATED_AT    = "created_at"
COL_DEFAULT_PROF  = "default_profile"
COL_DEFAULT_IMG   = "default_profile_image"
COL_DESCRIPTION   = "description"
COL_FAVOURITES    = "favourites_count"
COL_FOLLOWERS     = "followers_count"
COL_FRIENDS       = "friends_count"
COL_GEO           = "geo_enabled"
COL_ID            = "id"
COL_LANG          = "lang"
COL_LOCATION      = "location"
COL_SCREEN_NAME   = "screen_name"
COL_STATUSES      = "statuses_count"
COL_VERIFIED      = "verified"
COL_AVG_TWEETS    = "average_tweets_per_day"
COL_AGE_DAYS      = "account_age_days"
COL_LABEL         = "account_type"   # "bot" or "human"

# ── Feature settings ───────────────────────────────────────────────────────────
TFIDF_MAX_FEATURES = 200
TFIDF_NGRAM_RANGE  = (1, 2)

# ── Training settings ──────────────────────────────────────────────────────────
TEST_SIZE    = 0.2
RANDOM_STATE = 42

XGB_PARAMS = {
    "n_estimators":  300,
    "max_depth":     6,
    "learning_rate": 0.05,
    "subsample":     0.8,
    "eval_metric":   "logloss",
    "random_state":  RANDOM_STATE,
}

# ── Prediction threshold ───────────────────────────────────────────────────────
BOT_THRESHOLD = 0.5