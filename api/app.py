"""
api/app.py
FastAPI endpoint to score Twitter accounts in real-time.

Run with:
    uvicorn api.app:app --reload

Then open: http://localhost:8000/docs
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
from predict import load_artifacts, score_one

app    = FastAPI(title="Twitter Bot Detector API", version="2.0")
_model = None
_vec   = None


def get_model():
    global _model, _vec
    if _model is None:
        _model, _vec = load_artifacts()
    return _model, _vec


# ── Request schema ─────────────────────────────────────────────────────────────

class AccountIn(BaseModel):
    screen_name:           str
    followers_count:       int   = Field(default=0, ge=0)
    friends_count:         int   = Field(default=0, ge=0)
    statuses_count:        int   = Field(default=0, ge=0)
    favourites_count:      int   = Field(default=0, ge=0)
    average_tweets_per_day: float = Field(default=0.0, ge=0)
    account_age_days:      int   = Field(default=365, ge=0)
    verified:              bool  = False
    default_profile:       bool  = True
    default_profile_image: bool  = True
    geo_enabled:           bool  = False
    description:           Optional[str] = ""
    location:              Optional[str] = "unknown"
    created_at:            Optional[str] = "2020-01-01 00:00"


# ── Response schema ────────────────────────────────────────────────────────────

class ScoreOut(BaseModel):
    screen_name:     str
    bot_probability: float
    bot_prediction:  int
    label:           str    # "BOT" or "HUMAN"
    risk_level:      str    # "LOW", "MEDIUM", "HIGH"


# ── Helper ─────────────────────────────────────────────────────────────────────

def get_risk_level(prob: float) -> str:
    if prob < 0.3:
        return "LOW"
    elif prob < 0.6:
        return "MEDIUM"
    return "HIGH"


def account_to_row(acc: AccountIn) -> dict:
    """Map API schema → raw column names expected by features.py"""
    return {
        "Unnamed: 0":            0,
        "created_at":            acc.created_at,
        "default_profile":       1 if acc.default_profile else 0,
        "default_profile_image": 1 if acc.default_profile_image else 0,
        "description":           acc.description or "",
        "favourites_count":      acc.favourites_count,
        "followers_count":       acc.followers_count,
        "friends_count":         acc.friends_count,
        "geo_enabled":           1 if acc.geo_enabled else 0,
        "id":                    0,
        "location":              acc.location or "unknown",
        "screen_name":           acc.screen_name,
        "statuses_count":        acc.statuses_count,
        "verified":              1 if acc.verified else 0,
        "average_tweets_per_day": acc.average_tweets_per_day,
        "account_age_days":      acc.account_age_days,
        "account_type":          "unknown",   # placeholder, not used for inference
        "label":                 0,           # placeholder
    }


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "model": "twitter-bot-detector-v2"}


@app.post("/score", response_model=ScoreOut)
def score(account: AccountIn):
    try:
        model, vectorizer = get_model()
        row    = account_to_row(account)
        result = score_one(row, model, vectorizer)
        return ScoreOut(
            screen_name     = account.screen_name,
            bot_probability = result["bot_probability"],
            bot_prediction  = result["bot_prediction"],
            label           = result["label"],
            risk_level      = get_risk_level(result["bot_probability"])
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch", response_model=list[ScoreOut])
def score_batch(accounts: list[AccountIn]):
    if len(accounts) > 1000:
        raise HTTPException(status_code=400, detail="Max 1000 accounts per batch")
    model, vectorizer = get_model()
    results = []
    for acc in accounts:
        row = account_to_row(acc)
        res = score_one(row, model, vectorizer)
        results.append(ScoreOut(
            screen_name     = acc.screen_name,
            bot_probability = res["bot_probability"],
            bot_prediction  = res["bot_prediction"],
            label           = res["label"],
            risk_level      = get_risk_level(res["bot_probability"])
        ))
    return results