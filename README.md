# Twitter Bot Detector

A machine learning pipeline to detect Twitter/social media bots using account metadata, behavioural features, and NLP on bio descriptions.

**Model:** XGBoost + TF-IDF  
**Dataset:** [airt-ml/twitter-human-bots](https://huggingface.co/datasets/airt-ml/twitter-human-bots) — 37,400 labeled accounts  
**Performance:** AUC-ROC 0.9379 | F1 0.87 | Accuracy 0.87

---

## Project Structure

```
bot-detector/
├── api/
│   └── app.py
├── data/
│   └── raw/
│       └── twitter_bot_dataset.csv
├── figures/
│   ├── 01_eda/
│   ├── 02_features/
│   ├── 03_train/
│   └── 04_explain/
├── models/
│   ├── bot_detector.joblib
│   ├── tfidf_vectorizer.joblib
│   └── feature_names.joblib
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_train.ipynb
│   ├── 04_explain.ipynb
│   └── 05_predict_api.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── explain.py
│   ├── features.py
│   ├── predict.py
│   └── train.py
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/bot-detector.git
cd bot-detector
```

**2. Install dependencies**
```bash
py -m pip install -r requirements.txt
```

**3. Download the dataset**

Go to [huggingface.co/datasets/airt-ml/twitter-human-bots](https://huggingface.co/datasets/airt-ml/twitter-human-bots), download the CSV and place it at:
```
data/raw/twitter_bot_dataset.csv
```

---

## Running the Project

### Option A — Notebooks (recommended)
Run in order from the `notebooks/` folder:

| Notebook | Purpose |
|---|---|
| `01_eda.ipynb` | Explore the dataset, class balance, distributions |
| `02_features.ipynb` | Validate feature engineering before training |
| `03_train.ipynb` | Train the model, evaluate, save artifacts |
| `04_explain.ipynb` | SHAP plots — understand why accounts get flagged |
| `05_predict_api.ipynb` | Score accounts and test the API |

### Option B — Scripts
```bash
cd src

# Train
py train.py

# Score a CSV
py predict.py --input ../data/raw/twitter_bot_dataset.csv --output results.csv

# SHAP explanations
py explain.py
```

### Option C — API
```bash
py -m uvicorn api.app:app --reload
```
Then open `http://localhost:8000/docs` for the interactive UI.

---

## API Reference

### `POST /score`
Score a single account.

**Request:**
```json
{
  "screen_name": "spambot9999",
  "followers_count": 12,
  "friends_count": 3000,
  "statuses_count": 50000,
  "favourites_count": 0,
  "average_tweets_per_day": 80.0,
  "account_age_days": 200,
  "verified": false,
  "default_profile": true,
  "default_profile_image": true,
  "geo_enabled": false,
  "description": "",
  "location": "unknown"
}
```

**Response:**
```json
{
  "screen_name": "spambot9999",
  "bot_probability": 0.9721,
  "bot_prediction": 1,
  "label": "BOT",
  "risk_level": "HIGH"
}
```

### `POST /score/batch`
Score up to 1000 accounts in one request. Send a JSON array of account objects.

### `GET /health`
Returns API status.

---

## Features Used

**Account metadata (23 features)**
- `followers_count`, `friends_count`, `statuses_count`, `favourites_count`
- `average_tweets_per_day` — strongest single signal
- `account_age_days`
- `verified`, `default_profile`, `default_profile_image`, `geo_enabled`
- Ratio features: `friends_to_followers`, `tweets_per_day_ratio`, `favourites_per_day`
- Username features: `username_length`, `username_digit_ratio`, `username_underscore`
- Bio features: `desc_length`, `desc_has_url`, `desc_has_mention`, `desc_is_empty`
- Time features: `created_hour`, `created_dow`, `created_year`

**NLP (200 features)**
- TF-IDF on account bio descriptions (unigrams + bigrams)

---

## Model Performance

| Metric | Human | Bot | Overall |
|---|---|---|---|
| Precision | 0.92 | 0.79 | 0.87 |
| Recall | 0.89 | 0.84 | 0.87 |
| F1 | 0.90 | 0.81 | 0.87 |
| **AUC-ROC** | — | — | **0.9379** |

**Key SHAP findings:**
- `followers_count` — most impactful feature overall
- `verified` — near-perfect human signal, almost no verified bots
- `friends_count` — bots aggressively follow others
- Bio keywords like `blm`, `reporter`, `coffee`, `books` — strong human signals

---

## Tech Stack

| Purpose | Library |
|---|---|
| Data | pandas, numpy |
| ML | scikit-learn, xgboost |
| NLP | scikit-learn TF-IDF |
| Explainability | shap |
| API | fastapi, uvicorn |
| Plots | matplotlib, seaborn |