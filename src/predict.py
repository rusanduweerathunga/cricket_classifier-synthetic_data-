"""Predict the outcome of a new match with the saved model."""
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "cricket_model.joblib")

match = pd.DataFrame([{
    "format": "T20",
    "venue_type": "home",
    "toss_won": 1,
    "batting_first": 0,
    "team_rating": 108,
    "opp_rating": 96,
    "avg_batting_form": 34,
    "avg_bowling_econ": 7.1,
    "key_players_available": 11,
}])

proba = model.predict_proba(match)[0][1]
print("Prediction:", "WIN" if proba >= 0.5 else "LOSS", f"(win probability {proba:.2%})")
