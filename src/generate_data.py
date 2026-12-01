"""Generate a synthetic cricket match dataset (target: did the team win?)."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "cricket_matches.csv"

def generate(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "format": rng.choice(["T20", "ODI"], n, p=[0.6, 0.4]),
        "venue_type": rng.choice(["home", "away", "neutral"], n, p=[0.4, 0.35, 0.25]),
        "toss_won": rng.integers(0, 2, n),
        "batting_first": rng.integers(0, 2, n),
        "team_rating": rng.normal(100, 12, n).round(1),
        "opp_rating": rng.normal(100, 12, n).round(1),
        "avg_batting_form": rng.normal(30, 6, n).round(1),
        "avg_bowling_econ": rng.normal(7.5, 1.0, n).round(2),
        "key_players_available": rng.integers(7, 12, n),
    })

    # Hidden rule that produces the label (plus noise)
    score = (
        0.12 * (df.team_rating - df.opp_rating)
        + 0.05 * (df.avg_batting_form - 30)
        - 0.60 * (df.avg_bowling_econ - 7.5)
        + 0.15 * (df.key_players_available - 9)
        + 0.30 * df.toss_won
        + 0.25 * (df.venue_type == "home")
        - 0.25 * (df.venue_type == "away")
        + rng.normal(0, 0.8, n)
    )
    df["win"] = (score > 0).astype(int)
    return df

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = generate()
    data.to_csv(OUT, index=False)
    print(f"Saved {len(data)} rows -> {OUT}")
    print(data["win"].value_counts(normalize=True).round(3))
