"""Add betting-odds information to the fighter-fight table.

Input : data/raw/UFC_betting_odds.csv   (Kaggle "UFC Betting Odds (Daily Updated Dataset)"; many sportsbook rows per fight)
        data/processed/fighter_fights.csv
Output: data/processed/fighter_fights_odds.csv  (adds odds_prob = no-vig market win probability for the fighter)
Run from the repo root:  python scripts/add_odds.py
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z ]", "", s.lower()).strip()


odds = pd.read_csv("data/raw/UFC_betting_odds.csv", low_memory=False)
ff = pd.read_csv("data/processed/fighter_fights.csv", parse_dates=["date"])

# Keep rows with valid decimal odds for both fighters (decimal odds must exceed 1)
odds = odds[(odds["odds_1"] > 1) & (odds["odds_2"] > 1)].copy()
# No-vig probability for fighter 1: remove the bookmaker margin by normalising the two implied probabilities
inv1, inv2 = 1 / odds["odds_1"], 1 / odds["odds_2"]
odds["p1"] = inv1 / (inv1 + inv2)
odds["overround"] = inv1 + inv2 - 1

# One line per fight: the median across sportsbook rows
fight = odds.groupby("fight_url").agg(
    f1=("fighter_1", "first"), f2=("fighter_2", "first"),
    p1=("p1", "median"), n_quotes=("p1", "size"), overround=("overround", "median")).reset_index()
fight["n1"], fight["n2"] = fight["f1"].map(norm), fight["f2"].map(norm)

m = ff.merge(fight, on="fight_url", how="left")
m["nf"] = m["fighter"].map(norm)
m["odds_prob"] = np.where(m["nf"] == m["n1"], m["p1"], np.where(m["nf"] == m["n2"], 1 - m["p1"], np.nan))
# Fallback: match on last name when the full-name spellings differ
last = lambda s: str(s).split()[-1] if str(s) else ""
fallback = m["odds_prob"].isna() & m["p1"].notna()
m.loc[fallback & (m["nf"].map(last) == m["n1"].map(last)), "odds_prob"] = m["p1"]
m.loc[fallback & (m["nf"].map(last) == m["n2"].map(last)), "odds_prob"] = 1 - m["p1"]

keep = [c for c in ff.columns] + ["odds_prob", "n_quotes", "overround"]
out = m[keep]
out.to_csv("data/processed/fighter_fights_odds.csv", index=False)

has = out["odds_prob"].notna()
print(f"fighter-fights: {len(out)}; with odds: {has.sum()} ({has.mean():.1%})")
print("fights with a fight_url match but no fighter match:", int((m["p1"].notna() & m["odds_prob"].isna()).sum() // 2))
print("median books per fight:", out.loc[has, "n_quotes"].median(), "| median overround:", round(out.loc[has, "overround"].median(), 3))
