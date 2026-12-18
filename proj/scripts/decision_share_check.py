"""Checks whether the share of fights ending in a decision changes after a fighter wins the title. 
Run from the proj folder using python scripts/decision_share_check.py. 
I use all UFC fights, not just decisions, with one row per fighter per fight.
Since UFC 21 in July 1999, title fights have been scheduled for 5 rounds. 
Since 5-round fights are less likely to end in a decision, I also compare fights of the same scheduled length.
Standard errors are clustered by fighter"""
import numpy as np
import pandas as pd

RAW = "data/raw/"
ev = pd.read_csv(RAW + "ufc_event_details.csv")
fr = pd.read_csv(RAW + "ufc_fight_results.csv")
ev["EVENT"] = ev["EVENT"].str.strip()
fr["EVENT"] = fr["EVENT"].str.strip()
for c in ["METHOD", "WEIGHTCLASS", "BOUT", "TIME FORMAT"]:
    fr[c] = fr[c].fillna("").astype(str).str.strip()
ev["date"] = pd.to_datetime(ev["DATE"], errors="coerce")
fr = fr.merge(ev[["EVENT", "date"]], on="EVENT", how="left")
print(f"fights {len(fr)}; dropped {fr['date'].isna().sum()} with no event date")
fr = fr.dropna(subset=["date"]).reset_index(drop=True)
names = fr["BOUT"].str.split(" vs. ", n=1, expand=True)
fr["f1"], fr["f2"] = names[0].str.strip(), names[1].str.strip()
fr["dec"] = fr["METHOD"].str.startswith("Decision").astype(float)
fr["five"] = fr["TIME FORMAT"].str.contains("5 Rnd")
fr["three"] = fr["TIME FORMAT"].str.startswith("3 Rnd")

# title fights became 5 rounds at UFC 21 (undisputed title fights only)
title = fr[fr["WEIGHTCLASS"].str.match(r"^UFC (Women's )?[A-Za-z ]+ Title Bout$") & ~fr["WEIGHTCLASS"].str.contains("Interim")]
cut = pd.Timestamp("1999-07-16")
for lab, g in [("before 16 Jul 1999", title[title.date < cut]), ("from 16 Jul 1999", title[title.date >= cut])]:
    print(f"Title fights {lab}: {len(g)}, scheduled for 5 rounds: {int(g.five.sum())}")
print("All fights, share ending in a decision: 5-round %.3f (n=%d), 3-round %.3f (n=%d)" % (
    fr[fr.five].dec.mean(), fr.five.sum(), fr[fr.three].dec.mean(), fr.three.sum()))

# title winners before and after their first title win
long = pd.concat([fr.assign(fighter=fr["f1"]), fr.assign(fighter=fr["f2"])], ignore_index=True)
tw = pd.read_csv("data/processed/title_wins.csv", parse_dates=["first_title_win"])
t = long.merge(tw, on="fighter").reset_index(drop=True)
t["post"] = (t["date"] > t["first_title_win"]).astype(float)
t["year"] = t["date"].dt.year
t["five_f"] = t["five"].astype(float)
print(f"\nTitle winners: {t['fighter'].nunique()} fighters")
print("Share of their fights scheduled for 5 rounds: before %.3f, after %.3f" % (
    t[t.post == 0].five.mean(), t[t.post == 1].five.mean()))
print("Share ending in a decision (plain averages):")
for lab, g in [("all fights", t), ("5-round fights only", t[t.five]), ("3-round fights only", t[t.three])]:
    a, b = g[g.post == 0], g[g.post == 1]
    print(f"  {lab:20s} before {a.dec.mean():.3f} (n={len(a)}), after {b.dec.mean():.3f} (n={len(b)})")


# same comparison with fighter effects and then year effects
def fe_reg(data, xs, year_fe):
    Z = data[xs].astype(float)
    if year_fe:
        Z = pd.concat([Z, pd.get_dummies(data["year"], drop_first=True).astype(float)], axis=1)
    g = pd.factorize(data["fighter"])[0]
    Zd = (Z - Z.groupby(g).transform("mean")).values
    yd = (data["dec"] - data["dec"].groupby(g).transform("mean")).values
    beta = np.linalg.lstsq(Zd, yd, rcond=None)[0]
    e = yd - Zd @ beta
    bread = np.linalg.pinv(Zd.T @ Zd)
    meat = sum(np.outer(Zd[g == k].T @ e[g == k], Zd[g == k].T @ e[g == k]) for k in np.unique(g))
    return beta[0], np.sqrt(np.diag(bread @ meat @ bread))[0]


print("\nTitle winners, change in decision share after the title (fighter effects, clustered by fighter):")
for lab, xs, yf in [("fighter effects only", ["post"], False),
                    ("+ year effects", ["post"], True),
                    ("+ year effects, holding scheduled rounds fixed", ["post", "five_f"], True)]:
    b, s = fe_reg(t, xs, yf)
    print(f"  {lab:50s} {b:+.3f} (SE {s:.3f})")
