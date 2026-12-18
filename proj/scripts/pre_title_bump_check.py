"""Checks whether fighters perform better in the two fights before winning their first title.

Run from the proj folder using python scripts/pre_title_bump_check.py

I use an event study with fighter and year effects, comparing against fights
at least 4 fights before the title win.

Standard errors are clustered by fighter without a small-sample correction,
following the same approach as the notebook.

The coefficients show changes in the 3rd, 2nd and 1st fights before the title
(ev_m3, ev_m2, ev_m1), as well as the fights after winning the title."""
import numpy as np
import pandas as pd

d = pd.read_csv("data/processed/fighter_fights_odds.csv.gz", parse_dates=["date", "title_win_date"])
perf = ["d_total_sig_landed", "d_total_td_success", "d_total_ctrl_seconds", "d_total_kd", "d_total_sub_att"]
d = d.dropna(subset=perf + ["vote_share"])
d = d.sort_values(["fighter", "date"]).reset_index(drop=True)
d["year"] = d["date"].dt.year
d["treated"] = d["ever_champ"]
d["won_num"] = d["won"].astype(float)

# fight position: -1 is the last fight before the title, +1 is the first fight after it
d["e"] = np.nan
pre = d[(d["treated"] == 1) & (d["post_title"] == 0)]
d.loc[pre.index, "e"] = -(pre.groupby("fighter").cumcount(ascending=False) + 1)
post = d[(d["treated"] == 1) & (d["post_title"] == 1)]
d.loc[post.index, "e"] = post.groupby("fighter").cumcount() + 1
print(f"rows {len(d)} | fighters {d['fighter'].nunique()} | title winners {d[d['treated'] == 1]['fighter'].nunique()}")

for k, lab in [(-3, "ev_m3"), (-2, "ev_m2"), (-1, "ev_m1"), (1, "ev_p1"), (2, "ev_p2")]:
    d[lab] = (d["e"] == k).astype(float)
d["ev_p3plus"] = (d["e"] >= 3).astype(float)
EV = ["ev_m3", "ev_m2", "ev_m1", "ev_p1", "ev_p2", "ev_p3plus"]


def event_study(data, y, controls=()):
    data = data.reset_index(drop=True)
    Z = pd.concat([data[EV + list(controls)].astype(float),
                   pd.get_dummies(data["year"], drop_first=True).astype(float)], axis=1)
    g = pd.factorize(data["fighter"])[0]
    Zd = (Z - Z.groupby(g).transform("mean")).values
    yy = data[y].astype(float)
    yd = (yy - yy.groupby(g).transform("mean")).values
    beta = np.linalg.lstsq(Zd, yd, rcond=None)[0]
    e = yd - Zd @ beta
    bread = np.linalg.pinv(Zd.T @ Zd)
    meat = sum(np.outer(Zd[g == k].T @ e[g == k], Zd[g == k].T @ e[g == k]) for k in np.unique(g))
    se = np.sqrt(np.diag(bread @ meat @ bread)[:len(EV)])
    return {EV[i]: (beta[i], se[i]) for i in range(len(EV))}


def show(label, res, n):
    print(f"{label:44s} n={n:5d} | 3 before {res['ev_m3'][0]:+.3f} ({res['ev_m3'][1]:.3f})"
          f" | 2 before {res['ev_m2'][0]:+.3f} ({res['ev_m2'][1]:.3f}) | last before {res['ev_m1'][0]:+.3f} ({res['ev_m1'][1]:.3f})"
          f" | 1 after {res['ev_p1'][0]:+.3f} ({res['ev_p1'][1]:.3f}) | 2 after {res['ev_p2'][0]:+.3f} ({res['ev_p2'][1]:.3f})")


print("\nCoefficient (SE) on fight position compared with 4+ fights before the title:")
show("vote share, no controls", event_study(d, "vote_share"), len(d))
show("vote share, with the five stats as controls", event_study(d, "vote_share", perf), len(d))
show("won the fight (0 or 1)", event_study(d, "won_num"), len(d))
for c, lab in zip(perf, ["significant strikes (fighter minus opponent)", "takedowns", "control time in seconds", "knockdowns", "submission attempts"]):
    show(lab, event_study(d, c), len(d))
do = d.dropna(subset=["odds_prob"])
show("betting odds win probability (odds sample)", event_study(do, "odds_prob"), len(do))
