"""Dashboard for the UFC champion judging project.
Run from this folder using: streamlit run app.py and all the estimates come from results.json, which has all the numbers from the notebook.
The only calculation here is the what-if on the sidebar."""
import json
from pathlib import Path
from math import erf, sqrt

import matplotlib.pyplot as plt
import streamlit as st

R = json.loads((Path(__file__).parent / "results.json").read_text())


def norm_cdf(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


st.set_page_config(page_title="Do UFC judges favor the champion?", layout="wide")
st.title("Do UFC judges favor the champion?")
st.write(
    "Outcome: judge vote share for a fighter (0, 1/3, 2/3 or 1). "
    "Effect: change in vote share after a fighter wins the undisputed title. "
    "The commission acts only if the champion premium is at least the threshold."
)

# sidebar what-if 
st.sidebar.header("What-if scenario")
thr = st.sidebar.slider("Commission threshold (vote share)", 0.00, 0.20, float(R["threshold"]), 0.01)
level = st.sidebar.selectbox("Interval level", [90, 95, 99], index=1)
share = st.sidebar.slider(
    "Share of the pre-title jump that is the premium arriving early (anticipation)",
    0.0, 1.0, 0.0, 0.05,
    help="0 means the jump is selection (fighters earned title shots by fighting well). "
         "1 means the whole jump in the last fight before the title is really the champion premium.",
)
z = {90: 1.645, 95: 1.96, 99: 2.576}[level]

c = R["corrected"]
c_se = (c["ci_high"] - c["ci_low"]) / (2 * 1.96)
b = R["bump"]

est = c["est"] + share * b["est"]
se = c_se + share * b["se"]  # adds the two SEs: the largest possible, since their correlation is unknown
lo, hi = est - z * se, est + z * se
if share == 0 and level == 95:
    lo, hi = c["ci_low"], c["ci_high"]  # the interval from the notebook, as published
p_act = 1 - norm_cdf((thr - est) / se)

st.subheader("Estimate under your scenario")
a, bcol, ccol = st.columns(3)
a.metric("Champion premium", f"{est:+.3f}")
bcol.metric(f"{level}% interval", f"{lo:+.3f} to {hi:+.3f}")
ccol.metric(f"Chance premium is at least {thr:.2f}", f"{p_act:.0%}")

if lo >= thr:
    st.success("The whole interval is above the threshold, so the commission would act.")
elif hi < thr:
    st.info("The whole interval is below the threshold, so the commission would not act.")
else:
    st.warning(
        "The interval includes the threshold. The data cannot rule out a premium big enough to act on, "
        "and cannot show that there is one."
    )

st.caption(
    f"How this is built: start from the corrected estimate that drops the pre-title bump ({c['est']:+.3f}, "
    f"{c['ci_low']:+.3f} to {c['ci_high']:+.3f}). Then add your share times the jump in the last fight before the title "
    f"({b['est']:+.3f}, SE {b['se']:.3f}). The standard errors are added, which is the widest case, "
    "because the correlation between the two is not known. This is a what-if assumption, not an estimate from the data."
)

# chart: premium across anticipation shares
grid = [i / 20 for i in range(21)]
ests = [c["est"] + s * b["est"] for s in grid]
ses = [c_se + s * b["se"] for s in grid]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.fill_between(grid, [e - z * s for e, s in zip(ests, ses)], [e + z * s for e, s in zip(ests, ses)], alpha=0.25)
ax.plot(grid, ests)
ax.axhline(thr, linestyle="--", color="red", label=f"threshold {thr:.2f}")
ax.axhline(0, color="gray", linewidth=0.8)
ax.axvline(share, color="black", linewidth=0.8)
ax.set_xlabel("Share of the pre-title jump that is anticipation")
ax.set_ylabel("Champion premium (vote share)")
ax.legend()
st.pyplot(fig)

# all specifications
st.subheader("Estimates from each specification")
rows = []
for s in R["specs"]:
    if "se" in s:
        l, h = s["est"] - 1.96 * s["se"], s["est"] + 1.96 * s["se"]
    else:
        l, h = s["ci_low"], s["ci_high"]
    rows.append({"Specification": s["name"], "Estimate": s["est"], "95% low": round(l, 3), "95% high": round(h, 3)})
st.dataframe(rows, hide_index=True)

fig2, ax2 = plt.subplots(figsize=(7, 3.6))
for i, r in enumerate(rows):
    ax2.errorbar(r["Estimate"], i, xerr=[[r["Estimate"] - r["95% low"]], [r["95% high"] - r["Estimate"]]], fmt="o", color="C0")
ax2.set_yticks(range(len(rows)))
ax2.set_yticklabels([r["Specification"] for r in rows], fontsize=8)
ax2.invert_yaxis()
ax2.axvline(thr, linestyle="--", color="red")
ax2.axvline(0, color="gray", linewidth=0.8)
ax2.set_xlabel("Champion premium (vote share)")
st.pyplot(fig2)

st.subheader("Why the pre-title jump matters")
st.write(
    "In the two fights before the first title win, fighters' vote share jumps. With the five fight-stat controls the jump is "
    "about +0.08 two fights before and +0.10 in the last fight. This could be selection, since fighters earn title shots by "
    "fighting well, or the premium arriving early. Public data cannot separate the two. The slider shows what each belief implies."
)
st.write(
    f"Sample: {R['sample']['rows']:,} fighter-fights, {R['sample']['fighters']:,} fighters, "
    f"{R['sample']['treated_fighters']} who won the title. Standard errors are clustered by fighter."
)
