"""What-if dashboard: would full Medicaid expansion insure enough Georgians to beat Pathways on cost?

Every estimate comes from notebooks/milestone2_analysis.ipynb, which writes numbers_m2.json.
The app does no estimation: it applies those estimates, and their standard errors, to the
scenario the user chooses. Run locally with:  streamlit run app.py
"""
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Medicaid expansion in Georgia: what if?", layout="wide")


# --- Load once: the notebook's estimates and Georgia's counts ------------------------------
@st.cache_data
def load():
    with open("numbers_m2.json") as fh:
        num = json.load(fh)
    acs = pd.read_csv("data/acs_medicaid_state_year.csv")
    ga = acs[(acs["state"] == "GA") & (acs["year"] == 2024)].iloc[0]
    return num, int(ga["adults_u138"]), int(ga["adults_u138_unins"])


NUM, GA_ADULTS, GA_UNINSURED = load()
R = NUM["robust"]
ESTIMATES = {   # label shown to the user -> (effect in pts, standard error), all from the notebook
    # unrounded main effect, backed out of the notebook's saved count so the defaults match the report
    "Main estimate: all 36 expansion states": (-100 * NUM["newly_insured"] / GA_ADULTS, NUM["se"]),
    "Only the 21 states that expanded in 2014 (2014-19)": tuple(R["2014 cohort only, 2014-2019"]),
    "Before the pandemic only (2011-19)": tuple(R["Pre-pandemic years only (2011-2019)"]),
    "Southern states only (imprecise)": tuple(R["Southern states only (8 expanders vs 7 holdouts)"]),
    "Net of the placebo group (triple difference)": tuple(R["Triple difference: (<138%) minus (200-399%)"]),
}
PLACEBO = NUM["placebo"]          # observed shift in a group expansion did not cover (pts)
SCALE = NUM["scale"]              # low-income baseline / placebo baseline


def normal_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


# --- Header --------------------------------------------------------------------------------
st.title("Would full Medicaid expansion insure enough Georgians to beat Pathways on cost?")
st.markdown(
    "Pick a scenario on the left. The dashboard applies the estimated effect of the ACA expansion "
    "(staggered difference-in-differences, 46 states, ACS 2011–2024) to Georgia's "
    f"**{GA_ADULTS:,} adults aged 19–64 under 138% of poverty**, of whom **{GA_UNINSURED:,}** "
    "were uninsured in 2024. Every interval is a 95% interval built from the estimate's standard error."
)

# --- Inputs --------------------------------------------------------------------------------
st.sidebar.header("1. Policy")
retention = st.sidebar.slider(
    "Share of the historical effect Georgia keeps (%)", 0, 100, 100, 5,
    help="Policy intensity. 100% = Georgia gains what the average expansion state gained. "
         "Federal work requirements apply to expansion adults from January 2027; set this below "
         "100% if you expect them to cut enrolment.") / 100

st.sidebar.header("2. Which estimate")
choice = st.sidebar.radio("Effect of expansion on the uninsured rate", list(ESTIMATES), index=0)
est, se = ESTIMATES[choice]

st.sidebar.header("3. Stress test: hidden confounding")
k = st.sidebar.slider(
    "Bias, as a multiple of the placebo group's shift", 0.0, 3.0, 0.0, 0.25,
    help=f"Adults at 200–399% of poverty were not made eligible, yet their uninsured rate fell "
         f"{abs(PLACEBO):.2f} points more in expansion states. 1.0 assumes the estimate is overstated by "
         "that much; 0 assumes no hidden bias.")
proportional = st.sidebar.checkbox(
    f"Scale the bias to the low-income group's higher baseline (x{SCALE:.2f})", value=False)

st.sidebar.header("4. Costs")
state_cost_m = st.sidebar.number_input("State cost of expansion ($ million a year)", 50.0, 600.0, 210.7, 5.0,
                                       help="Georgia state auditor's fiscal note, Feb 2026: $210.7m at full enrolment.")
pathways_cost = st.sidebar.number_input("State cost per Pathways enrollee ($ a year)", 500, 10000, 2490, 10,
                                        help="As budgeted for Pathways' first year.")

# --- The counterfactual --------------------------------------------------------------------
bias = k * PLACEBO * (SCALE if proportional else 1.0)          # PLACEBO < 0, so bias < 0
hist_effect = est - bias                                         # strip the assumed bias out (toward zero)
effect, effect_se = hist_effect * retention, se * retention      # pts; negative = fewer uninsured
cut = -effect                                                    # reduction in the uninsured rate, pts
cut_lo, cut_hi = cut - 1.96 * effect_se, cut + 1.96 * effect_se
max_cut = 100 * GA_UNINSURED / GA_ADULTS                         # cannot insure more than are uninsured


def people(pts):
    return int(round(np.clip(pts, 0, max_cut) / 100 * GA_ADULTS))


insured, insured_lo, insured_hi = people(cut), people(cut_lo), people(cut_hi)
breakeven_people = state_cost_m * 1e6 / pathways_cost
breakeven_pts = 100 * breakeven_people / GA_ADULTS
p_clear = normal_cdf((cut - breakeven_pts) / effect_se) if effect_se > 0 else float(cut >= breakeven_pts)
cost_per = state_cost_m * 1e6 / insured if insured > 0 else float("inf")

# --- Headline numbers ----------------------------------------------------------------------
c1, c2, c3 = st.columns(3)
c1.metric("Newly insured", f"{insured:,}", help="Georgians aged 19–64 under 138% of poverty who gain coverage",
          delta=f"{insured - int(round(breakeven_people)):+,} vs break-even", delta_color="normal")
c1.caption(f"95% interval: {insured_lo:,} to {insured_hi:,}")
c2.metric("Cost per insured adult",
          "not defined" if math.isinf(cost_per) else f"${cost_per:,.0f}",
          delta=None if math.isinf(cost_per) else f"{cost_per - pathways_cost:+,.0f} vs Pathways",
          delta_color="inverse",
          help="State cost per newly insured adult, compared with Pathways' cost per enrollee")
c2.caption("95% interval: " + (
    f"\\${state_cost_m * 1e6 / insured_hi:,.0f} to " +
    (f"\\${state_cost_m * 1e6 / insured_lo:,.0f}" if insured_lo > 0 else "no upper bound")
    if insured_hi > 0 else "not defined"))
c3.metric("Clears break-even", f"{p_clear:.0%}", help="Chance the effect clears break-even, from the estimate's sampling distribution")
c3.caption(f"Break-even: {breakeven_pts:.1f} points ({breakeven_people:,.0f} adults). "
           "Normal approximation to the estimate's sampling distribution.")

if cut <= 0:
    st.error("In this scenario expansion does not lower the uninsured rate at all: the assumed bias is larger "
             "than the estimated effect.")
elif cut >= breakeven_pts:
    st.success(f"In this scenario expansion insures adults more cheaply than Pathways: a {cut:.1f}-point fall "
               f"against a break-even of {breakeven_pts:.1f} points.")
else:
    st.warning(f"In this scenario expansion costs the state more per newly insured adult than Pathways: "
               f"a {cut:.1f}-point fall against a break-even of {breakeven_pts:.1f} points.")

# --- Figure 1: status quo against expansion ------------------------------------------------
left, right = st.columns(2)
with left:
    st.subheader("Uninsured low-income adults: status quo vs expansion")
    fig, ax = plt.subplots(figsize=(6, 4))
    after = GA_UNINSURED - insured
    ax.bar(["Status quo (2024)", "With expansion"], [GA_UNINSURED, after], color=["#9a9a96", "#2a78d6"],
           width=0.55)
    ax.errorbar([1], [after], yerr=[[insured_hi - insured], [insured - insured_lo]], fmt="none",
                ecolor="#222222", capsize=6, linewidth=1.5)
    ax.axhline(GA_UNINSURED - breakeven_people, color="#eb6834", linestyle="--", linewidth=1)
    ax.text(1.32, GA_UNINSURED - breakeven_people, " break-even", color="#52514e", va="center", fontsize=9)
    for x, v in [(0, GA_UNINSURED), (1, after)]:
        ax.text(x, v * 0.5, f"{v:,}", ha="center", color="white", fontsize=11, fontweight="bold")
    ax.set_ylabel("Uninsured adults 19–64 under 138% FPL")
    ax.set_ylim(0, GA_UNINSURED * 1.08)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}k")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    st.pyplot(fig)
    st.caption("Error bar: 95% interval for the number newly insured. Dashed line: the uninsured count at which "
               "expansion would exactly match Pathways' cost per enrollee.")

# --- Figure 2: how the answer moves with policy intensity -----------------------------------
with right:
    st.subheader("Newly insured, by share of the effect Georgia keeps")
    grid = np.linspace(0, 1, 101)
    mid = np.clip(-hist_effect * grid, 0, max_cut) / 100 * GA_ADULTS
    lo_band = np.clip(-hist_effect * grid - 1.96 * se * grid, 0, max_cut) / 100 * GA_ADULTS
    hi_band = np.clip(-hist_effect * grid + 1.96 * se * grid, 0, max_cut) / 100 * GA_ADULTS
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.fill_between(grid * 100, lo_band, hi_band, color="#2a78d6", alpha=0.18, linewidth=0, label="95% interval")
    ax2.plot(grid * 100, mid, color="#2a78d6", linewidth=2, label="Estimate")
    ax2.axhline(breakeven_people, color="#eb6834", linestyle="--", linewidth=1, label="Break-even")
    ax2.axvline(retention * 100, color="#52514e", linestyle=":", linewidth=1)
    ax2.plot([retention * 100], [insured], "o", color="#222222")
    ax2.set_xlabel("Share of the historical effect Georgia keeps (%)")
    ax2.set_ylabel("Newly insured adults")
    ax2.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:,.0f}k")
    ax2.legend(frameon=False, loc="upper left", fontsize=9)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    st.pyplot(fig2)
    st.caption("The dot is your scenario. The band widens with the effect because the standard error scales with it.")

# --- What sits behind the numbers ----------------------------------------------------------
st.subheader("What this scenario assumes")
unit = abs(PLACEBO * (SCALE if proportional else 1.0))
zero_k = (-est - 1.96 * se) / unit          # interval reaches zero
erase_k = -est / unit                        # point estimate reaches zero
st.markdown(
    f"- **Estimate used:** {choice}: {est:.2f} points (SE {se:.2f}).\n"
    f"- **Hidden bias removed:** {abs(bias):.2f} points ({k:.2f} x the placebo shift"
    f"{', scaled to baseline' if proportional else ''}), leaving {hist_effect:.2f}.\n"
    f"- **Share kept in Georgia:** {retention:.0%}, giving {effect:.2f} points (SE {effect_se:.2f}).\n"
    f"- **Stress-test limits:** with this estimate, hidden bias would have to be {erase_k:.1f} x the placebo shift "
    f"to erase the effect, and {zero_k:.1f} x to make it statistically indistinguishable from zero."
)
with st.expander("Caveats: read before relying on a number"):
    st.markdown(
        "- The effect is the average for states that expanded in 2014–2024. Georgia's uninsured rate was higher "
        "than almost any of theirs before 2014, and effects were larger where uninsurance was higher, so "
        "Georgia's effect could be larger. Work requirements and Pathways' existing coverage push the other way.\n"
        "- The interval reflects sampling uncertainty in the estimate only (wild cluster bootstrap by state). "
        "It does not include uncertainty about the cost figures or about how much of the effect Georgia keeps.\n"
        "- The stress test shifts the estimate by a fixed amount; it does not widen the interval.\n"
        "- Source: notebooks/milestone2_analysis.ipynb (estimates), U.S. Census Bureau ACS 1-year tables "
        "(Georgia counts), Georgia state auditor fiscal note (cost)."
    )
