"""Reusable panel construction and two diagnostics for the Medicaid expansion study.

    python medicaid_did.py      # prints both diagnostics and writes numbers_diagnostics.json

* load_panel()            the 46-state, 13-year analysis panel used by every notebook and the dashboard.
* naive_gap()             the comparison a client's analyst would run first: expansion vs non-expansion
                          states after 2014, set against the same states' gap before 2014.
* bacon_decomposition()   Goodman-Bacon (2021): the static TWFE coefficient as a weighted average of
                          every 2x2 difference-in-differences comparison it uses.

Only pandas and numpy are needed. The causal estimates themselves come from
milestone2_analysis.ipynb (statsmodels); this module explains the naive and TWFE benchmarks.
"""
import itertools
import json
import os

import numpy as np
import pandas as pd

EARLY_EXPANDERS = ["DE", "DC", "MA", "NY", "VT"]     # covered these adults before 2014; dropped


def load_panel(root="."):
    """Balanced state-year panel: 46 states x 13 ACS years (2011-2019, 2021-2024)."""
    acs = pd.read_csv(os.path.join(root, "data/acs_medicaid_state_year.csv"), dtype={"fips": str})
    dates = pd.read_csv(os.path.join(root, "data/expansion_dates.csv"), dtype={"fips": str})
    panel = acs.merge(dates[["fips", "first_treated_acs_year"]], on="fips")
    panel = panel[~panel["state"].isin(EARLY_EXPANDERS)].reset_index(drop=True)
    panel["g"] = panel["first_treated_acs_year"]                          # 0 = never expanded
    panel["unins_low"] = 100 * panel["adults_u138_unins"] / panel["adults_u138"]
    panel["D"] = ((panel["g"] > 0) & (panel["year"] >= panel["g"])).astype(float)
    return panel


def naive_gap(panel, y="unins_low"):
    """Mean outcome in expanded state-years vs never-expanded states after 2014, and the same
    states' gap before 2014. Each state counts equally (state means first, then group means)."""
    post, pre = panel[panel["year"] >= 2014], panel[panel["year"] <= 2013]
    expanded = post[post["D"] == 1].groupby("state")[y].mean().mean()
    never = post[post["g"] == 0].groupby("state")[y].mean().mean()
    pre_gap = (pre[pre["g"] > 0].groupby("state")[y].mean().mean()
               - pre[pre["g"] == 0].groupby("state")[y].mean().mean())
    return {"expanded_post": expanded, "never_post": never, "naive_gap": expanded - never,
            "pre_gap": pre_gap, "naive_less_pre_gap": (expanded - never) - pre_gap}


def bacon_decomposition(panel, y="unins_low"):
    """Goodman-Bacon decomposition of the static TWFE coefficient on D.

    Timing groups are defined by the first observed treated year (Idaho and Utah, treated from
    2020, are first observed treated in 2021, since there is no 2020 ACS). Returns the TWFE
    coefficient and a table of every 2x2 comparison with its estimate and weight; the weights sum
    to one and the weighted estimates sum to the TWFE coefficient (checked by assertion).
    """
    years = sorted(panel["year"].unique())
    T = len(years)
    Y = panel.pivot(index="state", columns="year", values=y)[years]
    D = panel.pivot(index="state", columns="year", values="D")[years]
    first = D.apply(lambda r: int(np.argmax(r.to_numpy())) if r.any() else -1, axis=1)   # -1 = never

    Dv, Yv = D.to_numpy(), Y.to_numpy()
    Dt = Dv - Dv.mean(axis=1, keepdims=True) - Dv.mean(axis=0, keepdims=True) + Dv.mean()
    twfe = float((Dt * Yv).sum() / (Dt ** 2).sum())
    VD = float((Dt ** 2).mean())

    groups = sorted(set(first) - {-1})
    n = {k: float((first == k).mean()) for k in groups}
    nU = float((first == -1).mean())
    Dbar = {k: (T - k) / T for k in groups}

    def mean(k, lo, hi):        # group k's mean outcome over periods lo..hi-1 (k = -1: never)
        return float(Yv[(first == k).to_numpy(), lo:hi].mean())

    rows = []
    for k in groups:
        dd = (mean(k, k, T) - mean(k, 0, k)) - (mean(-1, k, T) - mean(-1, 0, k))
        nkU = n[k] / (n[k] + nU)
        w = (n[k] + nU) ** 2 * nkU * (1 - nkU) * Dbar[k] * (1 - Dbar[k]) / VD
        rows.append(("Treated vs never expanded", years[k], "never", dd, w))
    for k, l in itertools.combinations(groups, 2):          # k expanded before l
        nkl = n[k] / (n[k] + n[l])
        dd = (mean(k, k, l) - mean(k, 0, k)) - (mean(l, k, l) - mean(l, 0, k))
        w = (((n[k] + n[l]) * (1 - Dbar[l])) ** 2 * nkl * (1 - nkl)
             * ((Dbar[k] - Dbar[l]) / (1 - Dbar[l])) * ((1 - Dbar[k]) / (1 - Dbar[l])) / VD)
        rows.append(("Earlier vs not-yet-expanded", years[k], years[l], dd, w))
        dd = (mean(l, l, T) - mean(l, k, l)) - (mean(k, l, T) - mean(k, k, l))
        w = (((n[k] + n[l]) * Dbar[k]) ** 2 * nkl * (1 - nkl)
             * (Dbar[l] / Dbar[k]) * ((Dbar[k] - Dbar[l]) / Dbar[k]) / VD)
        rows.append(("Later vs already-expanded", years[l], years[k], dd, w))
    table = pd.DataFrame(rows, columns=["comparison", "treated", "control", "dd", "weight"])
    assert abs(table["weight"].sum() - 1) < 1e-9, "Bacon weights do not sum to one"
    assert abs((table["weight"] * table["dd"]).sum() - twfe) < 1e-9, "Bacon pieces do not add to TWFE"
    return twfe, table


def summarise_bacon(table):
    s = table.groupby("comparison").apply(
        lambda x: pd.Series({"weight": x["weight"].sum(),
                             "average_dd": (x["weight"] * x["dd"]).sum() / x["weight"].sum()}),
        include_groups=False)
    return s.loc[["Treated vs never expanded", "Earlier vs not-yet-expanded", "Later vs already-expanded"]]


if __name__ == "__main__":
    panel = load_panel()
    gap = naive_gap(panel)
    print("Naive comparison (state means, adults under 138% FPL uninsured, %):")
    print(f"  expanded state-years after 2014 {gap['expanded_post']:.1f} vs never-expanded {gap['never_post']:.1f}: "
          f"gap {gap['naive_gap']:.2f} pts")
    print(f"  the same states' gap before 2014: {gap['pre_gap']:.2f} pts; naive gap net of it: "
          f"{gap['naive_less_pre_gap']:.2f} pts")
    twfe, table = bacon_decomposition(panel)
    summary = summarise_bacon(table)
    print(f"\nStatic TWFE coefficient: {twfe:.2f} pts. Goodman-Bacon decomposition (weights sum to one):")
    print(summary.round(3).to_string())
    out = {"naive": {k: round(v, 2) for k, v in gap.items()}, "twfe": round(twfe, 2),
           "bacon": {c: [round(r["weight"], 3), round(r["average_dd"], 2)] for c, r in summary.iterrows()}}
    with open("numbers_diagnostics.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print("\nwrote numbers_diagnostics.json")
