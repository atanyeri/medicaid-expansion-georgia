# Should Georgia adopt the full Medicaid expansion in 2027?

ECON 5200 Final Project. A staggered difference-in-differences study of whether the ACA Medicaid expansion lowered the uninsured rate among low-income adults, scaled to the decision in front of Georgia's incoming administration.

**Dashboard:** https://medicaidapppy-rv6mxhjspgvjpbibtjjjyn.streamlit.app/

**Video:** https://drive.google.com/file/d/1Qiu-buVjTeVy1tZqbLFavXFDBGgQNpSF/view?usp=sharing

## The question and the decision

**Question.** Did adopting the ACA Medicaid expansion lower the uninsured rate among adults aged 19–64 under 138% of the poverty line, and by how many percentage points?

**Client.** Governor-elect Keisha Lance Bottoms's transition team, which must decide whether to open the 2027 session with a full-expansion bill and pitch it as cheaper per newly insured adult than Georgia Pathways.

**Decision threshold (set before estimation).** 8.2 percentage points, or 84,618 newly insured adults: the state's annual cost of expansion ($210.7m, state auditor's fiscal note, Feb 2026) divided by Pathways' budgeted state cost per enrollee ($2,490), as a share of Georgia's 1,026,312 adults under 138% of poverty (ACS 2024).

## Main results

- Expansion lowered the low-income uninsured rate by **7.0 percentage points** (wild-bootstrap SE 1.00; 95% CI 5.0 to 8.9), averaged over 36 expansion states, 2014–2024. In Georgia terms that is about 71,443 newly insured adults: below the 84,618 break-even.
- A naive post-2014 comparison of expansion and non-expansion states gives a 12.6-point gap, but the same states were already 5.3 points apart before 2014, so it overstates the effect.
- Two checks fail: pre-trends for the 2015–2024 expanders (p = 0.022), and a placebo group at 200–399% of poverty whose uninsured rate also fell 2.4 points more in expansion states. Netting out the placebo leaves 4.5 points. If 7.0 is wrong, it is more likely too high than too low.

## Contents

| Path | What it is |
|---|---|
| `milestone2_analysis.ipynb` | The analysis: saturated cohort-by-year `statsmodels` regressions (equal to Callaway–Sant'Anna), wild cluster bootstrap, event study, robustness checks, sensitivity bounds. Writes `numbers_m2.json`. |
| `numbers_m2.json` | Every estimate the report and dashboard use. |
| `medicaid_app.py` | The Streamlit what-if dashboard. It does no estimation: it reads `numbers_m2.json` and Georgia's counts from the data file. |
| `requirements.txt` | The dashboard's pinned dependencies (deployed on Python 3.12). |
| `.streamlit/config.toml` | The dashboard's light theme. |
| `data/acs_medicaid_state_year.csv` | State-year counts, 2011–2024 (no 2020), from ACS 1-year tables C27016, B23025, B19013, B05001. |
| `data/expansion_dates.csv` | Expansion implementation dates (KFF) and the first ACS year each state counts as treated. |
| `build_acs_panel.py` | Rebuilds the data file from the Census Bureau (internet needed, no API key). |
| `medicaid_did.py` | Module: builds the panel, runs the naive comparison and the Goodman-Bacon decomposition of the TWFE estimate. Writes `numbers_diagnostics.json`. |
| `numbers_diagnostics.json` | The naive-comparison and decomposition numbers the final report quotes. |

## The dashboard

The client can change:

- **Policy intensity:** the share of the historical effect Georgia keeps (for example under the work requirements that start in January 2027).
- **Which estimate:** main, 2014 cohort, pre-pandemic, Southern states, or net of the placebo group.
- **Hidden confounding:** a bias equal to a multiple of the placebo group's shift (the sensitivity bound).
- **Costs:** the state's annual cost and Pathways' cost per enrollee.

It shows newly insured Georgians and the state cost per newly insured adult, with 95% intervals from the estimate's standard error, against the status quo and the break-even.

## Reproduce

```bash
pip install pandas numpy scipy statsmodels matplotlib requests streamlit jupyter
python build_acs_panel.py                 # optional: re-download the data
python medicaid_did.py                    # naive comparison and TWFE decomposition -> numbers_diagnostics.json
jupyter nbconvert --to notebook --execute milestone2_analysis.ipynb   # causal estimates -> numbers_m2.json
streamlit run medicaid_app.py
```

`medicaid_did.py` runs in seconds; the notebook takes about three minutes, mostly the randomization inference.

The notebook runs in about three minutes, mostly the randomization inference.

## Sources

- U.S. Census Bureau, American Community Survey 1-year estimates, via data.census.gov.
- KFF, *Status of State Action on the Medicaid Expansion Decision*.
- Georgia Department of Audits and Accounts, fiscal note on LC 52 0895 (11 Feb 2026).
- Georgetown University Center for Children and Families, *Georgia's Section 1115 Medicaid Pathways to Coverage Program* (June 2023).
