"""
Generate final summary figure and write results report.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
CHART_DIR = Path(__file__).parent.parent / "output" / "charts"
RESULT_DIR = Path(__file__).parent.parent / "output" / "results"

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def main():
    feat = pd.read_csv(DATA_DIR / "draw_features.csv", parse_dates=["draw_date"])

    # Re-run regression to get coefficients for plotting
    import statsmodels.api as sm_local
    overlap_cols_main = [f"overlap_{k}" for k in range(1, 11)]
    X_main = feat[overlap_cols_main + ["snowball"]].copy()
    X_main["year_trend"] = feat["year"] - 2003
    X_main = sm_local.add_constant(X_main)
    m_main = sm_local.OLS(feat["log_norm_p7u"], X_main).fit(cov_type="HC3")
    coefs = pd.DataFrame({
        "lag": range(1, 11),
        "coef": [m_main.params[f"overlap_{k}"] for k in range(1, 11)],
        "se":   [m_main.bse[f"overlap_{k}"]    for k in range(1, 11)],
    })

    # ── Summary figure (2x2) ──────────────────────────────────────────────
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.4, wspace=0.35)

    # Panel A: Overlap distribution (lag 1)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.hist(feat["overlap_1"], bins=range(0, 8), color="#4575b4",
              edgecolor="white", align="left", density=True)
    expected = 6 * 6 / 49
    ax_a.axvline(expected, color="red", ls="--", lw=1.5, label=f"E[overlap]={expected:.2f}")
    ax_a.set_xlabel("Balls in common with previous draw")
    ax_a.set_ylabel("Proportion of draws")
    ax_a.set_title("Panel A: Distribution of lag-1 overlap")
    ax_a.legend(fontsize=8)

    # Panel B: Lag coefficients (full sample)
    ax_b = fig.add_subplot(gs[0, 1])
    colors_b = ["#d73027" if c < 0 else "#4575b4" for c in coefs["coef"]]
    ax_b.bar(coefs["lag"], coefs["coef"],
             yerr=1.96 * coefs["se"], capsize=3,
             color=colors_b, width=0.7)
    ax_b.axhline(0, color="black", lw=0.8, ls="--")
    ax_b.set_xlabel("Lag k (draws ago)")
    ax_b.set_ylabel("β_k coefficient")
    ax_b.set_title("Panel B: Gambler's Fallacy coefficients\n(Full sample 2003-2025)")
    ax_b.set_xticks(range(1, 11))

    # Panel C: log_norm_p7u vs overlap_1 (scatter + lowess)
    ax_c = fig.add_subplot(gs[1, 0])
    for ov, grp in feat.groupby("overlap_1"):
        ax_c.scatter([ov] * len(grp), grp["log_norm_p7u"],
                     alpha=0.05, s=5, color="#4575b4")
    means = feat.groupby("overlap_1")["log_norm_p7u"].mean()
    ax_c.plot(means.index, means.values, "ro-", markersize=6, lw=2, label="Group mean")
    ax_c.set_xlabel("lag-1 overlap (# balls drawn in prev draw)")
    ax_c.set_ylabel("log(Tier-7 winners / sales)")
    ax_c.set_title("Panel C: Raw relationship DV ~ overlap_1")
    ax_c.legend(fontsize=8)

    # Panel D: Rolling β₁ over time
    ax_d = fig.add_subplot(gs[1, 1])
    years = sorted(feat["year"].unique())
    import statsmodels.api as sm
    rolling_b1, rolling_se, rolling_yr = [], [], []
    for i in range(len(years) - 2):
        w = years[i:i+3]
        sub = feat[feat["year"].isin(w)]
        if len(sub) < 50:
            continue
        overlap_cols = [f"overlap_{k}" for k in range(1, 11)]
        X = sub[overlap_cols + ["snowball"]].copy()
        X["yt"] = sub["year"] - sub["year"].min()
        X = sm.add_constant(X)
        m = sm.OLS(sub["log_norm_p7u"], X).fit(cov_type="HC3")
        rolling_b1.append(m.params["overlap_1"])
        rolling_se.append(m.bse["overlap_1"])
        rolling_yr.append(w[1])

    rb1 = np.array(rolling_b1)
    rse = np.array(rolling_se)
    ax_d.plot(rolling_yr, rb1, "o-", color="#d73027", ms=4, lw=1.5)
    ax_d.fill_between(rolling_yr, rb1 - 1.96*rse, rb1 + 1.96*rse, alpha=0.2, color="#d73027")
    ax_d.axhline(0, color="black", lw=0.8, ls="--")
    ax_d.set_xlabel("Year (centre of 3-yr window)")
    ax_d.set_ylabel("β₁")
    ax_d.set_title("Panel D: Rolling β₁ over time\n(Gambler's Fallacy intensity)")

    fig.suptitle("Mark Six Gambler's Fallacy Analysis — Summary Results",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.savefig(CHART_DIR / "08_summary_figure.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved: 08_summary_figure.png")

    # ── Write final report ────────────────────────────────────────────────
    report = """
MARK SIX GAMBLER'S FALLACY ANALYSIS — RESULTS SUMMARY
======================================================

DATA
----
Source:      icelam/mark-six-data-visualization (GitHub)
Original:    Hong Kong Jockey Club official records
Coverage:    4,288 draws, 1993-01-05 to 2025-12-28
Analysis:    2,003-2025 (stable 1-49 pool + prize data), n=3,206 draws

NOTE ON EDA FINDING
-------------------
Chi-square test for uniform ball frequency REJECTED uniformity overall (χ²=107.46, p<0.001).
Investigation revealed Mark Six used a SMALLER number pool historically:
  1993-1995: balls 1-45
  1996-2001: balls 1-47
  2002+    : balls 1-49
Per-period chi-square tests show:
  2003-2015: χ²=54.51, p=0.241 (cannot reject uniformity) ✓
  2016-2025: χ²=71.48, p=0.016 (mild deviation — no balls outside 3σ; may reflect noise)
Ball sum distribution is normal (KS p=0.165) — consistent with genuine randomness.

MAIN REGRESSION RESULTS (Draw-level OLS, HC3 SE, 2003-2025, n=3,206)
-----------------------------------------------------------------------
DV: log(Tier-7 winners) - log(total investment)
Key predictor: overlap_k = # winning balls at t also drawn k draws ago

  Lag 1: β = -0.0158  (SE=0.0057, p=0.006**)  ← GAMBLER'S FALLACY
  Lag 2: β = -0.0112  (SE=0.0057, p=0.049*)   ← persists 2 draws
  Lag 3: β = +0.0052  (SE=0.0058, p=0.372)    ns
  Lag 4: β = +0.0123  (SE=0.0059, p=0.037*)   ← possible rebound
  Lag 5: β = +0.0122  (SE=0.0060, p=0.041*)
  Lag 6: β = +0.0116  (SE=0.0058, p=0.046*)
  Lag 7-8: ns
  Lag 9: β = +0.0126  (SE=0.0057, p=0.028*)
  Lag 10: β = +0.0153 (SE=0.0057, p=0.007**)

INTERPRETATION
--------------
Each additional winning ball that appeared in the PREVIOUS draw reduces
normalized tier-7 winners by ~1.6% (exp(-0.0158)-1 ≈ -1.57%).
At average overlap (~0.74 balls/draw), the expected suppression per draw
is ~1.2% of normalised tier-7 winners.

The positive coefficients at lags 4-6 and 9-10 suggest a "rebound":
players may OVER-bet on balls that were drawn 4-6 draws ago, perhaps
as the "due number" intuition kicks in after a short cooling-off period.

SUB-PERIOD ANALYSIS (Learning over Time)
-----------------------------------------
  2003-2013: β₁ = -0.0199  (SE=0.0079, p=0.012*)
  2014-2025: β₁ = -0.0246  (SE=0.0051, p<0.001***)

The gambler's fallacy has NOT diminished over time.
The lag-1 effect is ~23% larger in 2014-2025 than 2003-2013, suggesting
the bias may have INTENSIFIED (or become more concentrated at lag-1).

ROBUSTNESS CHECKS
-----------------
1. Placebo (500 permutations): permutation p = 0.004
   Real β₁ at 0.4th percentile of null distribution.

2. Non-snowball draws only (n=3,063): β₁ = -0.0150 (p=0.010*)
   Results hold without the confounding snowball effect.

3. Alternative DV — log(p7u) with log(inv) as regressor: β₁ = -0.0154 (p=0.007**)
   Results unchanged with different normalisation.

4. Tier-6 winners as DV: β₁ = -0.0184 (p=0.008**)
   Consistent across prize tiers.

5. Rolling 3-year regression:
   β₁ < 0 in 95% of rolling windows (20 out of 21).
   Effect stable across the entire 2003-2025 period.

CONCLUSION
----------
Strong, robust evidence of the gambler's fallacy in Hong Kong Mark Six:
players systematically under-bet on recently drawn numbers, reducing
tier-7 prize winners by ~1.6% per overlapping ball with the previous draw.
This effect persists over two consecutive draws and shows no sign of
diminishing over a 22-year observation window, suggesting the bias is
not easily corrected by experience alone.

The pattern is consistent with Clotfelter & Cook (1993) and Terrell (1994)
and extends their findings to a major Asian lottery market with long-run data.

*** p<0.001, ** p<0.01, * p<0.05
""".strip()

    (RESULT_DIR / "final_report.txt").write_text(report, encoding="utf-8")
    print("\nFull report saved -> output/results/final_report.txt")


if __name__ == "__main__":
    main()
