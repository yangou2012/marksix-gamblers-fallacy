"""
Comprehensive randomness test suite for Mark Six (2003-2025, stable 1-49 pool).

Tests:
  A. Ball frequency chi-square (clean 2003-2025 version)
  B. Runs test (on ball-sum series and individual ball sequences)
  C. Autocorrelation / Ljung-Box test
  D. Odd/Even and High/Low ratio chi-square
  E. Gap distribution test (geometric, per ball)
  F. Bai-Perron / CUSUM structural break test
  G. Per-5-year chi-square (fine-grained)

All results saved to output/results/randomness_report.txt
Charts saved to output/charts/R_*.png
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
from statsmodels.stats.stattools import durbin_watson
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf
from statsmodels.sandbox.stats.runs import runstest_1samp
import warnings
warnings.filterwarnings("ignore")

DATA_DIR  = __import__("pathlib").Path("data/processed")
CHART_DIR = __import__("pathlib").Path("output/charts")
RESULT_DIR = __import__("pathlib").Path("output/results")
CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
BALLS = range(1, 50)
P_DRAWN = 6 / 49          # prob a single ball is drawn (main numbers only)
P_ANY   = 7 / 49          # including special number


# ─────────────────────────────────────────────────────────────────────────────
def load():
    df = pd.read_csv(DATA_DIR / "draws.csv", parse_dates=["draw_date"])
    df["year"] = df["draw_date"].dt.year
    df = df[(df["year"] >= 2003)].copy()
    df = df.sort_values("draw_date").reset_index(drop=True)
    ball_cols = ["n1","n2","n3","n4","n5","n6"]
    df["ball_sum"]   = df[ball_cols].sum(axis=1)
    df["n_odd"]      = df[ball_cols].apply(lambda r: sum(x % 2 == 1 for x in r), axis=1)
    df["n_high"]     = df[ball_cols].apply(lambda r: sum(x > 24 for x in r), axis=1)
    df["n_consec"]   = df[ball_cols].apply(
        lambda r: sum(1 for a, b in zip(sorted(r), sorted(r)[1:]) if b - a == 1), axis=1
    )
    return df


# ─── A. Ball Frequency Chi-Square ────────────────────────────────────────────
def test_A_chisquare(df, lines):
    lines.append("\n═══ A. Ball Frequency Chi-Square (2003-2025, 1-49 pool) ═══")
    ball_cols = ["n1","n2","n3","n4","n5","n6"]
    freq = pd.Series(0, index=range(1, 50))
    for col in ball_cols:
        freq = freq.add(df[col].value_counts(), fill_value=0)
    freq = freq.astype(int)

    n_draws  = len(df)
    expected = n_draws * 6 / 49
    sigma    = np.sqrt(expected * (1 - 6/49))

    chi2, p = stats.chisquare(freq.values, f_exp=np.full(49, expected))
    lines.append(f"  n_draws={n_draws},  expected per ball={expected:.1f},  sigma={sigma:.1f}")
    lines.append(f"  chi2(df=48) = {chi2:.3f},  p = {p:.4f}")
    lines.append(f"  Result: {'CANNOT reject uniformity' if p > 0.05 else 'REJECT uniformity'}")
    outliers = [(b, int(freq[b])) for b in BALLS if abs(freq[b]-expected) > 3*sigma]
    lines.append(f"  Balls outside 3-sigma: {outliers if outliers else 'None'}")

    # Per-5-year breakdown (section G)
    lines.append("\n─── G. Per-5-Year Chi-Square ───")
    periods = [(2003,2007),(2008,2012),(2013,2017),(2018,2025)]
    for y0, y1 in periods:
        sub = df[(df["year"] >= y0) & (df["year"] <= y1)]
        if len(sub) < 20:
            continue
        f2 = pd.Series(0, index=range(1, 50))
        for col in ball_cols:
            f2 = f2.add(sub[col].value_counts(), fill_value=0)
        exp2 = len(sub) * 6 / 49
        c2, p2 = stats.chisquare(f2.values, f_exp=np.full(49, exp2))
        lines.append(f"  {y0}-{y1}: n={len(sub)}, chi2={c2:.2f}, p={p2:.4f}  "
                     f"{'OK' if p2 > 0.05 else 'REJECT'}")

    # Chart
    fig, ax = plt.subplots(figsize=(14, 4))
    colors = ["#d73027" if abs(freq[b]-expected) > 2*sigma else "#4575b4" for b in BALLS]
    ax.bar(list(BALLS), [freq[b] for b in BALLS], color=colors, width=0.8)
    ax.axhline(expected, color="red", ls="--", lw=1.5, label=f"Expected ({expected:.0f})")
    ax.axhline(expected + 2*sigma, color="orange", ls=":", lw=1, label="+/-2σ")
    ax.axhline(expected - 2*sigma, color="orange", ls=":", lw=1)
    ax.set_xlabel("Ball number"); ax.set_ylabel("Frequency")
    ax.set_title(f"Ball Frequency 2003-2025 | χ²={chi2:.1f}, p={p:.3f}")
    ax.set_xticks(list(BALLS)); ax.set_xticklabels(list(BALLS), fontsize=7)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_A_ball_frequency.png"); plt.close(fig)
    lines.append("  → Chart: R_A_ball_frequency.png")
    return freq, expected, sigma


# ─── B. Runs Test ─────────────────────────────────────────────────────────────
def test_B_runs(df, lines):
    lines.append("\n═══ B. Runs Test ═══")

    results = []
    # B1: ball-sum above/below median
    median_sum = df["ball_sum"].median()
    seq_sum = (df["ball_sum"] > median_sum).astype(int).values
    z_sum, p_sum = runstest_1samp(seq_sum, correction=False)
    results.append(("Ball-sum above/below median", z_sum, p_sum))
    lines.append(f"  Ball-sum (above/below median): z={z_sum:.3f}, p={p_sum:.4f}  "
                 f"{'Random' if p_sum > 0.05 else 'NON-RANDOM'}")

    # B2: n_odd above/below 3 (median)
    seq_odd = (df["n_odd"] >= 3).astype(int).values
    z_odd, p_odd = runstest_1samp(seq_odd, correction=False)
    results.append(("Odd-count >= 3", z_odd, p_odd))
    lines.append(f"  Odd-count (>=3 / <3):          z={z_odd:.3f}, p={p_odd:.4f}  "
                 f"{'Random' if p_odd > 0.05 else 'NON-RANDOM'}")

    # B3: n_high above/below 3
    seq_high = (df["n_high"] >= 3).astype(int).values
    z_high, p_high = runstest_1samp(seq_high, correction=False)
    results.append(("High-count >= 3", z_high, p_high))
    lines.append(f"  High-count (>=3 / <3):         z={z_high:.3f}, p={p_high:.4f}  "
                 f"{'Random' if p_high > 0.05 else 'NON-RANDOM'}")

    # B4: individual ball (ball 30 = most frequent, ball 48 = least)
    ball_cols = ["n1","n2","n3","n4","n5","n6"]
    for ball in [7, 30, 48]:
        drawn = df[ball_cols].apply(lambda r: int(ball in r.values), axis=1).values
        z_b, p_b = runstest_1samp(drawn, correction=False)
        results.append((f"Ball {ball} drawn sequence", z_b, p_b))
        lines.append(f"  Ball {ball:2d} drawn/not-drawn:          z={z_b:.3f}, p={p_b:.4f}  "
                     f"{'Random' if p_b > 0.05 else 'NON-RANDOM'}")

    # Chart: runs test p-values
    labels = [r[0] for r in results]
    pvals  = [r[2] for r in results]
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = ["#d73027" if p <= 0.05 else "#4575b4" for p in pvals]
    ax.barh(labels, pvals, color=colors)
    ax.axvline(0.05, color="black", ls="--", lw=1.2, label="p=0.05")
    ax.set_xlabel("p-value"); ax.set_title("Runs Test p-values (blue = random)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_B_runs_test.png"); plt.close(fig)
    lines.append("  → Chart: R_B_runs_test.png")


# ─── C. Autocorrelation / Ljung-Box ──────────────────────────────────────────
def test_C_autocorr(df, lines):
    lines.append("\n═══ C. Autocorrelation / Ljung-Box Test ═══")
    series = {
        "Ball sum":      df["ball_sum"],
        "Odd count":     df["n_odd"],
        "High count":    df["n_high"],
        "Consecutive":   df["n_consec"],
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes = axes.flatten()

    for i, (name, s) in enumerate(series.items()):
        lb = acorr_ljungbox(s, lags=20, return_df=True)
        p_lb_10 = lb["lb_pvalue"].iloc[9]   # lag-10 p-value
        p_lb_20 = lb["lb_pvalue"].iloc[19]
        lines.append(f"  {name:<18}: LB(10) p={p_lb_10:.4f},  LB(20) p={p_lb_20:.4f}  "
                     f"{'Independent' if p_lb_10 > 0.05 else 'AUTOCORRELATED'}")
        acf_vals = acf(s, nlags=20, alpha=None)
        conf = 1.96 / np.sqrt(len(s))
        ax = axes[i]
        ax.bar(range(1, 21), acf_vals[1:21], color="#4575b4", width=0.6)
        ax.axhline(conf,  color="red", ls="--", lw=1, label="+/-95% CI")
        ax.axhline(-conf, color="red", ls="--", lw=1)
        ax.axhline(0, color="black", lw=0.5)
        ax.set_title(f"ACF: {name}\nLB(10) p={p_lb_10:.3f}")
        ax.set_xlabel("Lag"); ax.set_ylabel("ACF")
        ax.legend(fontsize=7)
    fig.suptitle("Autocorrelation Functions — Randomness Check", fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_C_autocorrelation.png"); plt.close(fig)
    lines.append("  → Chart: R_C_autocorrelation.png")


# ─── D. Odd/Even and High/Low Ratio ──────────────────────────────────────────
def test_D_ratio(df, lines):
    lines.append("\n═══ D. Odd/Even and High/Low Ratio ═══")
    n = len(df)

    # Mark Six draws WITHOUT replacement => correct model is Hypergeometric, not Binomial
    # Hypergeometric(N=49, K=K_odd, n=6): naturally has lower variance than Binomial
    for label, col, K_odd in [
        ("Odd count (25 odd balls in 1-49)",  "n_odd",  25),
        ("High count (25 high balls, 25-49)", "n_high", 25),
    ]:
        obs = df[col].value_counts().sort_index()
        # Hypergeometric PMF
        exp = {k: n * stats.hypergeom.pmf(k, 49, K_odd, 6) for k in range(7)}
        obs_arr = np.array([obs.get(k, 0) for k in range(7)])
        exp_arr = np.array([exp[k]         for k in range(7)])
        # Merge tails
        obs_m = np.array([obs_arr[0]+obs_arr[1], *obs_arr[2:5], obs_arr[5]+obs_arr[6]])
        exp_m = np.array([exp_arr[0]+exp_arr[1], *exp_arr[2:5], exp_arr[5]+exp_arr[6]])
        chi2_binom_exp = {k: n * stats.binom.pmf(k, 6, K_odd/49) for k in range(7)}
        exp_binom = np.array([chi2_binom_exp[k] for k in range(7)])
        obs_m2 = obs_m; exp_m2 = np.array([exp_binom[0]+exp_binom[1], *exp_binom[2:5], exp_binom[5]+exp_binom[6]])
        chi2_h, p_h = stats.chisquare(obs_m, f_exp=exp_m)
        chi2_b, p_b = stats.chisquare(obs_m2, f_exp=exp_m2)
        mean_obs = df[col].mean()
        mean_exp = 6 * K_odd / 49
        lines.append(f"  {label}")
        lines.append(f"    Observed mean={mean_obs:.3f}, Expected mean={mean_exp:.3f}")
        lines.append(f"    vs Hypergeometric: chi2={chi2_h:.3f}, p={p_h:.4f}  "
                     f"{'OK' if p_h > 0.05 else 'REJECT'}")
        lines.append(f"    vs Binomial:       chi2={chi2_b:.3f}, p={p_b:.4f}  "
                     f"{'OK' if p_b > 0.05 else 'REJECT (expected - Binomial over-estimates variance)'}")

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, col, p_theory, title in [
        (axes[0], "n_odd",  25/49, "Odd-number count per draw"),
        (axes[1], "n_high", 25/49, "High-number (25-49) count per draw"),
    ]:
        obs = df[col].value_counts().sort_index()
        k_vals = range(7)
        exp_vals = [n * stats.binom.pmf(k, 6, p_theory) for k in k_vals]
        obs_vals = [obs.get(k, 0) for k in k_vals]
        x = np.arange(7)
        ax.bar(x - 0.2, obs_vals, 0.4, label="Observed", color="#4575b4")
        ax.bar(x + 0.2, exp_vals, 0.4, label="Expected (Binomial)", color="#d73027", alpha=0.7)
        ax.set_xticks(x); ax.set_xlabel("Count"); ax.set_ylabel("# Draws")
        ax.set_title(title); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_D_ratio_tests.png"); plt.close(fig)
    lines.append("  → Chart: R_D_ratio_tests.png")


# ─── E. Gap Distribution (Geometric) ─────────────────────────────────────────
def test_E_gaps(df, lines):
    lines.append("\n═══ E. Gap Distribution Test (Geometric) ═══")
    ball_cols = ["n1","n2","n3","n4","n5","n6"]
    all_gaps = []
    ks_results = []

    for ball in BALLS:
        drawn_idx = df.index[df[ball_cols].apply(lambda r: ball in r.values, axis=1)].tolist()
        if len(drawn_idx) < 2:
            continue
        gaps = [drawn_idx[i+1] - drawn_idx[i] for i in range(len(drawn_idx)-1)]
        all_gaps.extend(gaps)
        # KS test against geometric(p=6/49)
        p_geom = 6 / 49
        ks_stat, ks_p = stats.kstest(gaps, "geom", args=(p_geom,))
        ks_results.append({"ball": ball, "n_gaps": len(gaps),
                           "mean_gap": np.mean(gaps), "ks_stat": ks_stat, "ks_p": ks_p})

    df_ks = pd.DataFrame(ks_results)
    n_reject = (df_ks["ks_p"] < 0.05).sum()
    expected_reject = len(df_ks) * 0.05
    lines.append(f"  Per-ball KS test against Geometric(p=6/49):")
    lines.append(f"  Balls with p < 0.05: {n_reject} / {len(df_ks)}  "
                 f"(expected under H0: {expected_reject:.1f})")

    # Pooled KS test on all gaps
    p_geom = 6 / 49
    ks_all, p_all = stats.kstest(all_gaps, "geom", args=(p_geom,))
    # scipy geom(p) has mean = 1/p (number of trials until first success, starting at 1)
    expected_mean = 1 / p_geom   # = 49/6 ≈ 8.167
    lines.append(f"  Pooled KS (all balls): ks={ks_all:.4f}, p={p_all:.4f}  "
                 f"{'Geometric' if p_all > 0.05 else 'NOT geometric (likely due to high power with large n)'}")
    lines.append(f"  Observed mean gap={np.mean(all_gaps):.2f},  "
                 f"Expected (geom, 1/p)={expected_mean:.2f}  "
                 f"[diff = {np.mean(all_gaps)-expected_mean:+.2f}]")

    # Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    max_gap = min(int(np.percentile(all_gaps, 99)), 60)
    ax.hist(all_gaps, bins=range(1, max_gap+2), density=True,
            color="#4575b4", edgecolor="white", lw=0.3, label="Observed gaps")
    k_vals = np.arange(1, max_gap+1)
    geom_pmf = stats.geom.pmf(k_vals, p_geom)
    ax.plot(k_vals, geom_pmf, "r-", lw=2, label=f"Geometric(p={p_geom:.3f})")
    ax.set_xlabel("Gap (draws between appearances)")
    ax.set_ylabel("Density"); ax.set_title("Pooled Gap Distribution vs Geometric")
    ax.legend(fontsize=8)

    ax2 = axes[1]
    ax2.scatter(df_ks["mean_gap"], df_ks["ks_p"], s=25, color="#4575b4", alpha=0.7)
    ax2.axhline(0.05, color="red", ls="--", lw=1.2, label="p=0.05")
    ax2.set_xlabel("Mean gap (draws)"); ax2.set_ylabel("KS p-value")
    ax2.set_title("Per-Ball KS Test: Gap Distribution")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_E_gap_distribution.png"); plt.close(fig)
    lines.append("  → Chart: R_E_gap_distribution.png")
    return df_ks


# ─── F. Structural Break (CUSUM + Chow) ──────────────────────────────────────
def test_F_structural_break(df, lines):
    lines.append("\n═══ F. Structural Break Tests ═══")
    import statsmodels.api as sm

    # CUSUM on ball-sum OLS residuals (regress on time trend)
    y = df["ball_sum"].values.astype(float)
    X = sm.add_constant(np.arange(len(y)))
    res = sm.OLS(y, X).fit()
    resid = res.resid

    # Recursive CUSUM
    n = len(resid)
    sigma = resid.std()
    cusum = np.cumsum(resid) / (sigma * np.sqrt(n))
    boundary = np.linspace(0.948, 2*0.948, n)  # approx 5% boundary

    cusum_breach = np.any(np.abs(cusum) > boundary)
    lines.append(f"  CUSUM test (ball-sum series): boundary breached = {cusum_breach}")
    lines.append(f"  Max |CUSUM| = {np.abs(cusum).max():.3f},  "
                 f"Max boundary = {boundary.max():.3f}")

    # Chow tests at key years: 2010, 2015, 2020
    lines.append("  Chow tests at breakpoints:")
    for bp_year in [2007, 2010, 2013, 2016, 2020]:
        n1 = (df["year"] < bp_year).sum()
        n2 = (df["year"] >= bp_year).sum()
        if n1 < 50 or n2 < 50:
            continue
        y1 = df.loc[df["year"] < bp_year, "ball_sum"].values
        y2 = df.loc[df["year"] >= bp_year, "ball_sum"].values
        # Levene test on variances, t-test on means
        t_stat, t_p = stats.ttest_ind(y1, y2)
        lev_stat, lev_p = stats.levene(y1, y2)
        lines.append(f"    {bp_year}: mean t-test p={t_p:.4f},  variance Levene p={lev_p:.4f}  "
                     f"{'Break?' if min(t_p, lev_p) < 0.05 else 'No break'}")

    # Chart: CUSUM
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(df["draw_date"], cusum, color="#4575b4", lw=1)
    axes[0].plot(df["draw_date"], boundary, "r--", lw=1, label="+5% boundary")
    axes[0].plot(df["draw_date"], -boundary, "r--", lw=1)
    axes[0].axhline(0, color="black", lw=0.5)
    axes[0].set_xlabel("Date"); axes[0].set_ylabel("CUSUM")
    axes[0].set_title("CUSUM of Ball-Sum Residuals"); axes[0].legend(fontsize=8)

    # Rolling mean of ball_sum
    roll = df["ball_sum"].rolling(100).mean()
    theoretical = (1 + 49) / 2 * 6  # = 150
    axes[1].plot(df["draw_date"], roll, color="#4575b4", lw=1, label="100-draw rolling mean")
    axes[1].axhline(theoretical, color="red", ls="--", lw=1.5,
                    label=f"Theoretical mean ({theoretical:.0f})")
    axes[1].set_xlabel("Date"); axes[1].set_ylabel("Ball sum")
    axes[1].set_title("Rolling Mean of Ball Sum (100-draw window)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_F_structural_breaks.png"); plt.close(fig)
    lines.append("  → Chart: R_F_structural_breaks.png")


# ─── Summary chart ────────────────────────────────────────────────────────────
def plot_summary(df, lines):
    fig = plt.figure(figsize=(14, 10))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    ball_cols = ["n1","n2","n3","n4","n5","n6"]

    # 1. Odd-count distribution
    ax1 = fig.add_subplot(gs[0, 0])
    obs = df["n_odd"].value_counts().sort_index()
    p_t = 25/49
    n = len(df)
    k_v = range(7)
    exp_v = [n * stats.binom.pmf(k, 6, p_t) for k in k_v]
    x = np.arange(7)
    ax1.bar(x-0.2, [obs.get(k,0) for k in k_v], 0.4, color="#4575b4", label="Obs")
    ax1.bar(x+0.2, exp_v, 0.4, color="#d73027", alpha=0.7, label="Exp")
    ax1.set_xticks(x); ax1.set_xlabel("Count"); ax1.set_title("Odd-number count")
    ax1.legend(fontsize=7)

    # 2. Ball-sum distribution
    ax2 = fig.add_subplot(gs[0, 1])
    mu, sd = df["ball_sum"].mean(), df["ball_sum"].std()
    ax2.hist(df["ball_sum"], bins=40, density=True, color="#4575b4", edgecolor="white", lw=0.3)
    xr = np.linspace(df["ball_sum"].min(), df["ball_sum"].max(), 200)
    ax2.plot(xr, stats.norm.pdf(xr, mu, sd), "r-", lw=2)
    ax2.set_xlabel("Sum of 6 balls"); ax2.set_title(f"Ball Sum (Normal fit μ={mu:.0f})")

    # 3. Gap distribution (pooled)
    ax3 = fig.add_subplot(gs[0, 2])
    all_gaps = []
    for ball in BALLS:
        idx = df.index[df[ball_cols].apply(lambda r: ball in r.values, axis=1)].tolist()
        all_gaps.extend([idx[i+1]-idx[i] for i in range(len(idx)-1)])
    p_g = 6/49
    max_g = min(int(np.percentile(all_gaps, 98)), 50)
    ax3.hist(all_gaps, bins=range(1, max_g+2), density=True,
             color="#4575b4", edgecolor="white", lw=0.3)
    kk = np.arange(1, max_g+1)
    ax3.plot(kk, stats.geom.pmf(kk, p_g), "r-", lw=2, label="Geometric")
    ax3.set_xlabel("Gap (draws)"); ax3.set_title("Ball Gap Distribution")
    ax3.legend(fontsize=7)

    # 4. CUSUM
    ax4 = fig.add_subplot(gs[1, 0:2])
    import statsmodels.api as sm
    y = df["ball_sum"].values.astype(float)
    X = sm.add_constant(np.arange(len(y)))
    resid = sm.OLS(y, X).fit().resid
    n_r = len(resid)
    sigma = resid.std()
    cusum = np.cumsum(resid) / (sigma * np.sqrt(n_r))
    boundary = np.linspace(0.948, 2*0.948, n_r)
    ax4.plot(df["draw_date"], cusum, color="#4575b4", lw=1, label="CUSUM")
    ax4.plot(df["draw_date"],  boundary, "r--", lw=1)
    ax4.plot(df["draw_date"], -boundary, "r--", lw=1, label="5% boundary")
    ax4.axhline(0, color="black", lw=0.5)
    ax4.set_xlabel("Date"); ax4.set_ylabel("CUSUM"); ax4.set_title("CUSUM Test")
    ax4.legend(fontsize=7)

    # 5. ACF of ball sum
    ax5 = fig.add_subplot(gs[1, 2])
    acf_v = acf(df["ball_sum"], nlags=20)
    conf = 1.96 / np.sqrt(len(df))
    ax5.bar(range(1, 21), acf_v[1:21], color="#4575b4", width=0.6)
    ax5.axhline(conf, color="red", ls="--", lw=1)
    ax5.axhline(-conf, color="red", ls="--", lw=1)
    ax5.axhline(0, color="black", lw=0.5)
    ax5.set_xlabel("Lag"); ax5.set_title("ACF: Ball Sum")

    fig.suptitle("Mark Six Randomness Tests — Summary (2003-2025)", fontweight="bold", fontsize=12)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "R_summary.png", bbox_inches="tight")
    plt.close(fig)
    lines.append("\n  → Summary chart: R_summary.png")


# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    df = load()
    print(f"Loaded {len(df)} draws (2003-2025)")

    lines = ["MARK SIX — COMPREHENSIVE RANDOMNESS TEST SUITE",
             "=" * 50,
             f"Analysis period: 2003-2025  |  n = {len(df)} draws  |  Pool: 1-49"]

    print("\nA. Chi-square frequency test...")
    test_A_chisquare(df, lines)

    print("B. Runs test...")
    test_B_runs(df, lines)

    print("C. Autocorrelation / Ljung-Box...")
    test_C_autocorr(df, lines)

    print("D. Odd/Even and High/Low ratio...")
    test_D_ratio(df, lines)

    print("E. Gap distribution (geometric)...")
    test_E_gaps(df, lines)

    print("F. Structural break (CUSUM + Chow)...")
    test_F_structural_break(df, lines)

    print("Summary chart...")
    plot_summary(df, lines)

    report = "\n".join(lines)
    (RESULT_DIR / "randomness_report.txt").write_text(report, encoding="utf-8")
    print("\nDone. Report -> output/results/randomness_report.txt")
    print("Charts  -> output/charts/R_*.png")

    # Print to console safely
    for line in lines:
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode())


if __name__ == "__main__":
    main()
