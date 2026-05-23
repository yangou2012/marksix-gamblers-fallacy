"""
Robustness checks:
  1. Placebo test: shuffle draw dates -> coefficients should vanish
  2. Snowball-only vs non-snowball subsamples
  3. Alternative DV: log(p7u) with log(inv) as control (instead of pre-normalizing)
  4. Tier-6 winners as alternative DV (match 3+special)
  5. Year-by-year rolling regression to trace effect over time
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
CHART_DIR = Path(__file__).parent.parent / "output" / "charts"
RESULT_DIR = Path(__file__).parent.parent / "output" / "results"

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
K_LAGS = 10
N_PLACEBO = 500
RNG = np.random.default_rng(42)


def load():
    feat = pd.read_csv(DATA_DIR / "draw_features.csv", parse_dates=["draw_date"])
    df = pd.read_csv(DATA_DIR / "draws.csv", parse_dates=["draw_date"])
    df["year"] = df["draw_date"].dt.year
    df = df[(df["year"] >= 2003) & df["p7u"].notna() & (df["p7u"] > 0)].sort_values("draw_date").reset_index(drop=True)
    return feat, df


def quick_ols(feat, dv="log_norm_p7u"):
    overlap_cols = [f"overlap_{k}" for k in range(1, K_LAGS + 1)]
    X = feat[overlap_cols + ["snowball"]].copy()
    X["year_trend"] = feat["year"] - 2003
    X = sm.add_constant(X)
    y = feat[dv]
    m = sm.OLS(y, X).fit(cov_type="HC3")
    return {f"b{k}": m.params[f"overlap_{k}"] for k in range(1, K_LAGS + 1)} | {"b1_p": m.pvalues["overlap_1"]}


# ── 1. Placebo test ──────────────────────────────────────────────────────────
def placebo_test(feat):
    print("\n=== 1. Placebo Test (shuffle draw dates, N=500) ===")
    real_b1 = quick_ols(feat)["b1"]

    placebo_b1s = []
    for _ in range(N_PLACEBO):
        shuffled = feat.copy()
        overlap_cols = [f"overlap_{k}" for k in range(1, K_LAGS + 1)]
        shuffled[overlap_cols] = feat[overlap_cols].sample(frac=1, random_state=None).values
        placebo_b1s.append(quick_ols(shuffled)["b1"])

    placebo_b1s = np.array(placebo_b1s)
    p_placebo = (placebo_b1s <= real_b1).mean()
    print(f"  Real b1 = {real_b1:.5f}")
    print(f"  Placebo mean = {placebo_b1s.mean():.5f}, SD = {placebo_b1s.std():.5f}")
    print(f"  Permutation p-value = {p_placebo:.4f}")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(placebo_b1s, bins=40, color="#4575b4", edgecolor="white", linewidth=0.3, density=True)
    ax.axvline(real_b1, color="#d73027", linewidth=2, label=f"Real β₁ = {real_b1:.4f}")
    ax.axvline(placebo_b1s.mean(), color="gray", linewidth=1, linestyle="--", label="Placebo mean")
    ax.set_xlabel("β₁ coefficient")
    ax.set_ylabel("Density")
    ax.set_title(f"Placebo Test: β₁ under shuffled overlaps (N={N_PLACEBO})\nPermutation p = {p_placebo:.4f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / "06_placebo_test.png")
    plt.close(fig)
    print("  Saved: 06_placebo_test.png")
    return p_placebo, real_b1, placebo_b1s.mean()


# ── 2. Snowball subsample ────────────────────────────────────────────────────
def snowball_check(feat):
    print("\n=== 2. Snowball vs Non-Snowball ===")
    for label, mask in [("Non-Snowball", feat["snowball"] == 0),
                        ("Snowball", feat["snowball"] == 1)]:
        sub = feat[mask]
        if len(sub) < 50:
            print(f"  {label}: too few obs ({len(sub)}), skip")
            continue
        res = quick_ols(sub)
        print(f"  {label} (n={len(sub)}): b1={res['b1']:+.5f}  p={res['b1_p']:.4f}")


# ── 3. Alternative DV ────────────────────────────────────────────────────────
def alternative_dv(feat, df):
    print("\n=== 3. Alternative DV: log(p7u) with log(inv) as control ===")
    # Merge p6u for tier-6 winners
    extra = df[["draw_date", "p6u", "p5u"]].copy()
    feat2 = feat.merge(extra, on="draw_date", how="left")

    for dv_label, dv_col, add_inv in [
        ("log(p7u) + inv control", "log_p7u", True),
    ]:
        overlap_cols = [f"overlap_{k}" for k in range(1, K_LAGS + 1)]
        X = feat2[overlap_cols + ["snowball"]].copy()
        X["year_trend"] = feat2["year"] - 2003
        if add_inv:
            X["log_inv"] = feat2["log_inv"]
        X = sm.add_constant(X)
        y = feat2["log_p7u"]
        m = sm.OLS(y, X).fit(cov_type="HC3")
        b1 = m.params["overlap_1"]
        p1 = m.pvalues["overlap_1"]
        print(f"  {dv_label}: b1={b1:+.5f}  p={p1:.4f}")

    # Tier-6 (if available)
    valid6 = feat2[feat2["p6u"].notna() & (feat2["p6u"] > 0)].copy()
    if len(valid6) > 100:
        valid6["log_p6u"] = np.log(valid6["p6u"])
        valid6["log_norm_p6u"] = valid6["log_p6u"] - valid6["log_inv"]
        res6 = quick_ols(valid6, dv="log_norm_p6u")
        print(f"  Tier-6 DV: b1={res6['b1']:+.5f}  p={res6['b1_p']:.4f}  (n={len(valid6)})")


# ── 4. Rolling 3-year regression ─────────────────────────────────────────────
def rolling_regression(feat):
    print("\n=== 4. Rolling 3-Year Regression ===")
    years = sorted(feat["year"].unique())
    rolling_b1 = []
    rolling_se = []
    rolling_yrs = []

    for i in range(len(years) - 2):
        window_years = years[i:i+3]
        sub = feat[feat["year"].isin(window_years)]
        if len(sub) < 50:
            continue
        overlap_cols = [f"overlap_{k}" for k in range(1, K_LAGS + 1)]
        X = sub[overlap_cols + ["snowball"]].copy()
        X["year_trend"] = sub["year"] - sub["year"].min()
        X = sm.add_constant(X)
        y = sub["log_norm_p7u"]
        m = sm.OLS(y, X).fit(cov_type="HC3")
        rolling_b1.append(m.params["overlap_1"])
        rolling_se.append(m.bse["overlap_1"])
        rolling_yrs.append(window_years[1])  # mid-year of window

    rolling_b1 = np.array(rolling_b1)
    rolling_se = np.array(rolling_se)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(rolling_yrs, rolling_b1, "o-", color="#d73027", label="β₁ (overlap_1)")
    ax.fill_between(rolling_yrs,
                    rolling_b1 - 1.96 * rolling_se,
                    rolling_b1 + 1.96 * rolling_se,
                    alpha=0.2, color="#d73027")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Year (centre of 3-year window)")
    ax.set_ylabel("β₁ coefficient")
    ax.set_title("Rolling 3-Year Regression: Gambler's Fallacy Intensity Over Time")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / "07_rolling_regression.png")
    plt.close(fig)
    print("  Saved: 07_rolling_regression.png")
    return rolling_yrs, rolling_b1


def main():
    feat, df = load()

    p_placebo, real_b1, placebo_mean = placebo_test(feat)
    snowball_check(feat)
    alternative_dv(feat, df)
    rolling_yrs, rolling_b1 = rolling_regression(feat)

    # Save robustness summary
    lines = ["=== ROBUSTNESS CHECKS ===\n"]
    lines.append(f"1. Placebo test: real b1={real_b1:.5f}, placebo mean={placebo_mean:.5f}, perm p={p_placebo:.4f}")
    lines.append("2. Snowball/Non-Snowball: see console output")
    lines.append("3. Alternative DVs: see console output")
    lines.append("4. Rolling regression: trend saved to 07_rolling_regression.png")
    lines.append(f"\nRolling b1 range: [{min(rolling_b1):.5f}, {max(rolling_b1):.5f}]")
    neg_frac = np.mean(np.array(rolling_b1) < 0)
    lines.append(f"Fraction of rolling windows with b1 < 0: {neg_frac:.0%}")
    (RESULT_DIR / "robustness.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
