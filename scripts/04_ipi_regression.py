"""
Gambler's Fallacy Analysis - Draw-Level Regression
(corrected approach following Terrell 1994)

Dependent variable:  log(p7u_t / inv_t)  [tier-7 winners normalized by sales]
Key predictors:
  overlap_k_t = number of winning balls at draw t that were also drawn k draws ago
                (= sum_i drawn_i_t * drawn_i_{t-k})

Under the gambler's fallacy, players avoid recently drawn balls.
Draws where winning balls were drawn recently => fewer bets on those balls
=> fewer tier-7 winners => log(p7u/inv) is lower.
Prediction: beta_k < 0 for small k.

Also tests for "hot hand" / "due number" via mean-gap regression.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
CHART_DIR = Path(__file__).parent.parent / "output" / "charts"
RESULT_DIR = Path(__file__).parent.parent / "output" / "results"
CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
K_LAGS = 10


def load_clean():
    df = pd.read_csv(DATA_DIR / "draws.csv", parse_dates=["draw_date"])
    df["year"] = df["draw_date"].dt.year
    df = df[(df["year"] >= 2003) & df["p7u"].notna() & (df["p7u"] > 0)].copy()
    df = df.sort_values("draw_date").reset_index(drop=True)
    print(f"Analysis sample: {len(df)} draws, "
          f"{df['draw_date'].min().date()} - {df['draw_date'].max().date()}")
    return df


def build_draw_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each draw t, compute:
      - overlap_k: number of winning balls also drawn k lags ago
      - mean_gap: average number of draws since last appearance of each winning ball
      - log_norm_p7u: log(p7u / inv) normalized DV
    """
    ball_cols = ["n1", "n2", "n3", "n4", "n5", "n6"]

    drawn_sets = [set(row[c] for c in ball_cols) for _, row in df.iterrows()]

    records = []
    for t in range(K_LAGS, len(df)):
        row = df.iloc[t]
        cur_balls = drawn_sets[t]

        # Overlap features
        feat = {"t": t,
                "draw_date": row["draw_date"],
                "year": row["year"],
                "log_p7u": np.log(row["p7u"]),
                "log_inv": np.log(row["inv"]) if pd.notna(row["inv"]) and row["inv"] > 0 else np.nan,
                "snowball": int(row["snowball"]),
                }

        for k in range(1, K_LAGS + 1):
            feat[f"overlap_{k}"] = len(cur_balls & drawn_sets[t - k])

        # Mean gap: for each ball in cur_balls, find draws since last drawn
        gaps = []
        for ball in cur_balls:
            last_seen = None
            for s in range(t - 1, max(t - 200, -1), -1):
                if ball in drawn_sets[s]:
                    last_seen = t - s
                    break
            gaps.append(last_seen if last_seen else 200)
        feat["mean_gap"] = np.mean(gaps)
        feat["min_gap"] = np.min(gaps)
        feat["max_gap"] = np.max(gaps)

        records.append(feat)

    result = pd.DataFrame(records).dropna(subset=["log_inv"])
    result["log_norm_p7u"] = result["log_p7u"] - result["log_inv"]

    print(f"Draw-level dataset: {len(result)} draws")
    result.to_csv(DATA_DIR / "draw_features.csv", index=False)
    return result


def run_regression(feat: pd.DataFrame, label="Full Sample"):
    """OLS: log(p7u/inv) ~ overlap_1..K + snowball + year_trend"""
    print(f"\n--- Regression: {label} (n={len(feat)}) ---")

    overlap_cols = [f"overlap_{k}" for k in range(1, K_LAGS + 1)]
    X = feat[overlap_cols + ["snowball"]].copy()
    # Add linear year trend
    X["year_trend"] = feat["year"] - feat["year"].min()
    X = sm.add_constant(X)
    y = feat["log_norm_p7u"]

    model = sm.OLS(y, X).fit(cov_type="HC3")

    # Print concise results
    rows = []
    for k in range(1, K_LAGS + 1):
        col = f"overlap_{k}"
        c = model.params[col]
        se = model.bse[col]
        p = model.pvalues[col]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else " ns"
        rows.append({"lag": k, "coef": c, "se": se, "pvalue": p, "sig": sig})
        print(f"  overlap_{k:2d}: {c:+.5f}  SE={se:.5f}  p={p:.4f} {sig}")
    print(f"  R2={model.rsquared:.4f}  N={int(model.nobs)}")

    return model, pd.DataFrame(rows)


def run_gap_regression(feat: pd.DataFrame, label="Full Sample"):
    """Alternative: DV ~ mean_gap of drawn balls"""
    print(f"\n--- Gap regression: {label} ---")
    X = feat[["mean_gap", "snowball"]].copy()
    X["year_trend"] = feat["year"] - feat["year"].min()
    X = sm.add_constant(X)
    y = feat["log_norm_p7u"]
    model = sm.OLS(y, X).fit(cov_type="HC3")
    c = model.params["mean_gap"]
    p = model.pvalues["mean_gap"]
    print(f"  mean_gap: coef={c:+.6f}  p={p:.4f}")
    print(f"  Interpretation: {'Higher gap => MORE winners (due-number bias)' if c > 0 else 'Higher gap => FEWER winners'}")
    return model


def plot_overlap_coefficients(coef_tables: dict):
    """Compare lag coefficients across periods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {"Full Sample 2003-2025": "#4575b4",
              "2003-2013": "#74add1",
              "2014-2025": "#d73027"}

    # Left: full sample only
    ax = axes[0]
    df_full = coef_tables.get("Full Sample 2003-2025")
    if df_full is not None:
        ax.bar(df_full["lag"], df_full["coef"],
               yerr=1.96 * df_full["se"], capsize=3,
               color=["#d73027" if c < 0 else "#4575b4" for c in df_full["coef"]],
               width=0.7)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xlabel("Lag k (draws ago)")
        ax.set_ylabel("Coefficient (effect on log normalised winners)")
        ax.set_title("Gambler's Fallacy Test\n(Full Sample 2003-2025)")
        ax.set_xticks(range(1, K_LAGS + 1))

    # Right: sub-period comparison
    ax = axes[1]
    x = np.arange(1, K_LAGS + 1)
    width = 0.35
    for i, label in enumerate(["2003-2013", "2014-2025"]):
        df_sub = coef_tables.get(label)
        if df_sub is None:
            continue
        color = colors[label]
        ax.bar(x + (i - 0.5) * width, df_sub["coef"],
               width, yerr=1.96 * df_sub["se"],
               capsize=3, label=label, color=color, alpha=0.85)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Lag k (draws ago)")
    ax.set_ylabel("Coefficient")
    ax.set_title("Learning Over Time:\nGambler's Fallacy by Sub-Period")
    ax.set_xticks(x)
    ax.legend()

    fig.tight_layout()
    fig.savefig(CHART_DIR / "05_gambler_fallacy_results.png")
    plt.close(fig)
    print("\n  Saved: 05_gambler_fallacy_results.png")


def plot_overlap_distribution(feat: pd.DataFrame):
    """Distribution of overlap values."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for i, k in enumerate([1, 2, 5]):
        axes[i].hist(feat[f"overlap_{k}"], bins=range(0, 8),
                     color="#4575b4", edgecolor="white", align="left")
        expected = 6 * 6 / 49
        axes[i].axvline(expected, color="red", ls="--", label=f"E={expected:.2f}")
        axes[i].set_title(f"Overlap at lag {k}")
        axes[i].set_xlabel("# balls in common")
        axes[i].legend()
    fig.suptitle("Distribution of Winning Ball Overlaps Across Draws")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04b_overlap_distributions.png")
    plt.close(fig)
    print("  Saved: 04b_overlap_distributions.png")


def main():
    df = load_clean()

    feat_path = DATA_DIR / "draw_features.csv"
    if feat_path.exists():
        print("Loading cached draw features...")
        feat = pd.read_csv(feat_path, parse_dates=["draw_date"])
        print(f"  {len(feat)} draws loaded")
    else:
        feat = build_draw_features(df)

    plot_overlap_distribution(feat)

    coef_tables = {}
    model_full, ct_full = run_regression(feat, "Full Sample 2003-2025")
    coef_tables["Full Sample 2003-2025"] = ct_full

    for label, mask in [("2003-2013", feat["year"] <= 2013),
                        ("2014-2025", feat["year"] >= 2014)]:
        _, ct = run_regression(feat[mask], label)
        coef_tables[label] = ct

    run_gap_regression(feat)

    plot_overlap_coefficients(coef_tables)

    # Save full results
    summary_lines = ["=== GAMBLER'S FALLACY REGRESSION RESULTS ===\n"]
    for label, ct in coef_tables.items():
        summary_lines.append(f"\n--- {label} ---")
        for _, r in ct.iterrows():
            summary_lines.append(
                f"  lag{int(r['lag'])}: coef={r['coef']:+.5f}  SE={r['se']:.5f}  "
                f"p={r['pvalue']:.4f}  {r['sig']}"
            )
    (RESULT_DIR / "regression_results.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )
    print("\nResults saved -> output/results/regression_results.txt")


if __name__ == "__main__":
    main()
