"""
Exploratory analysis of Mark Six draw data.
Outputs charts to output/charts/ and summary to output/results/eda_summary.txt
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy import stats
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
CHART_DIR = Path(__file__).parent.parent / "output" / "charts"
RESULT_DIR = Path(__file__).parent.parent / "output" / "results"
CHART_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def load_data():
    df = pd.read_csv(DATA_DIR / "draws.csv", parse_dates=["draw_date"])
    df_long = pd.read_csv(DATA_DIR / "draw_numbers.csv", parse_dates=["draw_date"])
    return df, df_long


def plot_frequency(df_long):
    """Bar chart of each number's frequency vs theoretical expectation."""
    normal = df_long[~df_long["is_special"]]
    freq = normal.groupby("number").size()
    n_draws = df_long["draw_seq"].nunique()
    expected = n_draws * 6 / 49

    fig, ax = plt.subplots(figsize=(14, 5))
    colors = ["#d73027" if abs(freq[n] - expected) > 2 * np.sqrt(expected * (1 - 6/49))
              else "#4575b4" for n in range(1, 50)]
    ax.bar(range(1, 50), [freq.get(n, 0) for n in range(1, 50)], color=colors, width=0.8)
    ax.axhline(expected, color="red", linestyle="--", linewidth=1.5, label=f"Expected ({expected:.0f})")
    ax.set_xlabel("Ball Number")
    ax.set_ylabel("Frequency")
    ax.set_title("Mark Six: Ball Frequency (1993–2025) — Red bars = outside 2σ")
    ax.set_xticks(range(1, 50))
    ax.set_xticklabels(range(1, 50), fontsize=7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_ball_frequency.png")
    plt.close(fig)
    print("  Saved: 01_ball_frequency.png")
    return freq, expected, n_draws


def chi_square_test(freq, expected, n_draws):
    """Chi-square goodness of fit test."""
    observed = np.array([freq.get(n, 0) for n in range(1, 50)])
    exp_arr = np.full(49, expected)
    chi2, p_value = stats.chisquare(observed, f_exp=exp_arr)
    return chi2, p_value


def plot_draws_per_year(df):
    """Draws per year."""
    df["year"] = df["draw_date"].dt.year
    by_year = df.groupby("year").size()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.bar(by_year.index, by_year.values, color="#4575b4")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Draws")
    ax.set_title("Mark Six: Draws per Year")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_draws_per_year.png")
    plt.close(fig)
    print("  Saved: 02_draws_per_year.png")
    return by_year


def plot_prize7_winners(df):
    """Distribution of Tier 7 winner counts over time."""
    valid = df[df["p7u"].notna() & (df["p7u"] > 0)].copy()
    valid["year"] = valid["draw_date"].dt.year
    by_year = valid.groupby("year")["p7u"].median()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].hist(valid["p7u"], bins=60, color="#4575b4", edgecolor="white", linewidth=0.3)
    axes[0].set_xlabel("Tier-7 Winners per Draw")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of Tier-7 Winner Counts")

    axes[1].plot(by_year.index, by_year.values, marker="o", color="#d73027")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Median Tier-7 Winners")
    axes[1].set_title("Tier-7 Winners Over Time (proxy for sales volume)")
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_prize7_winners.png")
    plt.close(fig)
    print("  Saved: 03_prize7_winners.png")
    return valid


def plot_sum_distribution(df):
    """Distribution of sum of the 6 drawn numbers (should be approx normal)."""
    df["ball_sum"] = df[["n1", "n2", "n3", "n4", "n5", "n6"]].sum(axis=1)
    mu = df["ball_sum"].mean()
    std = df["ball_sum"].std()

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(df["ball_sum"], bins=40, density=True, color="#4575b4", edgecolor="white", linewidth=0.3, label="Observed")
    x = np.linspace(df["ball_sum"].min(), df["ball_sum"].max(), 200)
    ax.plot(x, stats.norm.pdf(x, mu, std), "r-", linewidth=2, label=f"Normal(μ={mu:.1f}, σ={std:.1f})")
    ax.set_xlabel("Sum of 6 Winning Numbers")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of 6-Ball Sum (Randomness Check)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_sum_distribution.png")
    plt.close(fig)
    print("  Saved: 04_sum_distribution.png")
    ks_stat, ks_p = stats.kstest(df["ball_sum"], "norm", args=(mu, std))
    return mu, std, ks_stat, ks_p


def check_prize_data_coverage(df):
    """Check which years have complete prize winner data."""
    df["year"] = df["draw_date"].dt.year
    coverage = df.groupby("year").apply(
        lambda g: (g["p7u"].notna() & (g["p7u"] > 0)).mean()
    ).reset_index()
    coverage.columns = ["year", "p7u_coverage"]
    return coverage


def main():
    print("Loading data...")
    df, df_long = load_data()
    n_draws = len(df)
    print(f"  {n_draws} draws, {df['draw_date'].min().date()} - {df['draw_date'].max().date()}")

    summary_lines = []
    summary_lines.append("=== MARK SIX EXPLORATORY ANALYSIS ===\n")
    summary_lines.append(f"Total draws: {n_draws}")
    summary_lines.append(f"Date range: {df['draw_date'].min().date()} to {df['draw_date'].max().date()}")
    summary_lines.append("")

    print("\n1. Ball frequency analysis...")
    freq, expected, _ = plot_frequency(df_long)
    chi2, p_chi2 = chi_square_test(freq, expected, n_draws)
    summary_lines.append("--- Ball Frequency Chi-Square Test ---")
    summary_lines.append(f"  Expected frequency per ball: {expected:.1f}")
    summary_lines.append(f"  Chi2 statistic: {chi2:.2f}")
    summary_lines.append(f"  p-value: {p_chi2:.4f}")
    summary_lines.append(f"  Interpretation: {'Cannot reject uniformity (p>0.05)' if p_chi2 > 0.05 else 'REJECT uniformity (p<=0.05)'}")
    most_freq = freq.idxmax()
    least_freq = freq.idxmin()
    summary_lines.append(f"  Most frequent ball: {most_freq} ({freq[most_freq]} times)")
    summary_lines.append(f"  Least frequent ball: {least_freq} ({freq[least_freq]} times)")
    summary_lines.append("")

    print("\n2. Draws per year...")
    by_year = plot_draws_per_year(df)

    print("\n3. Tier-7 winners distribution...")
    valid_prize = plot_prize7_winners(df)
    coverage = check_prize_data_coverage(df)
    full_cov = coverage[coverage["p7u_coverage"] > 0.9]
    summary_lines.append("--- Prize Data Coverage ---")
    summary_lines.append(f"  Draws with p7u data: {df['p7u'].notna().sum()} / {n_draws}")
    summary_lines.append(f"  Years with >90% coverage: {len(full_cov)} years")
    if len(full_cov) > 0:
        summary_lines.append(f"  Coverage period: {full_cov['year'].min()} - {full_cov['year'].max()}")
    summary_lines.append("")

    print("\n4. Sum distribution...")
    mu, std, ks_stat, ks_p = plot_sum_distribution(df)
    summary_lines.append("--- Ball Sum Distribution (Normality) ---")
    summary_lines.append(f"  Mean: {mu:.2f}, Std: {std:.2f}")
    summary_lines.append(f"  KS statistic: {ks_stat:.4f}, p-value: {ks_p:.4f}")
    summary_lines.append(f"  Interpretation: {'Normal (p>0.05)' if ks_p > 0.05 else 'Deviates from normal (p<=0.05)'}")
    summary_lines.append("")

    # Print coverage table
    summary_lines.append("--- p7u Coverage by Year (sample) ---")
    for _, row in coverage.iterrows():
        bar = "#" * int(row["p7u_coverage"] * 20)
        summary_lines.append(f"  {int(row['year'])}: {bar:<20} {row['p7u_coverage']:.0%}")

    out_path = RESULT_DIR / "eda_summary.txt"
    out_path.write_text("\n".join(summary_lines), encoding="utf-8")
    print(f"\nSummary saved -> {out_path}")
    print("\n".join(summary_lines))


if __name__ == "__main__":
    main()
