"""
Download, parse, and clean all Mark Six historical data.
Outputs:
  data/processed/draws.csv     - one row per draw
  data/processed/draw_numbers.csv - one row per (draw, number) with is_special flag
"""

import requests
import pandas as pd
import json
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROC_DIR = Path(__file__).parent.parent / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

URL = "https://raw.githubusercontent.com/icelam/mark-six-data-visualization/master/data/all.json"


def parse_num(val: str) -> float:
    """Remove commas and cast to float."""
    try:
        return float(str(val).replace(",", ""))
    except Exception:
        return float("nan")


def main():
    print("Downloading all.json ...")
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    raw = r.json()
    raw_path = RAW_DIR / "all.json"
    raw_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  {len(raw)} records saved -> {raw_path}")

    records = []
    for item in raw:
        nums = [int(n) for n in item["no"]]
        special = int(item["sno"]) if item.get("sno") else None

        records.append({
            "draw_id": item["id"],
            "draw_date": item["date"],
            "n1": nums[0], "n2": nums[1], "n3": nums[2],
            "n4": nums[3], "n5": nums[4], "n6": nums[5],
            "special": special,
            "snowball": item.get("sbcode", "") != "",
            "inv": parse_num(item.get("inv", "")),
            # Prize amounts
            "p1": parse_num(item.get("p1", "")),
            "p2": parse_num(item.get("p2", "")),
            "p3": parse_num(item.get("p3", "")),
            "p4": parse_num(item.get("p4", "")),
            "p5": parse_num(item.get("p5", "")),
            "p6": parse_num(item.get("p6", "")),
            "p7": parse_num(item.get("p7", "")),
            # Winner counts (units; fractional due to half-unit bets)
            "p1u": parse_num(item.get("p1u", "")),
            "p2u": parse_num(item.get("p2u", "")),
            "p3u": parse_num(item.get("p3u", "")),
            "p4u": parse_num(item.get("p4u", "")),
            "p5u": parse_num(item.get("p5u", "")),
            "p6u": parse_num(item.get("p6u", "")),
            "p7u": parse_num(item.get("p7u", "")),
        })

    df = pd.DataFrame(records)
    df["draw_date"] = pd.to_datetime(df["draw_date"], errors="coerce")
    df = df.dropna(subset=["draw_date"])
    df = df.sort_values("draw_date").reset_index(drop=True)
    df["draw_seq"] = range(1, len(df) + 1)  # sequential draw index

    draws_path = PROC_DIR / "draws.csv"
    df.to_csv(draws_path, index=False)
    print(f"  {len(df)} draws saved -> {draws_path}")
    print(f"  Date range: {df['draw_date'].min().date()} to {df['draw_date'].max().date()}")

    # Long format: one row per (draw, number)
    rows_long = []
    for _, row in df.iterrows():
        for col in ["n1", "n2", "n3", "n4", "n5", "n6"]:
            rows_long.append({
                "draw_seq": row["draw_seq"],
                "draw_date": row["draw_date"],
                "number": row[col],
                "is_special": False,
            })
        if pd.notna(row["special"]):
            rows_long.append({
                "draw_seq": row["draw_seq"],
                "draw_date": row["draw_date"],
                "number": int(row["special"]),
                "is_special": True,
            })

    df_long = pd.DataFrame(rows_long)
    long_path = PROC_DIR / "draw_numbers.csv"
    df_long.to_csv(long_path, index=False)
    print(f"  {len(df_long)} rows saved -> {long_path}")

    print("\nData validation:")
    nums_only = df_long[~df_long["is_special"]]["number"]
    print(f"  Number range: {nums_only.min()} - {nums_only.max()}")
    print(f"  Unique numbers: {nums_only.nunique()}")
    print(f"  Draws with missing inv: {df['inv'].isna().sum()}")
    print(f"  Draws with missing p7u: {df['p7u'].isna().sum()}")


if __name__ == "__main__":
    main()
