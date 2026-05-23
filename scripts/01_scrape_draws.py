"""
Scrape Mark Six historical draw results from HKJC.
Saves to data/raw/draws_raw.csv
"""

import requests
import pandas as pd
import time
import re
from bs4 import BeautifulSoup
from pathlib import Path

OUT = Path(__file__).parent.parent / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


def fetch_results_page(year: int) -> list[dict]:
    """Fetch draw results for a given year from HKJC."""
    url = (
        "https://www.hkjc.com/marksix/en/results/marksixresultshistory.aspx"
        f"?year={year}"
    )
    try:
        r = SESSION.get(url, timeout=20)
        r.raise_for_status()
    except Exception as e:
        print(f"  [WARN] year={year}: {e}")
        return []

    soup = BeautifulSoup(r.text, "lxml")
    rows = []

    # HKJC result table rows
    for tr in soup.select("table.o_resultTable tr"):
        tds = tr.find_all("td")
        if len(tds) < 3:
            continue
        try:
            draw_no = tds[0].get_text(strip=True)
            draw_date = tds[1].get_text(strip=True)
            # Numbers are in spans or separate tds
            num_text = tds[2].get_text(" ", strip=True)
            nums = re.findall(r"\b(\d{1,2})\b", num_text)
            if len(nums) < 7:
                continue
            balls = [int(n) for n in nums[:7]]
            rows.append({
                "draw_no": int(draw_no),
                "draw_date": draw_date,
                "n1": balls[0], "n2": balls[1], "n3": balls[2],
                "n4": balls[3], "n5": balls[4], "n6": balls[5],
                "special": balls[6],
            })
        except Exception:
            continue
    return rows


def fetch_results_api(year: int) -> list[dict]:
    """Try HKJC JSON endpoint if available."""
    url = (
        "https://www.hkjc.com/marksix/getJSON.aspx"
        f"?type=results&year={year}"
    )
    try:
        r = SESSION.get(url, timeout=20)
        r.raise_for_status()
        data = r.json()
        rows = []
        for item in data:
            balls = item.get("no", [])
            if len(balls) < 7:
                continue
            rows.append({
                "draw_no": int(item.get("drawNo", 0)),
                "draw_date": item.get("drawDate", ""),
                "n1": int(balls[0]), "n2": int(balls[1]),
                "n3": int(balls[2]), "n4": int(balls[3]),
                "n5": int(balls[4]), "n6": int(balls[5]),
                "special": int(balls[6]),
            })
        return rows
    except Exception as e:
        print(f"  [WARN] API year={year}: {e}")
        return []


def main():
    all_rows = []
    current_year = 2025
    start_year = 1976

    for year in range(start_year, current_year + 1):
        print(f"Fetching year {year}...", end=" ")

        rows = fetch_results_api(year)
        if not rows:
            rows = fetch_results_page(year)

        print(f"{len(rows)} draws")
        all_rows.extend(rows)
        time.sleep(0.5)

    df = pd.DataFrame(all_rows)
    if df.empty:
        print("ERROR: No data collected.")
        return

    df = df.drop_duplicates("draw_no").sort_values("draw_no").reset_index(drop=True)
    df["draw_date"] = pd.to_datetime(df["draw_date"], errors="coerce")

    out_path = OUT / "draws_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved {len(df)} draws -> {out_path}")
    print(df.tail())


if __name__ == "__main__":
    main()
