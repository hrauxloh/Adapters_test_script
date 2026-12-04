"""
WHAT THIS SCRIPT DOES
----------------------
Step 1 of a two-step Second Reading pipeline (collect_second_readings.py's
searchTerm="Second Reading" approach found ZERO results against the live
API for 2020-present, confirmed by a real request: {"Results": [],
"TotalResultCount": 0} -- so that approach is abandoned, not trusted).

This script makes no attempt to identify Second Readings at all -- it
just pulls EVERY debate section in [--start-date, --end-date], with no
searchTerm and no title filtering, so nothing can be silently missed by a
server-side filter whose behaviour was never confirmed. Step 2
(filter_second_readings_by_content.py) does the actual Second Reading
identification, by fetching each debate's real content and checking for
the formal motion text ("Bill be now read a second time").

Same month-chunked, resumable pattern as collect_divisions.py /
collect_second_readings.py, for the same confirmed reason (hansard-api's
search endpoint silently caps how far a big date range's pagination
reaches).

WARNING ON VOLUME: with no filter at all, this will likely save many
thousands of rows across a multi-year range -- every oral question,
statement, and adjournment debate counts as its own debate section, not
just substantive bill debates. That's expected and fine; filtering down
to Second Readings happens in step 2, from each row's actual content, not
here.

Menu of what happens when you run this file, in order:
  1. Split [--start-date, --end-date] into calendar-month chunks.
  2. For each month, in order: skip if already done.
  3. Otherwise, page through /search/debates.json for that month (date
     range only -- no searchTerm, no house filter unless --house is
     given), stopping on the first empty page -- never trusting
     TotalResultCount.
  4. Save that month's rows to its own file before moving on.
  5. Print a final summary and a snippet for combining all months.

Usage:
    python collect_all_debates.py --start-date 2021-01-01 --output-dir all_debates
"""

import argparse
import calendar
import os
import time
from datetime import date

import pandas as pd
import requests

BASE_URL = "https://hansard-api.parliament.uk"
SEARCH_PATH = "/search/debates.json"

# Confirmed fields on a debate search result (hansard/README.md).
DEBATE_FIELDS = ["DebateSection", "SittingDate", "House", "Title", "Rank", "DebateSectionExtId"]


def month_chunks(start_date, end_date):
    start = date.fromisoformat(start_date)
    end = date.fromisoformat(end_date)
    current = date(start.year, start.month, 1)

    while current <= end:
        last_day = calendar.monthrange(current.year, current.month)[1]
        chunk_start = max(current, start)
        chunk_end = min(date(current.year, current.month, last_day), end)
        yield chunk_start.isoformat(), chunk_end.isoformat()

        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)


def fetch_with_retry(url, params=None, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == max_attempts:
                raise
            wait = 2 ** attempt
            print(f"    request failed ({exc}); retrying in {wait}s (attempt {attempt}/{max_attempts})")
            time.sleep(wait)


def fetch_month_debates(start_date, end_date, house, take=50, sleep_seconds=0.2):
    all_results = []
    skip = 0
    page = 1

    while True:
        params = {
            "queryParameters.startDate": start_date,
            "queryParameters.endDate": end_date,
            "queryParameters.skip": skip,
            "queryParameters.take": take,
        }
        if house:
            params["queryParameters.house"] = house

        try:
            data = fetch_with_retry(f"{BASE_URL}{SEARCH_PATH}", params)
        except requests.RequestException as exc:
            print(f"  Giving up on page {page} after retries: {exc}")
            print(f"  Returning the {len(all_results)} result(s) collected so far this month.")
            break

        results = (data or {}).get("Results", []) if isinstance(data, dict) else []
        print(f"  page {page} (skip={skip}): {len(results)} result(s) "
              f"(TotalResultCount reported: {(data or {}).get('TotalResultCount')})")
        if not results:
            break

        all_results.extend(results)
        skip += take
        page += 1
        time.sleep(sleep_seconds)  # be polite to a public API, don't hammer it

    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", default="2021-01-01", help="YYYY-MM-DD")
    parser.add_argument("--end-date", default=date.today().isoformat(), help="YYYY-MM-DD")
    parser.add_argument("--house", default=None, choices=["Commons", "Lords"])
    parser.add_argument("--take", type=int, default=50, help="Results per page.")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Folder to save one all_debates_YYYY-MM.csv per month into.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    chunks = list(month_chunks(args.start_date, args.end_date))
    print(f"Splitting {args.start_date} to {args.end_date} into {len(chunks)} month-chunk(s). "
          "No searchTerm, no title filter -- every debate section gets saved.\n")

    total = 0
    skipped_months = 0

    for chunk_i, (chunk_start, chunk_end) in enumerate(chunks, start=1):
        month_label = chunk_start[:7]
        out_file = os.path.join(args.output_dir, f"all_debates_{month_label}.csv")

        if os.path.exists(out_file):
            skipped_months += 1
            continue

        print(f"\n{'=' * 60}\nMonth {chunk_i}/{len(chunks)}: {chunk_start} to {chunk_end}\n{'=' * 60}")

        results = fetch_month_debates(chunk_start, chunk_end, args.house, args.take)
        total += len(results)

        rows = [{field: r.get(field) for field in DEBATE_FIELDS} for r in results]
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=DEBATE_FIELDS)
        df.to_csv(out_file, index=False)
        print(f"Saved {len(rows)} debate section(s) to {out_file}")

    print(f"\n{'=' * 60}")
    print(f"Done this run: {total} debate section(s) saved ({skipped_months} already-done month(s) skipped).")
    print(f"Per-month files are in {args.output_dir}")
    print(f"To combine them later:\n"
          f"  import glob, pandas as pd\n"
          f"  all_debates = pd.concat([pd.read_csv(f) for f in glob.glob('{args.output_dir}/all_debates_*.csv')])")


if __name__ == "__main__":
    main()
