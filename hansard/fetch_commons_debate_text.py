"""
WHAT THIS SCRIPT DOES
----------------------
Collects the FULL cleaned text for every Commons debate section found by
collect_all_debates.py -- no phrase matching, no truncation. This is for
when you want to do your own matching/analysis downstream rather than
reusing filter_second_readings_by_content.py's "Second Reading" check.

Reuses the exact same per-debate content cache
(--content-cache-dir/debate_<id>.json) as filter_second_readings_by_content.py,
on purpose: if you already ran that script over the full all_debates set,
every Commons debate's content is very likely already cached, so pointing
this script at the SAME --content-cache-dir makes this run almost free --
cache hits make no network call at all, only genuinely missing debates
get fetched.

Text extraction: same method as chunk_debate_text.py / filter_second_
readings_by_content.py -- drop any item whose Value contains "span id"
(pure column-number markers), strip HTML from the rest, concatenate in
OrderInSection order. Unlike filter_second_readings_by_content.py, there
is NO character cap here -- the full debate's text is kept.

RESUMABLE BY DESIGN, same month-based pattern as the rest of this
project: one commons_debate_text_YYYY-MM.csv per calendar month (grouped
from each debate's own SittingDate, not re-derived from a date-range
argument, since the debates to process are already fixed by
--debates-dir), skipped on a re-run if that month's file already exists.

Menu of what happens when you run this file, in order:
  1. Load every all_debates_*.csv in --debates-dir, combine, drop
     duplicate DebateSectionExtId, keep only House == "Commons".
  2. Group the kept rows by calendar month (from SittingDate).
  3. For each month, in order: skip if already done.
  4. Otherwise, for each debate in that month: get its content (cache hit
     or fresh fetch), extract the full cleaned text.
  5. Save that month's rows (debate metadata + CleanText) to its own file
     before moving on.
  6. Print a summary: how many debates processed, how many were already
     cached vs freshly fetched, how many content-fetch failures.

Usage:
    python fetch_commons_debate_text.py --debates-dir all_debates --content-cache-dir debate_content_cache --output-dir commons_debate_text
"""

import argparse
import glob
import json
import os
import re
import time

import pandas as pd
import requests

BASE_URL = "https://hansard-api.parliament.uk"
DEBATE_FIELDS = ["DebateSection", "SittingDate", "House", "Title", "Rank", "DebateSectionExtId"]


def strip_html(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_with_retry(url, max_attempts=3):
    for attempt in range(1, max_attempts + 1):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.RequestException as exc:
            if attempt == max_attempts:
                raise
            wait = 2 ** attempt
            print(f"    request failed ({exc}); retrying in {wait}s (attempt {attempt}/{max_attempts})")
            time.sleep(wait)


def get_debate_content(debate_id, cache_dir, sleep_seconds=0.2):
    """Returns (content, status). status is "cached", "fetched", or "failed: <reason>"."""
    cache_path = os.path.join(cache_dir, f"debate_{debate_id}.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            return json.load(f), "cached"

    url = f"{BASE_URL}/debates/debate/{debate_id}.json"
    try:
        data = fetch_with_retry(url)
    except requests.RequestException as exc:
        return None, f"failed: {exc}"
    finally:
        time.sleep(sleep_seconds)

    with open(cache_path, "w") as f:
        json.dump(data, f, indent=2)
    return data, "fetched"


def extract_full_text(debate_json, min_item_chars=10):
    # Strip HTML FIRST, then decide whether an item is real content from the
    # CLEANED length -- see filter_second_readings_by_content.py's
    # extract_clean_text for why: column-number markers are frequently
    # embedded INLINE inside a long paragraph, not only as their own
    # standalone item, so searching the raw HTML for "span id" before
    # stripping threw away whole substantive paragraphs.
    items = sorted(debate_json.get("Items", []), key=lambda item: item.get("OrderInSection") or 0)
    pieces = []
    for item in items:
        raw_value = item.get("Value") or ""
        clean = strip_html(raw_value)
        if len(clean) < min_item_chars:
            continue
        pieces.append(clean)
    return " ".join(pieces)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debates-dir", required=True, help="Folder of all_debates_YYYY-MM.csv from collect_all_debates.py")
    parser.add_argument("--content-cache-dir", required=True, help="Reuse the cache dir from filter_second_readings_by_content.py if you have one -- cache hits need no network call.")
    parser.add_argument("--output-dir", required=True, help="Folder to save one commons_debate_text_YYYY-MM.csv per month into.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.content_cache_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.debates_dir, "all_debates_*.csv")))
    if not files:
        raise SystemExit(f"No all_debates_*.csv files found in {args.debates_dir} -- run collect_all_debates.py first.")

    debates = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    debates = debates.dropna(subset=["DebateSectionExtId"]).drop_duplicates(subset=["DebateSectionExtId"])
    commons = debates[debates["House"] == "Commons"].copy()
    print(f"{len(debates)} unique debate(s) total; {len(commons)} with House == 'Commons'.")

    commons["month"] = commons["SittingDate"].astype(str).str[:7]
    months = sorted(commons["month"].unique())
    print(f"Spanning {len(months)} calendar month(s): {months[0]} to {months[-1]}\n")

    n_cached = 0
    n_fetched = 0
    n_failed = 0

    for month_i, month in enumerate(months, start=1):
        out_file = os.path.join(args.output_dir, f"commons_debate_text_{month}.csv")
        if os.path.exists(out_file):
            print(f"[{month_i}/{len(months)}] {month}: already done, skipping")
            continue

        month_rows = commons[commons["month"] == month]
        print(f"[{month_i}/{len(months)}] {month}: {len(month_rows)} Commons debate(s)")

        rows = []
        for row in month_rows.itertuples(index=False):
            content, status = get_debate_content(row.DebateSectionExtId, args.content_cache_dir)
            if status == "cached":
                n_cached += 1
            elif status == "fetched":
                n_fetched += 1
            else:
                n_failed += 1

            text = extract_full_text(content) if content is not None else ""
            rows.append({
                "DebateSection": row.DebateSection,
                "SittingDate": row.SittingDate,
                "House": row.House,
                "Title": row.Title,
                "Rank": row.Rank,
                "DebateSectionExtId": row.DebateSectionExtId,
                "FetchStatus": status,
                "CleanText": text,
            })

        pd.DataFrame(rows).to_csv(out_file, index=False)
        print(f"  saved {len(rows)} row(s) to {out_file}")

    print(f"\n{'=' * 60}")
    print(f"Done this run: {n_cached} cache hit(s), {n_fetched} freshly fetched, {n_failed} failure(s).")
    print(f"Per-month files are in {args.output_dir}")
    print(f"To combine them later:\n"
          f"  import glob, pandas as pd\n"
          f"  commons_text = pd.concat([pd.read_csv(f) for f in glob.glob('{args.output_dir}/commons_debate_text_*.csv')])")


if __name__ == "__main__":
    main()
