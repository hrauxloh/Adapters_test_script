"""
WHAT THIS SCRIPT DOES
----------------------
Step 2 of the Second Reading pipeline: takes every debate section
collect_all_debates.py found and keeps only the ones that are genuinely a
Bill's Second Reading, by fetching each debate's REAL CONTENT and
checking whether ANY of --phrases (case-insensitive) -- by default
"Bill be now read a second time", "Bill be read a second time", "read a
second time" -- appears in its first --chars characters (2000 by
default). These are the actual procedural wordings read out at the
start of a Second Reading debate, so this is a far more reliable signal
than the title-text guess collect_second_readings.py relied on (and that
approach found zero matches against live data anyway). Note that "read a
second time" alone is a substring of the other two defaults, so in
practice it does most of the matching -- the other two are kept mainly
so MatchedPhrase shows which exact wording appeared, for auditing.

WARNING ON COST: this makes one API call PER DEBATE SECTION, not per
month -- collect_all_debates.py's output can easily be tens of thousands
of rows across a multi-year range, so this can take hours. Each fetched
debate's raw JSON is cached to its own file in --content-cache-dir
(debate_<id>.json, same naming as fetch_debate_transcripts.py) the moment
it's fetched, so:
  - a re-run after an interruption only re-fetches what's missing,
  - re-running with a DIFFERENT --phrase or --chars is instant (no new
    network calls at all), since it just re-reads the cache.
Strongly recommended: do a small date-range test run first (a month or
two) before pointing this at years of data.

Text extraction from a debate's raw JSON: same method as
chunk_debate_text.py -- drop any item whose Value contains "span id"
(pure column-number markers), strip HTML from the rest, and concatenate
in OrderInSection order. The phrase check runs against the first --chars
characters of that concatenated, cleaned text.

Menu of what happens when you run this file, in order:
  1. Load every all_debates_*.csv in --debates-dir, combine, drop
     duplicate DebateSectionExtId (the same debate can appear in more
     than one monthly file only if date boundaries overlap, which
     shouldn't happen, but de-duplicating is cheap insurance).
  2. For each unique debate, in order: if its content is already cached,
     use it; otherwise fetch /debates/debate/{id}.json and cache it.
  3. Extract and clean the text, check the phrase against the first
     --chars characters.
  4. Save ALL results (one row per debate, with a Matched column and a
     preview of the checked text) to --all-results-output, for auditing
     -- not just the matches, so false negatives/positives are visible.
  5. Save just the matched rows to --output.
  6. Print a summary: how many debates processed, how many matched, how
     many content-fetch failures.

Usage:
    python filter_second_readings_by_content.py --debates-dir all_debates --content-cache-dir debate_content_cache --output second_readings_matched.csv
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
DEFAULT_PHRASES = [
    "bill be now read a second time",
    "bill be read a second time",
    "read a second time",
]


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
    """Returns the raw debate JSON, using the on-disk cache if present."""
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


def extract_clean_text(debate_json, max_chars, min_item_chars=10):
    # Strip HTML FIRST, then decide whether an item is real content from the
    # CLEANED length -- not by searching the raw HTML for "span id" before
    # stripping. Column-number markers are frequently embedded INLINE inside
    # a long paragraph (every time a speech crosses a printed column
    # boundary), not only as their own standalone item; checking the raw
    # value would throw away the whole paragraph just because one marker is
    # embedded in it. strip_html already turns an inline <span> into
    # whitespace, so the real text around it survives -- min_item_chars only
    # drops items that are PURELY a marker with nothing else (empty/tiny
    # after stripping).
    items = sorted(debate_json.get("Items", []), key=lambda item: item.get("OrderInSection") or 0)
    pieces = []
    for item in items:
        raw_value = item.get("Value") or ""
        clean = strip_html(raw_value)
        if len(clean) < min_item_chars:
            continue
        pieces.append(clean)
        if sum(len(p) for p in pieces) >= max_chars:
            break
    return " ".join(pieces)[:max_chars]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--debates-dir", required=True, help="Folder of all_debates_YYYY-MM.csv from collect_all_debates.py")
    parser.add_argument("--content-cache-dir", required=True, help="Folder to cache each debate's raw JSON (resumable)")
    parser.add_argument(
        "--phrases", nargs="+", default=DEFAULT_PHRASES,
        help="Matched case-insensitively against the first --chars characters -- a debate is kept if ANY phrase matches.",
    )
    parser.add_argument("--chars", type=int, default=2000)
    parser.add_argument("--output", default="second_readings_matched.csv")
    parser.add_argument("--all-results-output", default="second_readings_content_check_all.csv")
    args = parser.parse_args()

    os.makedirs(args.content_cache_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.debates_dir, "all_debates_*.csv")))
    if not files:
        raise SystemExit(f"No all_debates_*.csv files found in {args.debates_dir} -- run collect_all_debates.py first.")

    debates = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    before = len(debates)
    debates = debates.dropna(subset=["DebateSectionExtId"]).drop_duplicates(subset=["DebateSectionExtId"])
    print(f"Loaded {before} row(s) from {len(files)} file(s); {len(debates)} unique debate(s) after de-duplication.")

    phrases_lower = [p.lower() for p in args.phrases]
    rows = []
    n_matched = 0
    n_failed = 0

    for i, row in enumerate(debates.itertuples(index=False), start=1):
        debate_id = row.DebateSectionExtId
        content, status = get_debate_content(debate_id, args.content_cache_dir)

        if content is None:
            n_failed += 1
            rows.append({**row._asdict(), "Matched": False, "MatchedPhrase": "", "FetchStatus": status, "CheckedTextPreview": ""})
            if i % 50 == 0 or i == len(debates):
                print(f"  [{i}/{len(debates)}] processed ({n_matched} matched so far, {n_failed} fetch failure(s))")
            continue

        checked_text = extract_clean_text(content, args.chars)
        checked_text_lower = checked_text.lower()
        matched_phrases = [p for p, p_lower in zip(args.phrases, phrases_lower) if p_lower in checked_text_lower]
        matched = bool(matched_phrases)
        if matched:
            n_matched += 1
        rows.append({
            **row._asdict(),
            "Matched": matched,
            "MatchedPhrase": "; ".join(matched_phrases),
            "FetchStatus": status,
            "CheckedTextPreview": checked_text[:200],
        })

        if i % 50 == 0 or i == len(debates):
            print(f"  [{i}/{len(debates)}] processed ({n_matched} matched so far, {n_failed} fetch failure(s))")

    all_results = pd.DataFrame(rows)
    all_results.to_csv(args.all_results_output, index=False)
    matched_only = all_results[all_results["Matched"]].drop(columns=["Matched", "FetchStatus", "CheckedTextPreview"])
    matched_only.to_csv(args.output, index=False)

    print(f"\n{'=' * 60}")
    print(f"Processed {len(debates)} debate(s): {n_matched} matched one of {args.phrases!r} in the first {args.chars} "
          f"character(s), {n_failed} content-fetch failure(s).")
    print(f"All results (incl. non-matches, for auditing) saved to {args.all_results_output}")
    print(f"Matched-only rows saved to {args.output}")


if __name__ == "__main__":
    main()
