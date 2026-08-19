"""
Fetches HDB resale transaction data directly from data.gov.sg's API, replacing the
manual CSV-download workflow. Writes CSVs into --data-dir using the exact same
filenames the notebook already expects, so nothing downstream needs to change.

API reference: https://guide.data.gov.sg/developer-guide/dataset-apis/search-and-filter-within-dataset
Verified live against the actual endpoint on 2026-08-19 (see conversation notes) —
this dataset's fields, response shape, and pagination all confirmed working.

Usage:
    python fetch_hdb_data.py                    # fetch (cached datasets skipped if present)
    python fetch_hdb_data.py --force-refresh     # refetch everything, ignore cache
    python fetch_hdb_data.py --data-dir ../data  # write elsewhere
"""
import argparse
import os
import sys
import time

import pandas as pd
import requests

API_BASE = "https://data.gov.sg/api/action/datastore_search"
PAGE_SIZE = 10_000
MAX_RETRIES = 5
BACKOFF_BASE_SECONDS = 2

# Five source datasets making up the full HDB resale history. Only the last one
# ("live": True) is continuously updated by HDB — the other four are frozen
# historical files (data.gov.sg shows them unchanged since Aug 2024), so we cache
# them locally after the first fetch instead of re-downloading every run.
DATASETS = [
    {
        "filename": "Resale_Flat_Prices__Based_on_Approval_Date___1990_-_1999.csv",
        "resource_id": "d_ebc5ab87086db484f88045b47411ebc5",
        "label": "1990-1999 (Approval Date)",
        "live": False,
    },
    {
        "filename": "Resale_Flat_Prices__Based_on_Approval_Date___2000_-_Feb_2012.csv",
        "resource_id": "d_43f493c6c50d54243cc1eab0df142d6a",
        "label": "2000-Feb 2012 (Approval Date)",
        "live": False,
    },
    {
        "filename": "Resale_Flat_Prices__Based_on_Registration_Date___From_Mar_2012_to_Dec_2014.csv",
        "resource_id": "d_2d5ff9ea31397b66239f245f57751537",
        "label": "Mar 2012-Dec 2014 (Registration Date)",
        "live": False,
    },
    {
        "filename": "Resale_Flat_Prices__Based_on_Registration_Date___From_Jan_2015_to_Dec_2016.csv",
        "resource_id": "d_ea9ed51da2787afaf8e51f827c304208",
        "label": "Jan 2015-Dec 2016 (Registration Date)",
        "live": False,
    },
    {
        "filename": "Resale_flat_prices_based_on_registration_date_from_Jan-2017_onwards.csv",
        "resource_id": "d_8b84c4ee58e3cfc0ece0d773c8ca6abc",
        "label": "Jan 2017 onwards (Registration Date) — LIVE, updated continuously by HDB",
        "live": True,
    },
]


def _get_with_retry(params, max_retries=MAX_RETRIES):
    """GET from the datastore_search API with exponential backoff — but only for
    genuinely transient failures (timeouts, connection errors, 5xx, 429 rate
    limiting). Permanent failures (400/401/403/404 etc.) fail immediately: no
    number of retries fixes a bad resource_id or a blocked network, so retrying
    them only wastes time. (This distinction was added after observing a 403 —
    from a network that blocks this domain entirely — burn through all 5 retries
    and ~30s of backoff for no benefit.)"""
    last_error = None
    for attempt in range(max_retries):
        try:
            resp = requests.get(API_BASE, params=params, timeout=30)

            if resp.status_code == 429:
                wait = int(resp.headers.get("Retry-After", BACKOFF_BASE_SECONDS ** (attempt + 1)))
                print(f"    rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            return resp.json()

        except requests.exceptions.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status is not None and 400 <= status < 500:
                raise RuntimeError(
                    f"data.gov.sg returned {status} for this request — this won't succeed on retry. "
                    f"Common causes: the resource_id is wrong/outdated, or this network blocks "
                    f"data.gov.sg (e.g. a restricted sandbox/corporate proxy). URL: {e.response.url}"
                ) from e
            last_error = e  # 5xx — worth retrying
        except (requests.RequestException, ValueError) as e:
            last_error = e

        wait = BACKOFF_BASE_SECONDS ** (attempt + 1)
        print(f"    attempt {attempt + 1}/{max_retries} failed ({last_error}); retrying in {wait}s...")
        time.sleep(wait)

    raise RuntimeError(f"Failed to fetch after {max_retries} attempts: {last_error}")


def fetch_dataset(resource_id: str, label: str = "") -> pd.DataFrame:
    """Paginates through datastore_search until every record for this resource_id
    has been retrieved, returning them as a DataFrame with the same string-typed
    columns pandas.read_csv would have produced from the original files."""
    records = []
    offset = 0
    total = None

    while True:
        payload = _get_with_retry({"resource_id": resource_id, "limit": PAGE_SIZE, "offset": offset})
        if not payload.get("success"):
            raise RuntimeError(f"API returned success=false for {resource_id}: {payload}")

        result = payload["result"]
        total = result["total"]
        page_records = result["records"]
        records.extend(page_records)

        print(f"    {label}: {len(records):,} / {total:,} rows fetched", end="\r")

        if not page_records or len(records) >= total:
            break
        offset += len(page_records)

    print(f"    {label}: {len(records):,} / {total:,} rows fetched — done")

    df = pd.DataFrame.from_records(records)
    if "_id" in df.columns:
        df = df.drop(columns=["_id"])  # internal CKAN row id, not part of the original schema

    # The API returns every value as a JSON string, even numeric fields
    # (e.g. "resale_price":"232000"). pandas.read_csv, by contrast, auto-infers
    # numeric dtypes for these same columns. Cast them the same way here so
    # downstream cleaning code (which assumes numeric dtypes for arithmetic like
    # flat_age = txn_year - lease_commence_date) behaves identically regardless
    # of whether data came from the live API or a CSV file.
    for col in ("floor_area_sqm", "lease_commence_date", "resale_price"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # remaining_lease is mixed-format across periods: a plain year count for the
    # 2015-2016 dataset (e.g. "65"), but a "XX years YY months" string for 2017+.
    # Only numeric-cast it when every value is purely numeric — matching what
    # pandas.read_csv's int64 inference would have done for the 2015-2016 file —
    # otherwise leave the text format as-is for the existing regex-based parser.
    if "remaining_lease" in df.columns:
        numeric_version = pd.to_numeric(df["remaining_lease"], errors="coerce")
        if numeric_version.notna().all():
            df["remaining_lease"] = numeric_version

    return df


def fetch_all_resale_data(data_dir: str, force_refresh: bool = False) -> pd.DataFrame:
    """Ensures every dataset's CSV is present and current in data_dir, fetching
    from the live API as needed, then returns the combined DataFrame — mirroring
    what the notebook's original manual-CSV-loading step produced."""
    os.makedirs(data_dir, exist_ok=True)
    frames = []

    for ds in DATASETS:
        path = os.path.join(data_dir, ds["filename"])
        use_cache = (not force_refresh) and (not ds["live"]) and os.path.exists(path)

        if use_cache:
            print(f"[{ds['label']}] using cached file (historical data doesn't change)")
            df = pd.read_csv(path, dtype=str)
        else:
            print(f"[{ds['label']}] fetching from data.gov.sg...")
            df = fetch_dataset(ds["resource_id"], label=ds["label"])
            df.to_csv(path, index=False)
            print(f"    saved to {path}")

        df["source_file"] = ds["filename"]
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    print(f"\nTotal combined rows: {combined.shape[0]:,}")
    return combined


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data", help="Where to read/write the CSV cache (default: ./data)")
    parser.add_argument("--force-refresh", action="store_true", help="Refetch everything, ignoring the local cache")
    args = parser.parse_args()

    try:
        fetch_all_resale_data(args.data_dir, force_refresh=args.force_refresh)
    except Exception as e:
        print(f"\nFAILED: {e}", file=sys.stderr)
        print("Falling back to any existing CSVs in the data directory is handled by the notebook, "
              "not this script — re-run the notebook and it will use local files if this fetch failed.",
              file=sys.stderr)
        sys.exit(1)
