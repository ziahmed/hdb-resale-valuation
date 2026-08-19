"""
Validates fetch_hdb_data.py's pagination/parsing logic without hitting the real
network — this sandbox can't reach data.gov.sg (network allowlist), so this
substitutes a mock that exactly matches the real response shape confirmed live via
web_fetch on 2026-08-19:

  curl 'https://data.gov.sg/api/action/datastore_search?resource_id=d_8b84c4ee58e3cfc0ece0d773c8ca6abc&limit=1'
  -> {"success":true,"result":{"resource_id":"...","fields":[...],
      "records":[{"_id":1,"month":"2017-01","town":"ANG MO KIO","flat_type":"2 ROOM",
      "block":"406","street_name":"ANG MO KIO AVE 10","storey_range":"10 TO 12",
      "floor_area_sqm":"44","flat_model":"Improved","lease_commence_date":"1979",
      "remaining_lease":"61 years 04 months","resale_price":"232000"}],
      "_links":{...},"total":238194,"limit":1}}

This does NOT prove the live endpoint still behaves this way when you actually run
fetch_hdb_data.py for real — only that the pagination/parsing code correctly
handles a response shaped exactly like the one the real API returned when checked.
"""
import sys
from unittest.mock import patch, MagicMock

sys.path.insert(0, ".")
import fetch_hdb_data as f


REAL_RECORD = {
    "_id": 1, "month": "2017-01", "town": "ANG MO KIO", "flat_type": "2 ROOM",
    "block": "406", "street_name": "ANG MO KIO AVE 10", "storey_range": "10 TO 12",
    "floor_area_sqm": "44", "flat_model": "Improved", "lease_commence_date": "1979",
    "remaining_lease": "61 years 04 months", "resale_price": "232000",
}


def make_page(records, total, offset):
    return {
        "success": True,
        "result": {
            "resource_id": "d_8b84c4ee58e3cfc0ece0d773c8ca6abc",
            "fields": [{"type": "text", "id": k} for k in REAL_RECORD],
            "records": records,
            "_links": {"start": "...", "next": f"...&offset={offset}"},
            "total": total,
            "limit": len(records),
        },
    }


def test_single_page_under_page_size():
    """A dataset smaller than PAGE_SIZE should resolve in exactly one request."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = make_page([REAL_RECORD, REAL_RECORD, REAL_RECORD], total=3, offset=0)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.status_code = 200

    with patch("fetch_hdb_data.requests.get", return_value=mock_resp) as mock_get:
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert mock_get.call_count == 1, f"expected 1 call, got {mock_get.call_count}"
    assert len(df) == 3, f"expected 3 rows, got {len(df)}"
    assert "_id" not in df.columns, "_id should be dropped"
    assert list(df.columns) == [k for k in REAL_RECORD if k != "_id"], "columns should match real schema"
    assert df.iloc[0]["resale_price"] == 232000, "numeric columns should be cast to numeric, not left as strings"
    print("PASS: test_single_page_under_page_size")


def test_multi_page_pagination():
    """A dataset larger than one page (simulated with a small page size) should
    make multiple requests and correctly accumulate all records, matching the
    real API's total=238194-style multi-page behavior."""
    total = 25
    page_size = 10

    def fake_get(url, params, timeout):
        offset = params["offset"]
        remaining = total - offset
        n = min(page_size, remaining)
        records = [dict(REAL_RECORD, _id=offset + i) for i in range(n)]
        resp = MagicMock()
        resp.json.return_value = make_page(records, total=total, offset=offset)
        resp.raise_for_status = MagicMock()
        resp.status_code = 200
        return resp

    with patch("fetch_hdb_data.PAGE_SIZE", page_size), \
         patch("fetch_hdb_data.requests.get", side_effect=fake_get) as mock_get:
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    expected_calls = 3  # 10 + 10 + 5 = 25
    assert mock_get.call_count == expected_calls, f"expected {expected_calls} calls, got {mock_get.call_count}"
    assert len(df) == total, f"expected {total} rows, got {len(df)}"
    print("PASS: test_multi_page_pagination")


def test_retries_on_transient_failure_then_succeeds():
    """A timeout on the first attempt should be retried, not raised immediately."""
    import requests as _requests

    good_resp = MagicMock()
    good_resp.json.return_value = make_page([REAL_RECORD], total=1, offset=0)
    good_resp.raise_for_status = MagicMock()
    good_resp.status_code = 200

    call_count = {"n": 0}

    def flaky_get(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise _requests.exceptions.Timeout("simulated timeout")
        return good_resp

    with patch("fetch_hdb_data.requests.get", side_effect=flaky_get), \
         patch("fetch_hdb_data.time.sleep"):  # skip real sleep in test
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert call_count["n"] == 2, f"expected 2 attempts (1 fail + 1 success), got {call_count['n']}"
    assert len(df) == 1
    print("PASS: test_retries_on_transient_failure_then_succeeds")


def test_gives_up_after_max_retries():
    """Persistent failure should eventually raise, not loop forever."""
    import requests as _requests

    with patch("fetch_hdb_data.requests.get", side_effect=_requests.exceptions.ConnectionError("down")), \
         patch("fetch_hdb_data.time.sleep"):
        try:
            f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")
            assert False, "should have raised"
        except RuntimeError as e:
            assert "Failed to fetch" in str(e)
    print("PASS: test_gives_up_after_max_retries")


def test_403_fails_fast_without_retrying():
    """A 403 (or other 4xx) is permanent — this sandbox's own network blocks
    data.gov.sg with exactly this error, which is what surfaced the original
    bug: the old code retried it 5 times with exponential backoff (~30s wasted)
    before giving up, even though no retry could ever succeed. This must now
    fail on the very first attempt."""
    import requests as _requests

    call_count = {"n": 0}

    def forbidden_get(*args, **kwargs):
        call_count["n"] += 1
        resp = MagicMock()
        resp.status_code = 403
        resp.url = "https://data.gov.sg/api/action/datastore_search?resource_id=test"
        resp.raise_for_status.side_effect = _requests.exceptions.HTTPError(response=resp)
        return resp

    with patch("fetch_hdb_data.requests.get", side_effect=forbidden_get), \
         patch("fetch_hdb_data.time.sleep") as mock_sleep:
        try:
            f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")
            assert False, "should have raised"
        except RuntimeError as e:
            assert "returned 403" in str(e), f"error message should mention the status code, got: {e}"
            assert "won't succeed on retry" in str(e)

    assert call_count["n"] == 1, f"403 should fail on the FIRST attempt, not retry — got {call_count['n']} attempts"
    mock_sleep.assert_not_called()
    print("PASS: test_403_fails_fast_without_retrying")


def test_500_still_retries():
    """Unlike 4xx, a 5xx server error IS worth retrying (transient server-side
    issue) — must not be swept into the fail-fast path."""
    import requests as _requests

    good_resp = MagicMock()
    good_resp.json.return_value = make_page([REAL_RECORD], total=1, offset=0)
    good_resp.raise_for_status = MagicMock()
    good_resp.status_code = 200

    call_count = {"n": 0}

    def flaky_500_get(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            resp = MagicMock()
            resp.status_code = 503
            resp.url = "https://data.gov.sg/api/action/datastore_search?resource_id=test"
            resp.raise_for_status.side_effect = _requests.exceptions.HTTPError(response=resp)
            return resp
        return good_resp

    with patch("fetch_hdb_data.requests.get", side_effect=flaky_500_get), \
         patch("fetch_hdb_data.time.sleep"):
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert call_count["n"] == 2, f"503 should be retried, expected 2 attempts, got {call_count['n']}"
    assert len(df) == 1
    print("PASS: test_500_still_retries")


def test_numeric_columns_cast_correctly():
    """floor_area_sqm, lease_commence_date, and resale_price arrive as JSON
    strings but must come out numeric, matching what pandas.read_csv's type
    inference would have produced from the original CSV files."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = make_page([REAL_RECORD], total=1, offset=0)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.status_code = 200

    with patch("fetch_hdb_data.requests.get", return_value=mock_resp):
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert df["floor_area_sqm"].dtype.kind in "if", f"floor_area_sqm should be numeric, got {df['floor_area_sqm'].dtype}"
    assert df["lease_commence_date"].dtype.kind in "if", f"lease_commence_date should be numeric, got {df['lease_commence_date'].dtype}"
    assert df["resale_price"].dtype.kind in "if", f"resale_price should be numeric, got {df['resale_price'].dtype}"
    assert df.iloc[0]["resale_price"] == 232000, "value should be usable as a number, not just numeric-looking"
    print("PASS: test_numeric_columns_cast_correctly")


def test_plain_numeric_remaining_lease_becomes_numeric():
    """The 2015-2016 dataset's remaining_lease is a plain year count (e.g. "65"),
    unlike 2017+'s "XX years YY months" text. This is the exact bug found while
    reviewing the fix: without numeric-casting, the existing regex-based parser
    in the notebook (which looks for the literal word "year") would silently
    read a plain "65" as 0 years, corrupting every 2015-2016 row."""
    record = dict(REAL_RECORD, remaining_lease="65")
    mock_resp = MagicMock()
    mock_resp.json.return_value = make_page([record], total=1, offset=0)
    mock_resp.raise_for_status = MagicMock()
    mock_resp.status_code = 200

    with patch("fetch_hdb_data.requests.get", return_value=mock_resp):
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert df["remaining_lease"].dtype.kind in "if", f"plain-numeric remaining_lease should become numeric, got {df['remaining_lease'].dtype}"
    assert df.iloc[0]["remaining_lease"] == 65
    print("PASS: test_plain_numeric_remaining_lease_becomes_numeric")


def test_text_format_remaining_lease_stays_text():
    """2017+'s "XX years YY months" format must NOT be numeric-cast (it can't
    be, and shouldn't be) — the notebook's existing regex parser expects this
    exact text format."""
    mock_resp = MagicMock()
    mock_resp.json.return_value = make_page([REAL_RECORD], total=1, offset=0)  # "61 years 04 months"
    mock_resp.raise_for_status = MagicMock()
    mock_resp.status_code = 200

    with patch("fetch_hdb_data.requests.get", return_value=mock_resp):
        df = f.fetch_dataset("d_8b84c4ee58e3cfc0ece0d773c8ca6abc", label="test")

    assert df["remaining_lease"].dtype.kind == "O", f"text-format remaining_lease should stay as text, got {df['remaining_lease'].dtype}"
    assert df.iloc[0]["remaining_lease"] == "61 years 04 months"
    print("PASS: test_text_format_remaining_lease_stays_text")


if __name__ == "__main__":
    test_single_page_under_page_size()
    test_multi_page_pagination()
    test_retries_on_transient_failure_then_succeeds()
    test_gives_up_after_max_retries()
    test_403_fails_fast_without_retrying()
    test_500_still_retries()
    test_numeric_columns_cast_correctly()
    test_plain_numeric_remaining_lease_becomes_numeric()
    test_text_format_remaining_lease_stays_text()
    print("\nAll logic tests passed.")
