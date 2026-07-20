"""Read-only client for the SEC EDGAR public API.

EDGAR rejects requests without a declared contact in the User-Agent, and asks
callers to stay under ~10 requests/second. Both are handled here so callers
never talk to sec.gov directly.
"""
import os
import time
import json
import urllib.request
import urllib.error

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

DEFAULT_USER_AGENT = "SEC-Analyzer arjun.sundaram99@gmail.com"

_MIN_INTERVAL = 0.12
_last_request = 0.0


def get_user_agent():
    return os.environ.get("SEC_USER_AGENT") or DEFAULT_USER_AGENT


def _get_json(url):
    """Fetch JSON from EDGAR, rate-limited and with the required User-Agent."""
    global _last_request

    elapsed = time.time() - _last_request
    if elapsed < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - elapsed)

    request = urllib.request.Request(url, headers={"User-Agent": get_user_agent()})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as e:
        if e.code == 403:
            raise RuntimeError(
                "SEC EDGAR rejected the request (403). Set SEC_USER_AGENT in .env "
                "to a real contact, e.g. 'Your Name your@email.com'."
            ) from e
        if e.code == 404:
            raise LookupError(f"EDGAR has no resource at {url}") from e
        raise
    finally:
        _last_request = time.time()

    return payload


_ticker_map = None


def get_ticker_map():
    """Ticker -> {cik, title}, fetched once per process."""
    global _ticker_map
    if _ticker_map is None:
        raw = _get_json(TICKERS_URL)
        _ticker_map = {
            entry["ticker"].upper(): {"cik": int(entry["cik_str"]), "title": entry["title"]}
            for entry in raw.values()
        }
    return _ticker_map


def lookup_cik(company):
    """Resolve a ticker or company name to {cik, ticker, company}.

    Tries exact ticker first, then falls back to a name match so the agent can
    pass through whatever the user typed ("Apple", "AAPL", "Apple Inc.").
    """
    tickers = get_ticker_map()
    key = company.strip().upper()

    if key in tickers:
        return {"cik": tickers[key]["cik"], "ticker": key, "company": tickers[key]["title"]}

    matches = [
        (ticker, meta) for ticker, meta in tickers.items()
        if key in meta["title"].upper()
    ]
    if not matches:
        raise LookupError(f"No SEC registrant found for {company!r}")

    # Prefer the shortest title: "APPLE INC." over "APPLE HOSPITALITY REIT, INC."
    ticker, meta = min(matches, key=lambda m: len(m[1]["title"]))
    return {"cik": meta["cik"], "ticker": ticker, "company": meta["title"]}


def find_latest_filing(cik, form="10-K"):
    """Most recent filing of `form` for a CIK, as metadata plus document URL."""
    submissions = _get_json(SUBMISSIONS_URL.format(cik=cik))
    recent = submissions.get("filings", {}).get("recent", {})

    forms = recent.get("form", [])
    for i, filed_form in enumerate(forms):
        if filed_form != form:
            continue

        accession = recent["accessionNumber"][i]
        document = recent["primaryDocument"][i]
        filing_date = recent["filingDate"][i]
        report_date = recent.get("reportDate", [""] * len(forms))[i]

        return {
            "company": submissions.get("name", "Unknown"),
            "cik": cik,
            "form": filed_form,
            "accession_number": accession,
            "filing_date": filing_date,
            "report_date": report_date,
            # Fiscal year, not filing year: a FY2025 10-K is typically filed in
            # late 2025 or early 2026, and users filter by the year the document
            # covers. Both raw dates stay above for callers that need them.
            "year": (report_date or filing_date)[:4],
            "primary_document": document,
            "url": ARCHIVE_URL.format(
                cik=cik,
                accession=accession.replace("-", ""),
                document=document,
            ),
        }

    raise LookupError(f"No {form} filing found for CIK {cik}")


def find_latest_10k(company):
    """Ticker or company name -> latest 10-K metadata and document URL."""
    resolved = lookup_cik(company)
    filing = find_latest_filing(resolved["cik"], form="10-K")
    filing["ticker"] = resolved["ticker"]
    return filing


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python sec_edgar.py <ticker-or-company> [...]")
        raise SystemExit(1)

    for arg in sys.argv[1:]:
        try:
            print(json.dumps(find_latest_10k(arg), indent=2))
        except (LookupError, RuntimeError) as e:
            print(f"{arg}: {e}")
