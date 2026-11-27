"""SEC EDGAR — US regulatory filings (10-K, 10-Q, 8-K)."""
from __future__ import annotations

import logging
import time
from typing import Any, Optional

import requests

logger = logging.getLogger(__name__)

EDGAR_BASE = "https://data.sec.gov"
EDGAR_SEARCH = "https://efts.sec.gov/LATEST/search-index"

_HEADERS = {
    "User-Agent": "quant-time-machine research@example.com",
    "Accept-Encoding": "gzip, deflate",
}

FILING_TYPES = {"10-K", "10-Q", "8-K", "DEF 14A", "SC 13G", "13F-HR"}


class EDGARClient:
    """SEC EDGAR data client — no API key required (public data)."""

    def __init__(self) -> None:
        self._session = requests.Session()
        self._session.headers.update(_HEADERS)
        self._last_request = 0.0

    # ── Public interface ──────────────────────────────────────────────────────

    def get_cik(self, ticker: str) -> Optional[str]:
        """Resolve a ticker symbol to its SEC CIK number."""
        url = "https://www.sec.gov/files/company_tickers.json"
        data = self._get(url)
        for entry in data.values():
            if entry.get("ticker", "").upper() == ticker.upper():
                return str(entry["cik_str"]).zfill(10)
        logger.warning("CIK not found for ticker: %s", ticker)
        return None

    def get_filings(
        self,
        ticker: str,
        form_type: str = "10-K",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Return recent filings of *form_type* for *ticker*.

        Each item has: accession_number, filing_date, form_type, url.
        """
        if form_type not in FILING_TYPES:
            raise ValueError(f"Unsupported form type: {form_type}. Use one of {FILING_TYPES}")

        cik = self.get_cik(ticker)
        if cik is None:
            return []

        url = f"{EDGAR_BASE}/submissions/CIK{cik}.json"
        data = self._get(url)
        recent = data.get("filings", {}).get("recent", {})

        forms = recent.get("form", [])
        dates = recent.get("filingDate", [])
        accessions = recent.get("accessionNumber", [])

        results = []
        for form, date, acc in zip(forms, dates, accessions):
            if form == form_type:
                acc_clean = acc.replace("-", "")
                filing_url = (
                    f"https://www.sec.gov/Archives/edgar/data/{int(cik)}"
                    f"/{acc_clean}/{acc}-index.htm"
                )
                results.append({
                    "ticker": ticker,
                    "cik": cik,
                    "form_type": form,
                    "filing_date": date,
                    "accession_number": acc,
                    "url": filing_url,
                })
                if len(results) >= limit:
                    break

        logger.info("Found %d %s filings for %s", len(results), form_type, ticker)
        return results

    def get_facts(self, ticker: str) -> dict[str, Any]:
        """Return XBRL financial facts for *ticker* (income, balance sheet, cash flow)."""
        cik = self.get_cik(ticker)
        if cik is None:
            return {}
        url = f"{EDGAR_BASE}/api/xbrl/companyfacts/CIK{cik}.json"
        data = self._get(url)
        return data.get("facts", {})

    def get_revenue_history(self, ticker: str) -> list[dict[str, Any]]:
        """Return annual and quarterly revenue history from XBRL facts."""
        facts = self.get_facts(ticker)
        us_gaap = facts.get("us-gaap", {})
        revenue_key = next(
            (k for k in ("Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                         "SalesRevenueNet")
             if k in us_gaap),
            None,
        )
        if revenue_key is None:
            return []
        units = us_gaap[revenue_key].get("units", {})
        usd_data = units.get("USD", [])
        return [
            {
                "period": item.get("end"),
                "form": item.get("form"),
                "value": item.get("val"),
                "accn": item.get("accn"),
            }
            for item in usd_data
            if item.get("form") in ("10-K", "10-Q")
        ]

    # ── Internal ──────────────────────────────────────────────────────────────

    def _get(self, url: str) -> Any:
        """Rate-limited GET — SEC allows max 10 req/s; we cap at 5."""
        elapsed = time.time() - self._last_request
        if elapsed < 0.2:
            time.sleep(0.2 - elapsed)
        resp = self._session.get(url, timeout=20)
        self._last_request = time.time()
        resp.raise_for_status()
        return resp.json()
