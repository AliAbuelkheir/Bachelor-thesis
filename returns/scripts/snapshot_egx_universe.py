from __future__ import annotations

import csv
import json
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "config" / "stocks.csv"
ENDPOINT = "https://beta.egx.com.eg/api/bff/egx/index-constituents"
INDEX_NAMES = {
    "egx70": "EGX70_EWI",
    "egx100": "EGX100_EWI",
}
FIELDNAMES = [
    "isin",
    "reuters_symbol",
    "yahoo_symbol",
    "company_name",
    "in_egx70",
    "in_egx100",
    "as_of",
    "enabled",
]

# Yahoo does not expose every EGX security under its Reuters code. These
# identifiers were resolved through Yahoo Finance's symbol lookup and verified
# against the official EGX ISIN/company identity on the snapshot date.
YAHOO_SYMBOL_OVERRIDES = {
    "EGS7D5P1C019": "EGS7D5P1C019.CA",
    "EGS65R01C015": "EGS65R01C015.CA",
    "EGS21351C019": "EGS21351C019.CA",
    "EGS213S1C010": "EGS213S1C010.CA",
    "EGS22171C010": "EGS22171C010.CA",
    "EGS02291C010": "EGS02291C010.CA",
    "EGS21EB1C011": "EGS21EB1C011.CA",
    "EGS490S1C014": "EGS490S1C014.CA",
    "EGS505Z1C018": "EGS505Z1C018.CA",
}


def fetch_constituents(index_name: str) -> list[dict[str, object]]:
    request = Request(
        f"{ENDPOINT}?{urlencode({'indexName': index_name})}",
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "User-Agent": "egx-returns-research/0.1",
            "x-egx-bff-request": "1",
        },
    )
    with urlopen(request, timeout=30) as response:
        body = response.read().decode(response.headers.get_content_charset() or "utf-8")
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Official EGX feed returned non-JSON data for {index_name}.") from exc
    if not payload.get("success") or not isinstance(payload.get("data"), list):
        raise RuntimeError(f"Official EGX feed failed for {index_name}: {payload}")
    return payload["data"]


def main() -> None:
    memberships = {name: fetch_constituents(index_name) for name, index_name in INDEX_NAMES.items()}
    by_isin: dict[str, dict[str, object]] = {}
    snapshot_date = date.today().isoformat()

    for universe, rows in memberships.items():
        for source in rows:
            isin = str(source.get("isin") or "").strip()
            reuters = str(source.get("reuters") or "").strip()
            name = str(source.get("name") or "").strip()
            if not isin or not reuters or not name:
                raise RuntimeError(f"Incomplete official EGX constituent: {source}")
            target = by_isin.setdefault(
                isin,
                {
                    "isin": isin,
                    "reuters_symbol": reuters,
                    "yahoo_symbol": YAHOO_SYMBOL_OVERRIDES.get(isin, reuters),
                    "company_name": name,
                    "in_egx70": False,
                    "in_egx100": False,
                    "as_of": snapshot_date,
                    "enabled": True,
                },
            )
            if target["reuters_symbol"] != reuters:
                raise RuntimeError(f"Conflicting Reuters symbols for {isin}")
            target[f"in_{universe}"] = True

    egx70_isins = {str(row["isin"]) for row in memberships["egx70"]}
    egx100_isins = {str(row["isin"]) for row in memberships["egx100"]}
    if len(egx70_isins) != 70:
        raise RuntimeError(f"Expected 70 unique EGX70 constituents, received {len(egx70_isins)}")
    if len(egx100_isins) < 100:
        raise RuntimeError(f"Expected at least 100 unique EGX100 constituents, received {len(egx100_isins)}")
    if not egx70_isins.issubset(egx100_isins):
        raise RuntimeError("Official EGX70 membership is not contained in EGX100.")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(sorted(by_isin.values(), key=lambda row: str(row["reuters_symbol"])))
    temporary.replace(OUTPUT)
    print(
        f"Wrote {OUTPUT} with {len(by_isin)} unique stocks "
        f"({len(egx70_isins)} EGX70, {len(egx100_isins)} EGX100)."
    )


if __name__ == "__main__":
    main()
