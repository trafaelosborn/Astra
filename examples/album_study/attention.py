"""Retrieve daily English Wikipedia article views for a frozen artist mapping."""

import concurrent.futures
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path("data/album-study")
URL = "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{}/daily/20240101/20250812"


def fetch(row):
    article = urllib.parse.quote(row.article, safe="")
    url = URL.format(article)
    result = {
        "artist_key": row.artist_key,
        "article": row.article,
        "url": url,
        "status": "",
        "days": 0,
    }
    data = []
    for attempt in range(3):
        try:
            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": "AstraMusicResearch/0.4 (https://github.com/trafaelosborn/Astra)"
                },
            )
            with urllib.request.urlopen(request, timeout=15) as r:
                items = json.load(r)["items"]
            data = [
                (
                    row.artist_key,
                    pd.Timestamp(item["timestamp"][:8]).date().isoformat(),
                    int(item["views"]),
                )
                for item in items
            ]
            result.update(status="retrieved", days=len(data))
            break
        except Exception as exc:
            result["status"] = str(exc)[:150]
            if getattr(exc, "code", None) in (400, 404):
                break
            time.sleep(2**attempt)
    return data, result


if __name__ == "__main__":
    mapping = pd.read_csv(ROOT / "artist-pages.csv")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(fetch, mapping.itertuples(index=False)))
    audit = pd.DataFrame([audit for _, audit in values])
    audit.to_csv(ROOT / "pageview-audit.csv", index=False)
    pd.DataFrame(
        [x for lst, _ in values for x in lst], columns=["artist_key", "date", "views"]
    ).to_csv(ROOT / "pageviews.csv.gz", index=False)
    print(audit.status.value_counts(), flush=True)
    print(
        audit[audit.days.lt(500)][["article", "days", "status"]].to_string(index=False), flush=True
    )
