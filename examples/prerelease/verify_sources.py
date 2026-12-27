"""Retrieve public article metadata only; no audio, no modern popularity metrics."""

import argparse
import concurrent.futures
import re
import urllib.request

import pandas as pd


def get(row):
    out = {"source_url": row["source_url"], "release_date": row["release_date"]}
    try:
        req = urllib.request.Request(row["source_url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            html = r.read().decode(errors="replace")
            out["http_status"] = r.status
        for key in ["datePublished", "dateModified"]:
            values = re.findall(r'"' + key + r'"\s*:\s*"([^"]+)"', html)
            out[key] = values[0] if values else ""
        modified = re.search(
            r'<meta[^>]*property="article:modified_time"[^>]*content="([^"]+)"', html
        )
        out["article_modified_time"] = modified.group(1) if modified else ""
        published = re.search(
            r'<meta[^>]*property="article:published_time"[^>]*content="([^"]+)"', html
        )
        out["article_published_time"] = published.group(1) if published else ""
        out["status"] = (
            "metadata retrieved"
            if out["datePublished"] or out["article_published_time"]
            else "no exact publication metadata"
        )
    except Exception as exc:
        out["status"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audit")
    p.add_argument("output")
    a = p.parse_args()
    source = pd.read_csv(a.audit).drop_duplicates("source_url")
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(get, source.to_dict("records")))
    df = pd.DataFrame(results)
    df.to_csv(a.output, index=False)
    print(df.status.value_counts().to_string(), flush=True)
    utc = pd.to_datetime(df.release_date, utc=True)
    pub = pd.to_datetime(df.datePublished, utc=True, errors="coerce", format="mixed")
    modified = pd.to_datetime(df.article_modified_time, utc=True, errors="coerce", format="mixed")
    print(
        "Published before release UTC midnight",
        int(pub.lt(utc).sum()),
        "Modified before release UTC midnight",
        int(modified.lt(utc).sum()),
        flush=True,
    )


if __name__ == "__main__":
    main()
