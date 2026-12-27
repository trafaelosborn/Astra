"""Fetch public daily aggregate category counts; no individual complaints or PII."""

import concurrent.futures as cf
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

out = Path("data/evolution")
out.mkdir(exist_ok=True, parents=True)
start = pd.Timestamp("2022-03-01")
stop = pd.Timestamp("2025-08-13")
bounds = list(pd.date_range(start, stop, freq="MS")) + [stop]


def fetch(pair):
    a, b = pair
    params = {
        "$select": "date_trunc_ymd(created_date) as day, complaint_type, count(*) as n",
        "$where": f"created_date >= '{a:%Y-%m-%d}T00:00:00' AND created_date < '{b:%Y-%m-%d}T00:00:00' AND complaint_type IS NOT NULL",
        "$group": "day, complaint_type",
        "$order": "day, complaint_type",
        "$limit": 50000,
    }
    url = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv?" + urllib.parse.urlencode(params)
    path = out / f"nyc311-{a:%Y-%m}.csv"
    for attempt in range(4):
        try:
            if not path.exists():
                req = urllib.request.Request(
                    url, headers={"User-Agent": "Astra longitudinal forecasting research"}
                )
                with urllib.request.urlopen(req, timeout=65) as resp:
                    body = resp.read()
                df = pd.read_csv(io.BytesIO(body))
                assert set(df.columns) == {"day", "complaint_type", "n"} and 0 < len(df) < 50000
                path.write_bytes(body)
            body = path.read_bytes()
            df = pd.read_csv(io.BytesIO(body))
            assert pd.to_datetime(df.day).min() >= a and pd.to_datetime(df.day).max() < b
            return df, {
                "url": url,
                "sha256": hashlib.sha256(body).hexdigest(),
                "rows": len(df),
                "file": path.name,
            }
        except Exception as e:
            print(a, attempt, repr(e), flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(str(a))


with cf.ThreadPoolExecutor(max_workers=6) as ex:
    pairs = list(zip(bounds, bounds[1:]))
    outputs = []
    for f in cf.as_completed([ex.submit(fetch, p) for p in pairs]):
        frame, meta = f.result()
        outputs.append((frame, meta))
        print(meta["file"], meta["rows"], flush=True)
data = pd.concat([x[0] for x in outputs], ignore_index=True)
data["date"] = pd.to_datetime(data.pop("day")).dt.normalize()
assert not data.duplicated(["date", "complaint_type"]).any()
assert data.date.nunique() == (stop - start).days
data = data.sort_values(["date", "n", "complaint_type"], ascending=[True, False, True])
data["rank"] = data.groupby("date").cumcount() + 1
data = data.rename(columns={"complaint_type": "track_id", "n": "streams"})
data["track_name"] = data.track_id
data["artist_names"] = ""
data[["track_id", "track_name", "artist_names", "date", "rank", "streams"]].to_csv(
    out / "nyc311-ranked.csv", index=False
)
meta = [a[1] for a in outputs]
(out / "nyc311-provenance.json").write_text(
    json.dumps(sorted(meta, key=lambda x: x["file"]), indent=2)
)
print(
    "TOTAL",
    len(data),
    data.date.nunique(),
    data.groupby("date").size().describe().to_dict(),
    "ties for #1",
    data.groupby("date").streams.apply(lambda s: (s == s.max()).sum() > 1).sum(),
    flush=True,
)
