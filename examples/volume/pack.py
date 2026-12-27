"""Build the private H1 release manifest after verifying both fitted model pins."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from astra import forward_prior, frozen, paper_live
from astra.data import normalize_chart


def run():
    folder = Path("data/forward/frozen")
    frozen._load(folder)
    if (
        hashlib.sha256((folder / "prior.json").read_bytes()).hexdigest()
        != forward_prior.PRIOR_SHA256
    ):
        raise ValueError("Wrong prior release")
    base = pd.read_csv("data/user-archive/mongo-us-complete.csv", parse_dates=["date"])
    additional = pd.read_csv("data/research/recent-us-top200.csv", parse_dates=["date"]).drop(
        columns="track_id"
    )
    add = normalize_chart(additional[additional.date.gt(base.date.max())])
    if not add.groupby("date").size().eq(200).all():
        raise ValueError("Incomplete additional history")
    data = normalize_chart(pd.concat([base, add], ignore_index=True))
    data.to_csv(folder / "history.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    names = [
        "volume.json",
        "prior.json",
        "hazard.ubj",
        "challenger.ubj",
        "volume.ubj",
        "history.csv.gz",
    ]
    manifest = dict(
        policy=paper_live.POLICY,
        version=paper_live.VERSION,
        volume_pin=frozen.PIN,
        sha256={name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in names},
        days=data.date.nunique(),
        additional_days=add.date.nunique(),
        last_chart=str(data.date.max().date()),
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    print(manifest["days"], manifest["last_chart"])


if __name__ == "__main__":
    run()
