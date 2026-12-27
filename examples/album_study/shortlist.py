"""Pick albums using only the weekly preview and the earlier chart available to H2."""

from pathlib import Path

import numpy as np
import pandas as pd

from astra.data import normalize_chart
from astra.prerelease import candidate_features, strict_catalog


def shortlist(raw, catalog, horizon=2):
    albums = candidate_features(
        catalog[catalog.kind.eq("album")], raw, horizon=horizon, include_albums=True
    )
    albums = albums[albums.artist_best365.ge(np.log1p(10) - 1e-10)]
    return (
        albums.sort_values(
            ["target", "artist_share90", "candidate_id"], ascending=[True, False, True]
        )
        .groupby("target")
        .head(2)
    )


if __name__ == "__main__":
    d = Path("data/prerelease")
    x = Path("data/album-study")
    x.mkdir(parents=True, exist_ok=True)
    raw = normalize_chart(pd.read_csv("data/user-archive/mongo-us-complete.csv"))
    a = shortlist(
        raw,
        strict_catalog(
            pd.read_csv(d / "weekly-releases.csv"), pd.read_csv(d / "source-timestamps.csv")
        ),
    )
    for year, group in a.groupby(a.target.dt.year):
        group.to_csv(x / f"albums-{year}.csv", index=False)
    print(a[["target", "artist", "title"]].to_string(index=False))
    assert set(a[a.target.dt.year.eq(2025)].candidate_id) == set(
        pd.read_csv(d / "album-queries.csv").candidate_id
    )
