"""Generate synthetic chart observations. These are not real artists or accuracy evidence."""

from pathlib import Path

import numpy as np
import pandas as pd


def make_demo(days=60, tracks=12, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for day, date in enumerate(pd.date_range("2025-01-01", periods=days)):
        identities = list(range(tracks))
        if day >= 30:
            identities[-1] = tracks  # A newcomer replaces a departing chart member.
        streams = {
            i: round(10000 + 2000 * np.sin(day / 6 + i) + rng.normal(0, 200)) for i in identities
        }
        for rank, identity in enumerate(sorted(identities, key=lambda i: -streams[i]), 1):
            rows.append(
                {
                    "track_id": f"synthetic-{identity:02d}",
                    "track_name": f"Synthetic track {identity:02d}",
                    "artist_names": f"Demo artist {identity:02d}",
                    "date": date.strftime("%Y-%m-%d"),
                    "rank": rank,
                    "streams": streams[identity],
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    destination = Path(__file__).with_name("synthetic_chart.csv")
    make_demo().to_csv(destination, index=False, lineterminator="\n")
    print(destination)
