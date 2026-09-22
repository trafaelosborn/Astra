import pandas as pd

from astra.config import Config, FeatureConfig, ModelConfig
from astra.data import normalize_chart


def chart(days=12, tracks=5):
    rows = []
    for day, date in enumerate(pd.date_range("2025-01-01", periods=days)):
        for track in range(tracks):
            rank = (track + day) % tracks + 1
            rows.append(
                {
                    "track_name": f"Song {track}",
                    "artist_names": f"Artist {track}",
                    "date": date,
                    "rank": rank,
                    "streams": 1000 - rank * 50 + day * 10,
                }
            )
    return normalize_chart(pd.DataFrame(rows))


def quick_config(**overrides):
    return Config(
        FeatureConfig(hilbert_window=4, fft_window_size=4),
        ModelConfig(n_estimators=5, max_depth=2, threads=1, **overrides),
    )
