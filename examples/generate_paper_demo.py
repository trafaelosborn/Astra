"""Invented quote fixtures from the bundled synthetic chart, never real Kalshi prices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from astra.data import read_chart_csv


def make_quotes(frame, start, end):
    """Prices depend solely on today's ranks; future outcomes enter settlement only."""
    quotes = []
    winners = frame[frame["rank"].eq(1)].set_index("date")["track_id"].to_dict()
    for date, day in frame.groupby("date"):
        target = date + pd.Timedelta(days=1)
        if not pd.Timestamp(start) <= target <= pd.Timestamp(end) or target not in winners:
            continue
        challenger = day["rank"].gt(1)
        weights = np.where(challenger, 1 / day["rank"].astype(float), 0)
        p = np.where(challenger, 0.25 * weights / max(weights.sum(), 1e-9), 0.70)
        for (_, row), probability in zip(day.iterrows(), p):
            bid = round(max(probability - 0.01, 0.001), 3)
            ask = round(min(probability + 0.01, 0.999), 3)
            date_string = str(target.date())
            quote = pd.Timestamp(target, tz="UTC") + pd.Timedelta(hours=12)
            known = quote + pd.Timedelta(hours=22)
            quotes.append(
                {
                    "scope": "track_next_day",
                    "chart_market": "synthetic-demo",
                    "data_kind": "synthetic",
                    "origin": date,
                    "target_start": target,
                    "target_end": target,
                    "candidate_id": row.track_id,
                    "ticker": f"FAKE-{date_string}-{row.track_id}",
                    "quote_at": quote.isoformat(),
                    "chart_available_at": (quote - pd.Timedelta(hours=2)).isoformat(),
                    "market_open_at": (quote - pd.Timedelta(hours=4)).isoformat(),
                    "market_close_at": (quote + pd.Timedelta(hours=12)).isoformat(),
                    "outcome_known_at": known.isoformat(),
                    "settled_at": (known + pd.Timedelta(minutes=30)).isoformat(),
                    "contract_start": target,
                    "contract_end": target,
                    "mapping_verified": True,
                    "prior_condition_clear": True,
                    "quote_source": "synthetic",
                    "yes_bid": bid,
                    "yes_ask": ask,
                    "ask_size": 100,
                    "fee_multiplier": 1,
                    "fee_quantum": 0.01,
                    "settlement_yes": int(winners[target] == row.track_id),
                }
            )
    return pd.DataFrame(quotes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(Path(__file__).with_name("synthetic_chart.csv")))
    parser.add_argument("--start", default="2025-02-13")
    parser.add_argument("--end", default="2025-03-01")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    d = read_chart_csv(args.data)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    make_quotes(d, args.start, args.end).to_csv(target, index=False)
    print(f"Invented quotes saved to {target}")
