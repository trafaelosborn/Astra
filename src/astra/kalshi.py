"""Public read-only Kalshi archive acquisition. No credentials or order methods."""

import json
import re
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

BASE_URL = "https://external-api.kalshi.com/trade-api/v2"


def _ticker(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise ValueError("Invalid Kalshi ticker")
    return value


def _get(path, params=None):
    query = "?" + urlencode(params) if params else ""
    request = Request(
        BASE_URL + path + query,
        headers={"Accept": "application/json", "User-Agent": "Astra-Research/0.3"},
    )
    with urlopen(request, timeout=30) as response:
        return json.load(response)


def fetch_candles(ticker, start, end, period=60, archived=True, series=None):
    """Fetch market metadata and completed candles; never pretend candles expose orderbook size."""
    ticker = _ticker(ticker)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("Specify explicit timestamp offsets for candle boundaries")
    start_ts, end_ts = int(start.timestamp()), int(end.timestamp())
    if period not in (1, 60, 1440) or end_ts <= start_ts:
        raise ValueError("Invalid candle time range or period")
    if archived:
        market_path = f"/historical/markets/{ticker}"
        candle_path = market_path + "/candlesticks"
    else:
        if not series:
            raise ValueError("Non-archived candles require the explicit series ticker")
        market_path = f"/markets/{ticker}"
        candle_path = f"/series/{_ticker(series)}/markets/{ticker}/candlesticks"
    metadata = _get(market_path)
    all_candles = {}
    step = period * 60 * 4999
    current = start_ts
    while current <= end_ts:
        stop = min(current + step, end_ts)
        response = _get(
            candle_path, {"start_ts": current, "end_ts": stop, "period_interval": period}
        )
        if response["ticker"] != ticker:
            raise ValueError("Kalshi response ticker mismatch")
        for candle in response["candlesticks"]:
            timestamp = int(candle["end_period_ts"])
            if current <= timestamp <= stop:
                if timestamp in all_candles and all_candles[timestamp] != candle:
                    raise ValueError("Conflicting historical candle")
                all_candles[timestamp] = candle
        current = stop + 1
    return {
        "source": BASE_URL,
        "ticker": ticker,
        "archived": archived,
        "period_minutes": period,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "market": metadata,
        "candlesticks": [all_candles[t] for t in sorted(all_candles)],
    }


def candle_quote_rows(archive):
    """Normalize candle closing bid/ask only; require manual reviewed mapping and timing."""
    records = []
    for candle in archive["candlesticks"]:
        bid = candle.get("yes_bid", {}).get("close")
        ask = candle.get("yes_ask", {}).get("close")
        if bid is None or ask is None:
            continue
        records.append(
            {
                "ticker": archive["ticker"],
                "quote_at": pd.Timestamp(candle["end_period_ts"], unit="s", tz="UTC").isoformat(),
                "yes_bid": bid,
                "yes_ask": ask,
                "ask_size": None,
                "quote_source": "candle_close",
            }
        )
    return pd.DataFrame(
        records, columns=["ticker", "quote_at", "yes_bid", "yes_ask", "ask_size", "quote_source"]
    )
