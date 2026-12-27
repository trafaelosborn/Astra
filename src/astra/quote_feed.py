"""Production Kalshi public GETs for paper trading. No account or order endpoints.

The REST book has no exchange timestamp. quote_at is UTC receipt time, checked
against HTTP Date, Age and local round-trip time. A snapshot cannot prove a fill.
"""

import json
import math
import re
import time
from datetime import UTC, date, datetime
from decimal import Decimal
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .kalshi import BASE_URL

SERIES = "KXSPOTIFYD"
MONTHS = "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split()
MAX_BOOK_AGE = 10


class FeedError(RuntimeError):
    """No trustworthy book, market, fee or settlement was available."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


_OPEN = build_opener(_NoRedirect()).open


def _now():
    return datetime.now(UTC)


def _utc(value):
    try:
        t = datetime.fromisoformat(value)
        if t.tzinfo is not None:
            return t.astimezone(UTC)
    except (ValueError, TypeError, OverflowError):
        pass
    raise FeedError("Expected an offset-aware market timestamp")


def _get(path, params=None, *, allow_missing=False):
    url = BASE_URL + path + ("?" + urlencode(params) if params else "")
    request = Request(
        url,
        method="GET",
        headers={
            "Accept": "application/json",
            "Cache-Control": "no-cache",
            "User-Agent": "Astra-Paper/1",
        },
    )
    for attempt in range(2):
        start = _now()
        try:
            with _OPEN(request, timeout=8) as response:
                body = response.read(2_000_001)
                received = _now()
                if len(body) > 2_000_000 or response.status != 200:
                    raise FeedError("Unexpected response size or status")
                server = parsedate_to_datetime(response.headers["Date"])
                age = int(response.headers.get("Age", 0))
                limit = MAX_BOOK_AGE if path.endswith("/orderbook") else 60
                if not (
                    server.tzinfo
                    and 0 <= age <= limit
                    and -2 <= (received - server).total_seconds() <= limit
                    and 0 <= (received - start).total_seconds() <= limit
                ):
                    raise FeedError("Stale or clock-skewed Kalshi response")
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise FeedError("Expected JSON object")
                return payload, dict(
                    requested_at=start.isoformat(),
                    server_at=server.astimezone(UTC).isoformat(),
                    received_at=received.isoformat(),
                    age_seconds=age,
                )
        except HTTPError as exc:
            exc.close()
            if allow_missing and exc.code == 404:
                return None, None
            if attempt or exc.code not in (502, 503, 504):
                raise FeedError(f"Kalshi GET {path} returned HTTP {exc.code}") from exc
        except (OSError, HTTPException) as exc:
            if attempt:
                raise FeedError(f"Kalshi GET {path} failed: {exc}") from exc
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise FeedError(f"Invalid response or missing timestamp on {path}") from exc
        time.sleep(0.4)


def event_ticker(target):
    if isinstance(target, str):
        target = date.fromisoformat(target)
    if not isinstance(target, date) or not 2000 <= target.year < 2100:
        raise FeedError("Expected a chart date")
    return f"{SERIES}-{target.year % 100:02d}{MONTHS[target.month - 1]}{target.day:02d}"


def _check_ticker(ticker, event=False):
    pattern = rf"{SERIES}-[0-9]{{2}}[A-Z]{{3}}[0-9]{{2}}"
    if not event:
        pattern += r"-[A-Z0-9_-]{1,100}"
    if not isinstance(ticker, str) or not re.fullmatch(pattern, ticker):
        raise FeedError("Expected a daily US Spotify ticker")


def list_open(series=SERIES):
    """Return active metadata only. Never use the listing's cached prices for entries."""
    if not isinstance(series, str) or not re.fullmatch("[A-Z0-9_]{1,80}", series):
        raise FeedError("Invalid series ticker")
    params = dict(series_ticker=series, status="open", limit=200)
    markets, seen = {}, set()
    for _ in range(100):
        payload, _ = _get("/markets", params)
        rows, cursor = payload.get("markets"), payload.get("cursor")
        if not isinstance(rows, list) or not isinstance(cursor, str) or cursor in seen:
            raise FeedError("Invalid or repeated Kalshi market page")
        for m in rows:
            if not isinstance(m, dict):
                raise FeedError("Invalid market metadata")
            event, ticker = m.get("event_ticker"), m.get("ticker")
            if not (
                isinstance(event, str)
                and event.startswith(series + "-")
                and isinstance(ticker, str)
                and ticker.startswith(event + "-")
            ):
                raise FeedError("Inconsistent market identity")
            if m.get("status") != "active":
                continue
            if ticker in markets and markets[ticker] != m:
                raise FeedError("Conflicting duplicate market")
            markets[ticker] = m
        if not cursor:
            return [markets[k] for k in sorted(markets)]
        seen.add(cursor)
        params = dict(params, cursor=cursor)
    raise FeedError("Kalshi pagination limit exceeded")


def discover(target):
    """Select the exact daily chart event. Caller checks rule text and track identity."""
    event = event_ticker(target)
    return [m for m in list_open() if m["event_ticker"] == event]


def fees(event_ticker=None):
    """Quadratic taker parameters for one whole-contract fill by a direct member.

    Use the event argument for entry decisions. A series-only read is diagnostic.
    https://docs.kalshi.com/getting_started/fee_rounding
    https://kalshi.com/docs/kalshi-fee-schedule.pdf
    """
    if event_ticker is not None:
        _check_ticker(event_ticker, event=True)
    data, stamp = _get(f"/series/{SERIES}")
    series = data.get("series")
    if not isinstance(series, dict) or series.get("ticker") != SERIES:
        raise FeedError("Wrong Kalshi series")
    kind, multiplier = series.get("fee_type"), series.get("fee_multiplier")
    if event_ticker is not None:
        data, stamp = _get(f"/events/{event_ticker}")
        event = data.get("event")
        if not (
            isinstance(event, dict)
            and event.get("event_ticker") == event_ticker
            and event.get("series_ticker") == SERIES
        ):
            raise FeedError("Wrong Kalshi event")
        if event.get("fee_type_override") is not None:
            kind = event["fee_type_override"]
        if event.get("fee_multiplier_override") is not None:
            multiplier = event["fee_multiplier_override"]
    if (
        kind not in ("quadratic", "quadratic_with_maker_fees")
        or type(multiplier) not in (int, float)
        or not math.isfinite(multiplier)
        or multiplier < 0
    ):
        raise FeedError("Unsupported Kalshi fee schedule")
    return dict(
        fee_type=kind,
        fee_multiplier=multiplier,
        fee_quantum=0.0001,
        fee_at=stamp["received_at"],
        event_ticker=event_ticker,
    )


def _best(levels):
    if not isinstance(levels, list) or not levels:
        raise FeedError("Missing bid depth")
    prices = {}
    for row in levels:
        if not (
            isinstance(row, list)
            and len(row) == 2
            and all(isinstance(x, str) for x in row)
            and re.fullmatch(r"0[.]\d{1,4}", row[0])
            and re.fullmatch(r"\d{1,16}(?:[.]\d{1,2})?", row[1])
        ):
            raise FeedError("Malformed fixed-point price or depth")
        p, quantity = map(Decimal, row)
        if not 0 < p < 1 or quantity <= 0 or p in prices:
            raise FeedError("Invalid or duplicate book level")
        prices[p] = quantity
    price = max(prices)
    return price, prices[price]


def book(ticker):
    """A YES ask is the complement of the best NO bid, at exactly that bid's size."""
    _check_ticker(ticker)
    data, stamp = _get(f"/markets/{ticker}/orderbook", {"depth": 1})
    fp = data.get("orderbook_fp")
    if not isinstance(fp, dict) or data.get("ticker", ticker) != ticker:
        raise FeedError("Missing or mismatched Kalshi book")
    bid, bid_size = _best(fp.get("yes_dollars"))
    no_bid, ask_size = _best(fp.get("no_dollars"))
    ask = 1 - no_bid
    if bid >= ask:
        raise FeedError("Locked or crossed book")
    return dict(
        ticker=ticker,
        quote_at=stamp["received_at"],
        quote_source="orderbook",
        yes_bid=float(bid),
        yes_ask=float(ask),
        ask_size=float(ask_size),
        bid_size=float(bid_size),
        **stamp,
    )


def settlement(ticker):
    """Only final binary outcomes permit a payout. Other determinations can change."""
    _check_ticker(ticker)
    data, stamp = _get(f"/markets/{ticker}", allow_missing=True)
    if data is None:
        data, stamp = _get(f"/historical/markets/{ticker}")
    m = data.get("market")
    if not (
        isinstance(m, dict)
        and m.get("ticker") == ticker
        and m.get("event_ticker") == ticker.split("-", 2)[0] + "-" + ticker.split("-", 2)[1]
        and m.get("market_type") == "binary"
    ):
        raise FeedError("Inconsistent settlement identity")
    if m.get("status") != "finalized":
        return None
    result = m.get("result")
    when = _utc(m.get("settlement_ts"))
    if (
        result not in ("yes", "no")
        or when > _utc(stamp["received_at"])
        or when < _utc(m.get("close_time"))
    ):
        raise FeedError("Invalid or nonbinary settlement")
    payout = int(result == "yes")
    value = m.get("settlement_value_dollars")
    if value is not None and not re.fullmatch(rf"{payout}(?:[.]0+)?", str(value)):
        raise FeedError("Conflicting settlement payout")
    return dict(
        ticker=ticker,
        result=result,
        settlement_yes=payout,
        settled_at=when.isoformat(),
        observed_at=stamp["received_at"],
    )
