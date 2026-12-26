# Prediction-market replay — research only

Astra 0.3 never authenticates, places, cancels or manages an order. Its public
archive downloader performs GET requests only. The offline replay is a model
comparison, not evidence of executable profits or advice to trade.

## Contract scope matters

For example, [Kalshi's July 2026 artist contract](https://kalshi.com/markets/kxranklistsongspotusa/who-wil-have-a-1-song-on-spotify-/kxranklistsongspotusa-26aug01)
settles from whether a credited artist reaches #1 on **any** Spotify Daily Top
Songs USA chart during the month. This is not a daily mutually exclusive track
winner; more than one artist may succeed. Other contracts count #1 days or
streams and are not covered by the current two forecast scopes. Never infer the
settlement rules from a ticker or display title.

The artist model forecasts the probability of at least one qualifying day from
the next chart date to an exact target end, using the horizons requested at
training. A contract which began before that next date is eligible only if a
reviewer verifies its prior condition is still unsatisfied at decision time.
Do not model a later-starting period or different chart and pretend it matches.

## Archive data

Kalshi documents [historical market candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks)
and [market metadata](https://docs.kalshi.com/api-reference/historical/get-historical-market);
current-dataset candles use [a separate endpoint](https://docs.kalshi.com/api-reference/market/get-market-candlesticks).
Astra saves the full source JSON (including market rules/result) and a simple
CSV of completed bid/ask candle closes, identified by exchange timestamps.
Candles do not establish displayed depth at the ask, nor are historical
quotes guaranteed fills. Volume/open interest must not be treated as ask size.

```sh
astra kalshi-candles --ticker KXRANKLISTSONGSPOTUSA-26AUG01-MOR --start 2026-07-01T00:00:00Z --end 2026-07-30T00:00:00Z --period 60 --output data/market-mor
```

Use `--live-dataset --series SERIES_TICKER` only when the market belongs to
the non-archived data tier. This is a read-only request. Respect API rules and
rate limits; an API error is not an empty quote archive. The adapter is
mock-tested and live availability must be verified locally.

## Build the reviewed quote archive

Combine independent chart publication records, verified contract mappings
and historical market quotes into a CSV. Never use future settlement to label
the quote as eligible for purchase, and do not substitute a last trade, candle
low, or end-of-day price for the contemporaneous ask.

| Field | Meaning |
|---|---|
| scope | track_next_day or artist_any_day, exactly matching forecast |
| chart_market | Exact chart identifier used in the study |
| data_kind | observed, synthetic, or unverified (must match the forecast) |
| origin | Latest chart date actually public at quote time, ISO day |
| target_start / target_end | Exact next chart day / last day of remaining forecast window |
| candidate_id | Immutable track ID or manually reviewed credited artist ID (not OTHER) |
| ticker | Exchange market identifier |
| quote_at | Timestamp of observed quote, explicit UTC/offset |
| chart_available_at | Documented chart release/capture timestamp, not date inferred from row |
| market_open_at / market_close_at | Actual market open and close timestamps |
| outcome_known_at | Earliest timestamp when outcome became publicly known, independently verified |
| settled_at | Actual exchange settlement timestamp |
| contract_start / contract_end | Original calendar-date settlement boundaries |
| mapping_verified | Reviewer confirms exact chart, scope, candidate, rules and timestamps |
| prior_condition_clear | Reviewer confirms no previous qualifying event for a remaining-window contract at origin |
| quote_source | orderbook (historical displayed ask size), candle_close (indicative only), or synthetic |
| yes_bid / yes_ask | Contemporaneous dollar quotes between zero and one |
| ask_size | Displayed contract quantity at that exact ask; required for orderbook |
| fee_multiplier / fee_quantum | Verified fee assumptions for market and date, in dollars |
| settlement_yes | Binary exchange settlement, 1 or 0; nonbinary/void cases unsupported |

The replay refuses a chart/settlement mismatch, post-outcome quote, quote before
chart availability, incompatible event window, unknown contract semantics, and
unmatched forecast identity. Quotes with no forecast are counted as unmatched
rather than invented estimates. A reviewed mapping is a human input; flags
alone are not independent verification. Do not omit unmatched or unfavorable
markets selectively. Supply complete archives chosen without inspecting
profit outcomes, and report coverage.

## Offline policy

- Each supplied model gets its own fixed simulated bankroll and identical quote archive.
- The default simulation uses a $100 starting balance, $1 maximum per-market
  all-in spend, $10 maximum committed cash, and minimum estimated edge of 0.02
  after fees. These are fixed experimental settings, not recommended stake sizes.
- YES only, one entry per ticker, integer contracts capped by recorded visible
  size and available cash. Quotes are processed chronologically; payout stays
  unavailable until the recorded settlement timestamp. Slippage/queue risk
  are not guaranteed captured. No credit, leverage, compounding strategy or
  order placement exists.
- Fees use a per-batch ceiling of 0.07 × coefficient × contracts × price ×
  (1 − price) to the provided historical fee quantum. Verify applicable
  terms and rounding from the [Kalshi fee schedule](https://kalshi.com/fee-schedule)
  for the contract and execution date; do not assume current fees applied in
  the past. Fractional positions, special fee schedules not expressible by
  this formula, rebates and void/nonbinary settlements are excluded.
- A candle-close quote is excluded unless `--allow-indicative` is passed.
  Even then, only one hypothetical contract can be tested per ticker and the
  report is explicitly labeled indicative; there is no claim of executable depth.
- The report shows spend, net P&L, ROI on spend (undefined with zero trades),
  wins, low-price (ask ≤ 10 cents) trading outcomes, exposure, realized-equity
  drawdown (not mark-to-market), first-matched-quote Brier scores (including
  abstentions) against market midpoint, and exclusions. The probability-model
  selection is made on validation before the replay. The choice of risk settings
  must be fixed before test, not optimized on observed test profit.

```sh
astra paper-trade --forecasts outputs/real-artist/test-forecasts.csv --quotes data/reviewed-quotes.csv --output outputs/real-paper
```

Use `--allow-indicative` only for separately labeled candle-based exploratory
results. Real-world edge requires credible samples with calibrated probabilities,
positive net P&L after realistic costs, robust performance across independent
periods, and ultimately prospective paper forecasts/order-book snapshots.
