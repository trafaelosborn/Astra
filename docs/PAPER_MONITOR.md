# Astra US daily Spotify paper monitor

The selected signal is the one-day log-volume race described in [the study](VOLUME_FINDINGS.md). The selection follows retrospective evaluation. Prospective results must be reported separately. The primary signal is never switched to the raw simulation or the hybrid after observing outcomes.

## Decision protocol

* Only the US Spotify daily #1 event KXSPOTIFYD for the current UTC date is eligible. The origin is the preceding calendar day. Polls may arrive after trading starts. No catch-up trades, substituted weekly markets, trading credentials, account reads or order requests.
* Capture the [public US chart mirror](https://kworb.net/spotify/country/us_daily.html) with a receipt timestamp and digest. Validate all 200 positions. Keep the first capture. The chart archive has gaps, so the first forecasts can be missing recent momentum. Each forecast reports the observed dates in the past 31 days. The historical prefix contains 1,243 study dates plus 93 archived full chart dates through August 1, 2026. An unobserved date is never filled with invented streams.
* Collect prospective [weekly singles](https://www.shatterthestandards.com/feed) only when received before target UTC midnight. Retain the first accepted issue for that target. Exclude songs already observed over the preceding 31 chart calendar days. The model supports verified album tracks but this automated feed only covers singles. No reconstruction after the cutoff. Coverage will differ from the historical album study. Store a forecast even when its release list is empty.
* Validate event date, rule, active binary market, uniquely matching normalized song title and primary credit. Reject ambiguous names, duplicate exposure, late charts, expired windows, empty or crossed books and stale responses. Repeated checks can retry missing books. A decision on a valid book, including a pass, is final. Kalshi's [public order book](https://docs.kalshi.com/getting_started/orderbook_responses) exposes bids on both sides. A YES ask is one dollar minus the best NO bid, with the size at that price. Require a positive YES bid and at least one full contract offered. HTTP time and local receipt time bound staleness. These snapshots cannot establish queue position, fills or exact exchange-side quote age.
* Start with $100 simulated cash. Use one YES contract. Model a fill 1¢ above the displayed ask and recompute the fee at that price. Apply the event or series quadratic multiplier times 0.07 times price times one minus price, rounded up to the [direct-member precision](https://docs.kalshi.com/getting_started/fee_rounding) of $0.0001 for these single-contract fills. Require at least 2¢ remaining edge, adequate cash and at most $10 open cost. Record 0¢ and 2¢ slippage alternatives on the same entries. These assumptions differ from the archived candle study and do not describe the user's account.
* Wait for a finalized binary determination from Kalshi to credit simulated payouts. Positions with unresolved outcomes remain open. The chart mirror can score named forecasts but cannot settle a trade. Compare Astra and market midpoint Brier loss on all resolved eligible books, including passes. Score the incumbent benchmark over the full set of observed forecast dates. Keep paper exposure, net realized profit, costs and forecasts distinct.

## Reproduction and operation

The private runtime contains a built wheel, pinned dependency versions, native XGBoost models, JSON coefficients and trees, the historical chart prefix and a manifest. SHA-256 checks bind the model and prior. No pickle loading, training or API keys are required for polling. Keep the versioned paper ledger separate. The scheduled poll is an external task. Starting this program by itself performs one check and exits.

```bash
# In the extracted private runtime, using an isolated test copy of the ledger
python -m pip install -r requirements.txt
export PYTHONPATH=astra_charts-0.3.0-py3-none-any.whl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m astra.watch --state /absolute/path/to/ledger-copy.json
```

Only a new independent study should use --initialize, once, on a nonexistent path. Never reinitialize the active ledger or run a second writer against it. The on-disk update uses a lock and atomic replacement, with the remote save conditional on the specific Library version read. Monitor feed failures. A missing contract or a stale chart produces no paper trade.

To reproduce the fitted artifacts in a clean research checkout, use the private study inputs and the versions recorded in the results. Packaging the live prefix also uses data/research/recent-us-top200.csv from the earlier private chart reconstruction. Use the packaged prefix directly for an exact replay of the forward state. Rebuilding does not update the active release.

```bash
python -m astra.forward_prior --chart data/user-archive/mongo-us-complete.csv
python -m astra.frozen
python -m examples.volume.pack
```

The pre-allocation control was checked over 84,196 historical candidate rows. The complete frozen pipeline reproduced all seven model vectors within 1e-12 on May 16 and 17, 2025 with the chart truncated at each origin, covering both a major release and an empty catalog.
