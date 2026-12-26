> **Superseded market result (2026-12-26):** The author's newly uploaded original Spotify archive identified discordant historical forum copies in 11 earlier replay origins, affecting 128 of the 137 matched contracts overlapping that archive. The previous market-probability comparison below is not reliable evidence of an edge. See [original-data audit and corrected replay](ORIGINAL_DATA_AUDIT.md). The old report is preserved for transparency.

> This is a preliminary research report. The data inventory below describes the separately saved private research ZIP, not files committed in this repository. Raw source tables and market records are not redistributed in Git.

# Astra real-data archive and exploratory study
Retrieval date: 2026-12-26. Base software: Astra 0.3, GitHub PR #1.

## Data inventory
- `us-2017-2021.csv`: 362,600 observed U.S. Spotify Daily Top 200 rows, 1,813 complete dates, 2017-01-01 through 2021-12-31. Excludes 13 missing/incomplete dates, all in 2017. Original public source: https://github.com/HipsterVizNinja/Spotify-Top-200/blob/main/Daily/daily_us_merged.csv ; Git blob SHA 3134461c35dc4dab7108002d325a0f451153acde; normalized SHA-256 d9ac866b4c14a0d39fadf24d2ddd6fe27074aa6467c77a085fda3c0d22fcd387.
- `us-2017-2021-top100.csv`: exactly the top 100 of those days; used to match candidate depth in the later experiment.
- `recent-us-top200.csv`: 44,400 chart rows over 222 complete archived Top 200 dates (2024-12-02 through 2026-08-01), with separate per-date provenance.
- `recent-us-top100.csv`: 32,500 chart rows over 325 validated dates (2024-12-02 through 2026-12-22) from Wayback/Kworb and dated contemporaneous BuzzJack chart tables. Excludes 73 conflicting dates. The archives are incomplete; 114 adjacent chart pairs, 249 chart dates overlapping Kalshi daily events, 53 strict timing-eligible pairs. No interpolation or guessed streams. Smaller-depth charts are not treated as complete Top 200 charts.
- `kworb_cdx.json`, `kworb-snapshots/`: archived index and original public Kworb chart HTML captures. Forum chart provenance is retained as URL and capture/post timestamp; unrelated forum conversation is not included.
- `KXSPOTIFYD-historical.json`: 8,769 real settled daily U.S. song contracts (592 events, 2024-10-28 through 2026-07-01).
- `KXRANKLISTSONGSPOTUSA-historical.json`: 263 monthly multiple-winner artist contracts across 6 events.
- `KXSPOTIFYGLOBALD-historical.json`: 7,872 daily global song contracts, not used in this U.S. experiment.
- `pilot-candles/`, `expanded-candles/`: raw public Kalshi archived quote-candle responses for the specific decision windows; these are NOT a complete candle archive of every contract. 
- `historical-ablation/`, `historical-top100-ablation/`: detailed result JSON, daily scores and frozen selected models (large regenerated forecast tables omitted).
- `pilot-*` / `expanded-*`: fixed eligible pair lists, chart forecasts, quote matching audit, selected indicative quotes, ledger and metrics. The pilot used an initial coverage snapshot; two of its pairs were subsequently excluded when the full source archive conflicted.
- `reproduction/`: one-off experiment scripts (Python, lxml, Astra 0.3), and reproduction instructions.

The market archive is obtained via https://external-api.kalshi.com/trade-api/v2/historical/markets, and candles via `/historical/markets/{ticker}/candlesticks`. The source is public market information; no authenticated endpoint, account data or order execution was used. Public documentation: https://docs.kalshi.com/api-reference/historical/get-historical-markets and https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks . Data are retained here for private research; underlying source redistribution rights have not been verified.

## Historical chart experiment
The four chronological segments ended 2019-12-31 (train), 2020-06-30 (calibration), 2020-12-31 (validation/model selection), 2021-12-31 (test). The 365-day test was not used to select models. Source period predates the Kalshi contracts and is a forecasting efficacy experiment, not a market-return experiment.

| Model | Top 200 test log loss |
|---|---:|
| Persistence | 0.737647 |
| Linear seasonal logarithmic | 0.633567 |
| Linear full wave | 0.640738 |
| Linear full wave raw velocity | 0.640541 |
| Linear Fourier log (selected on validation) | 0.641228 |

Selected model's improvement versus persistence: 13.07% lower log loss (mean paired absolute improvement 0.096419; exploratory 7-day moving-block bootstrap interval 0.03452–0.16144). Both models picked the winner 85.21% of days and 0/54 leadership changes; 19/54 changes were to a track outside the previous top 200. The selected model assigns better probabilities on challenger days, but does not solve candidate arrival. The 100-depth replicate selected the same configuration: 0.633108 vs 0.737025 (14.10% lower log loss). The log-vs-raw ablation is nearly neutral, and phase/Fourier gains over simple seasonal momentum are not robust in these tests. Do not infer a unique wave mechanism or a trading edge.

## Market experiment constraints
- Reconstructed charts are incomplete and unevenly timed. Exact archive capture or contemporaneous posted timestamps serve as conservative availability evidence; forum post times cannot guarantee no edits. Later conflicting copies are excluded.
- Recent rare snapshots affect legacy observation-index signal features; a chart gap is not a zero stream count and is not filled. Some adjacent observations in the legacy features are not adjacent calendar dates. No claims about physical wave functions or extrapolated market probabilities.
- A frozen Top 100 Fourier model (selected on 2020 validation) and calibrated persistence baseline were used, with features from only those recent charts documented as available before the relevant decision. Old data were used to fit but not inserted into the recent sparse history. This is an exploratory transfer experiment subject to distribution shift.
- Daily track rules only. Monthly artist markets are saved but not evaluated; separate full artist credits plus window histories are needed. The analysis does not cover every listed song: unresolved or out-of-chart titles have no tradable Astra identity and are excluded, with coverage reported. Matches use exact normalized unique title and rule text, chart winner ID and settlement consistency; this is an automated mapping, not a complete manual review of artist/version identity. 
- The fixed pilot required the exact first hourly closing candle after chart availability. The expanded experiment obtains the hourly decision window up to the end of the target chart date and uses the first valid two-sided completed candle. That decision rule was specified before the expanded quote retrieval; it avoids using a closing price after the outcome.
- Target day-end UTC is used as the conservative earliest conceivable finalized chart outcome, not a claimed actual publication timestamp. Forecasts use actual observed chart data only.
- Simulated policy is Astra 0.3 defaults: $100 starting simulation, at most $1 all-in per market, $10 reserved exposure cap, one indicative contract per market and at least two percentage points of modeled probability net edge. Illustrative 7% fee coefficient with cent rounding; period-specific schedule and historical displayed depth unavailable. Candle quotes are not guaranteed executable fills; market midpoint is a forecast proxy rather than executable ask. There is no claim of realizable profits.

## Real Kalshi replay results
Complete expanded retrieval: 726 candidate-market candle histories from 53 fixed time-eligible chart pairs and 907 listed contracts. Of the 907, 72 were not open at the selected initial decision time, 109 lacked a unique exact-title current-chart candidate, 112 of the retrieved histories lacked an eligible two-sided completed quote, one later mapping was not unique, one had a conflicting version identity, and two failed independent chart/settlement consistency. 610 contracts over 52 event dates remained (24 YES settlements). All 726 retrieval calls completed. No excluded outcomes are counted as losses or wins; the reported performance is on the matched subset only.

| Model / market proxy | Brier, pooled contract-level | Indicative trades | Wins | Total spend | Net P&L |
|---|---:|---:|---:|---:|---:|
| Market midpoint | 0.045329 | — | — | — | — |
| Persistence | 0.023582 | 17 | 6 | $7.08 | -$1.08 |
| Astra Fourier | 0.019062 | 19 | 6 | $6.58 | -$0.58 |

Equal event-date weighted Brier: market 0.038829, persistence 0.023428, Astra 0.018315. Exploratory whole-event bootstrap interval for equal-day weighted Astra improvement vs market: [0.00409, 0.03844]. This resampling ignores dependence across days and the selective availability of archived quotes, so it is not confirmatory statistical evidence. The one-contract candle replay has no displayed-size guarantee and uses an assumed fee schedule. It shows **no positive overall P&L** for either model, not investment advice or a demonstrated tradeable edge.

Astra's simulated low-ask (≤ $0.10) subset: 6 hypothetical trades, one win, +$0.66 after assumed fees. Persistence: 3 hypothetical trades, one win, +$0.82. The matched quote universe included 429 low-ask contracts but only one YES settlement, so this result is driven by one observation and must not be generalized. Do not optimize thresholds to this sample.

Across the separately labeled 53 recent observed chart transitions, the frozen Fourier model has log loss 0.791848 vs persistence 1.151015 (31.20% lower); both top-pick accuracy 67.92%, both zero of 17 leader changes correctly predicted. 12 of 17 changed winners were outside the prior Top 100 candidate set. This explains a critical structural limitation: chart-only models cannot assign a specific probability to a fresh release that hasn't charted. Improving an explicit ex-ante release/candidate universe, not merely fitting existing-chart momentum, is the next research priority.

The historical legacy-eleven linear model called 7/54 transitions in 2021, at a worse overall loss (0.939855), suggesting a distinct challenger objective merits testing. The full-wave model does not yet prove independent contributions from logarithmic velocity compression or phase. The Fourier selection improves probabilities but the seasonal model's 2021 log loss is slightly lower; no mechanism-specific or publishability claim is warranted without a prospectively specified replication and literature review.
