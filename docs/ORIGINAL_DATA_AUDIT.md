# Astra original-data audit and observed-data replication

Source: https://github.com/trafaelosborn/Astra/tree/3a7c945036f69666386e818df3967132010e240d/datasets . All downloaded source blobs verified against the commit's Git SHA-1. Analysis uses Astra 0.3 draft research code. Source data already exists in the user's repository and is not republished here.

## Provenance and data suitability

- Original MongoDB export: 4,429 track documents, 252,181 observations, all 1,261 calendar dates from 2022-03-01 to 2025-08-12; no duplicate date/rank or track/date. 1,243 complete Top 200 dates (248,600 rows); 18 incomplete dates excluded in this experiment (19 missing ranks total). Normalized fingerprint 90bc6ec636851ff1db410c956910485eacb34fc802ca66db54694bf8bc216c12. 1,256 complete Top 100 dates, including all three historical Christmas seasons; five defective Top 100 dates omitted.
- Published Astra 180-day snapshot matches the corresponding 36,000 normalized Mongo rows byte-for-byte under the canonical fingerprint (338bb8d23054ffeb5f0bce4d91784ccab610b908a41dadd56eaff55f8a7d6050).
- Across 128 overlapping Wayback Top 200 chart dates, all 25,600 date/rank stream values agree with the original Mongo archive. Title metadata differ due to e.g. featured-artist suffixes.
- The earlier mixed Top 100 archive overlaps 108 original-data dates, with 89 fully corroborated date/rank stream sequences and 19 inconsistent sequences. Prior expanded replay included 16 dates overlapping the original export. Only 5 origin and target pairs agreed; the other 11 forum-based origins disagree with the actual chart on that date. Of 137 previously matched contracts in the overlapping period, 128 used a discordant pair. **The earlier mixed-source market comparison in OBSERVED_RESEARCH.md is superseded as evidence of market advantage.** Other dates beyond the original archive's last date still require independent validation. No attempt is made to infer an edited post's chart publication time.
- Cassandra U.S. CSV: 64,797 rows, 321 dates; 600 exact duplicate rows on 3 dates, no remaining duplicate date/rank after deduplication. All 63,200 exact date/rank/streams overlaps with the complete original Mongo archive (316 dates) agree. Its track URIs and the Wayback IDs support a strict bitemporal identity crosswalk: 1,365 unique bidirectional Mongo-to-Spotify IDs with at least two corroborating dates, covering 146,806 original complete-chart rows. 192 Mongo IDs have ambiguous possible Spotify IDs; do not merge automatically. Crosswalk is a retrospective data-cleaning aid, not a future predictor.
- Global five-day files are a separate regional market, insufficient for a serious global backtest. Do not merge them into U.S. charts. The original hyperparameter export confirms hype cap 50 and momentum decay 0.85, plus the historical feature weights and collapse parameters; 100 tuning-history rows document search configurations but no per-row timestamps. They are useful for historical reconstruction, not for safe as-of fitting or choosing a successful configuration after looking at test outcomes.
- 287 daily U.S. Kalshi events overlap complete source charts and 286 have complete adjacent-day origin/target pairs (3,984 contracts). 284 events with one YES result match the actual #1 title after punctuation/featured-artist normalization; three have no YES settlement in retrieved contracts. Of the origin charts, only 30 event pairs meet the conservative timing test using independently corroborated Wayback capture timestamps. 27 of these are post-model-selection (2025); the rest are before selection cutoff.

## Chronological ablation (2025 out-of-sample from new fits)
The protocol uses training through 2023-12-31, calibration to 2024-06-30, selection to 2024-12-31, test through 2025-08-12. The 2025 interval was available to earlier prototype research: these are retrospective, held out from these new model fits, not a previously untouched prospective experiment.

| Model | Complete Top 200 test log loss | Complete Top 100 test log loss |
|---|---:|---:|
| Persistence | 0.73854 | 0.73776 |
| Linear raw momentum | 0.66084 | 0.66239 |
| Linear log momentum | 0.65261 | 0.65929 |
| Linear full wave | 0.69011 | 0.64869 |
| Linear full wave (raw velocity) | 0.69959 | 0.65448 |
| Validation-selected | 0.62460 (XGB seasonal log) | 0.60992 (XGB phase log) |

224 test dates; 38 changed leaders, 10 absent from prior chart. Both selected models and persistence got 83.04% of winners and zero of 38 transitions as top picks. Linear full wave got 2/38 Top 200 transitions, legacy eleven got 6/38 with worse overall log loss. Raw-to-log improvement in the Top 200 linear momentum contrast is 0.00822 (approximately 1.24% reduction, exploratory 7-day moving-block 95% interval [0.00075, 0.01801]); full-wave pair improvement 0.00948 ([0.00093, 0.02083]). Monotonic transform has no effect in the relevant XGB variants. No multiple-comparison correction; not confirmatory inference. Full wave vs seasonal alone remains mixed/worse; no evidence to claim distinctive wave mechanism independently established.

## Supplementary holiday test (2024)
Predeclared earlier split for the Top 100: train through 2022-12-31, calibrate through 2023-06-30, validate through 2023-12-31, test through 2024-12-31. This is an exploratory secondary split, not an independent preregistered study. The period is chosen to capture the holiday indicator window (December 15–31), not to optimize model performance. 361 eligible calendar-day forecasts; validation-selected linear phase-log 0.70141 vs persistence 0.75872.

Holiday subset (17 dates): persistence 0.53613; raw momentum 0.46687; log momentum 0.39742; phase-log 0.32701; seasonal-log 0.38770; linear full wave 3.67833 and linear full wave raw 3.54545. Log transform improves within the simple momentum pair, but the complete linear wave fails badly at Christmas (3/17 top picks versus persistence and phase-log 15/17). This does **not** establish the nominal cap as a hard ceiling or a universal fix. It argues for targeted seasonal and phase modeling and a specific study of why Fourier interactions overreact to sudden holiday regimes.

## Corrected market replay (authoritative source)

Only the 27 post-selection 2025 origin/target pairs with independently verified Wayback availability were considered. 449 listed contracts; 2 were not open at the fixed decision time, 39 had no unique normalized current-chart title, leaving 408 candle histories (44 prior responses reused, 364 fresh responses, all retrieved). Of these 262 had no eligible two-sided hourly close; 146 contracts over 24 dates matched with valid candles, strict unique normalized title and matching rule/settlement. 17 YES outcomes. The prior full mixed-source study is not a reliable result, and its apparently favorable midpoint comparison must not be generalized.

| Model | Matched pooled Brier | Hypothetical trades | Wins | Spend incl assumed fees | Net indicative P&L |
|---|---:|---:|---:|---:|---:|
| Kalshi midpoint | 0.020630 | — | — | — | — |
| Persistence | 0.064320 | 7 | 1 | $2.66 | -$1.66 |
| Validation-selected XGB seasonal log | 0.052894 | 12 | 1 | $2.22 | -$1.22 |

Equal date-weighted Brier: market 0.034016, persistence 0.117015, Astra 0.095978. Market substantially outperforms both chart-only forecasts; Astra is better than persistence but there is **no demonstrated economic edge**. 121 matched asks ≤ $0.10, zero YES outcomes; Astra's hypothetical 7 cheap contracts lost $0.29 with assumed fees. This differs from the first mixed-source result and illustrates why verified provenance matters. Quote-side timestamps are real historical completed candles, not guaranteed fills; market size and exact date-specific fees are unknown, and normalized title matching is not fully manually reviewed artist/version identity. Target chart day end is a conservative lower bound on final outcome availability. All trades were simulations with fixed Astra defaults, no orders and no capital risk. Sample selection depends on historical archive timing and two-sided quotes, so neither the point estimates nor the simulated P&L should be generalized to all Kalshi markets.

## Reproduction

This report is paired with the private derived-output archive, containing source-tree SHA metadata, data comparison and settlement audits, identity crosswalks, the three ablation JSONs/daily test scores/selected model artifacts, fixed eligible date list, raw verified candle responses, forecast table, mapping audits, indicative quote records and ledger. The input raw dataset is already in the pinned GitHub commit and is not duplicated in that archive. The earlier public-source research archive contains the corroborating Wayback chart captures, availability provenance and Kalshi market metadata.

Run `PYTHONPATH=src python reproduction/convert_mongo_export.py` from an Astra checkout with data/user-archive/datasets at the pinned committed revision. Derived CSV paths and the documented chronological cutoff dates reproduce the runs via `astra ablation`. The one-off market acquisition/scoring scripts refer to the prior source archive in data/research. Reproduction requires the pinned source history, Python/Astra dependencies, and the earlier saved market/Wayback archive. 
