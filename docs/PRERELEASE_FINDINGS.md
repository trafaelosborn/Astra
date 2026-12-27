# Astra: prerelease intelligence, exploratory retrospective

## Data and design
- Same daily US Spotify chart archive and 2025 Jan 1–Aug 12 evaluation already used in the competition study; 224 evaluable daily targets. This is not an untouched prospective test.
- Weekly Shatter the Standards release lists: 80 of 84 sought Fridays (49 of 52 in 2024; 31 of 32 in 2025 through Aug 8). Missing 2024-01-05, 2024-12-20, 2024-12-27, 2025-01-03. Extracted 12,165 factual listing records (6,862 single, 5,303 album/EP); records are not necessarily unique songs. Excluded marked non-streaming entries, six malformed lines, and slash-separated multi-track ambiguity in modeling. Source audit includes article URLs and lines, with timestamps retrieved from publisher JSON-LD and article metadata. Of 80 sources, 56 reported publication before target UTC midnight; only 31 also reported latest modification before midnight (21 in 2024, 10 in test). These are publisher-reported metadata, not archival snapshots; dates and contents may have been revised. Coverage is not exhaustive.
- Source selection was all observed Fridays from one publisher, not searches on winners. Extracted under album/EP versus single headings, separating performer and title at a dash/colon; retained factual metadata only. Manual/heuristic extraction and credit matching can miss releases. Archive records and source audit are supplied in the private research package.
- Primary test uses singles only; an album title is not a track. Features use prior 7/90/365-day chart activity, and no candidate ID or popularity from a future chart. Candidate must not match a track seen in the prior 30 elapsed days. Fixed artist weight and logistic top-20 proxy compared to uniform with chronology: catalog training Jan–Jun 2024, validation Jul–Dec 2024. Only two positive top-20 proxy samples among 595 training candidates; artist weight chosen by validation conditional NLL, not by the 2025 result.
- Only 1 training OTHER winner on strict catalog dates, 0 covered. Beta(1,1) shrinkage assigns one third of base OTHER probability across catalog candidates (weak prior, not a reliable estimate). Residual OTHER and known track mass retained. Labels matched by normalized title and credits separately from features. H1 uses earlier release-adjusted baseline; H2 retrains linear/XGB hazard and challenger on two-chart-day labels. H2 features are origin-only; complete consecutive chart windows define retrospective eligibility.

## Results
2025 strict catalog: 778 singles on 10 Fridays. Among eight dates with a charted release, artist weight ranked the best charting release first on 5 (uniform 0, top-20 proxy 2). H1 conditional best-release NLL validation: uniform 4.5421, artist 2.9606, proxy 3.4274; test 4.3474, 1.0406, 2.6400 respectively. This is conditional on a listed song charting, not a #1 success rate.

| Newly represented actual #1 | Release date | H1 catalog rank | H1 prob | H2 prob |
|---|---|---:|---:|---:|
| Morgan Wallen/Post Malone — I Ain't Comin' Back | 2025-04-18 | 2/93 | 3.557% | 3.215% |
| Sabrina Carpenter — Manchild | 2025-06-06 | 1/106 | 2.669% | 6.345% |

Two of five OTHER-winning dates with strict preview coverage, and two of 224 total dates. Both among top three announced candidates (uniform zero), neither forecast overall argmax. H1 expanded-support NLL artist .605760, uniform .636999, proxy .620358; H1 accuracy 83.04% denotes correct category including residual OTHER, not 83% named-song accuracy. H2 expanded NLL artist .837658, uniform .868902, proxy .849019; accuracy 74.55%. Base H2 XGB (without release names) NLL .810798, accuracy 75.45%, hazard AUC .791393 on 55 change days/224. Base categorical NLL on collapsed OTHER cannot fairly compare directly to expanded support. On common expanded support the no-announcement baseline gives the new names zero probability and is appropriate for binary market Brier comparison.

## Historical market comparison
| Decision timing | Contracts / dates | Market midpoint Brier | No release info | Uniform catalog | Artist catalog | Paper YES net / spend |
|---|---:|---:|---:|---:|---:|---:|
| H1 release-day | 147 / 24 | .020572 | .053650 | .053631 | .053175 | -$1.48 / $2.48 |
| H2 pre-midnight UTC | 10 / 2 | .013278 | .136883 | .136626 | .130557 | -$0.32 / $0.32 |

H1 146 previously matched contracts plus Wallen on Apr 18; one other new match task (Azizam) had no valid two-sided quote. Wallen YES contract (KXSPOTIFYD-25APR18-IACB) bid .88/ask .90 at 21:00 UTC release day. H2 strict advance timing verified April 16 chart available April 17 19:50:47 UTC; weekly preview latest update April 17 23:02:40 UTC; forecast eligibility from 23:04; first valid minute candle closed 23:20 with YES bid .84/ask .91. Actual settlement YES; Astra artist estimated 3.21%. A separate contemporaneous April 15 news report supports an even earlier announcement (https://countrynow.com/morgan-wallen-announces-release-date-for-rebellious-anthem-feat-post-malone-i-aint-comin-back/). It is an audit source only, not a retroactive primary model input. May 16 was second qualifying H2 chart/preview date. Most candidate quotes were not eligible; winner What I Want's contract opened after midnight UTC. H2 does not independently validate an earlier window beyond the two dates.

Paper engine uses fixed $100 starting cash, up to $1 allocated per market, $10 open cost ceiling, minimum model edge .02, fee assumptions, indicative candle closes with unknown depth, no fills claimed. H1 13 identical entries for all variants (1 winner); H2 4 identical entries (0 wins). Both lose money. No actual orders; no estimated live execution return. Same-date contracts correlated; tiny and selective historical sample; no inference of profitability.

## Next acquisition
Album tracks must be sourced at title level from contemporaneous tracklists. A separate exploratory album-query list selected up to two candidate albums/week by chart history at the two-day origin, requiring top-10 artist history (six album records in the 2025 strict weeks). Not incorporated into primary forecasts or used to select an observed winning track. In particular Big Loud's pre-release press release revealed the full 37-title Morgan Wallen album before May 16 (https://bigloud.com/morgan-wallen-confirms-tracklist-to-fourth-studio-album/); this is motivating evidence for a complete-featured-credit tracklist ingestion layer. Need all comparable shortlisted albums, source version provenance, album-level mass sharing (do not give a long album 37 independent chances), and failure/absence records. Prioritize exact announcement timing, artist/collaboration history, announced single vs album track, historical debut performance, and market listing/price curve. Fresh prospective data is essential.

## Reproduction
Run from repo root with chart archive and existing competition outputs under data/user-archive and data/competition/music-upload (see prior findings). Extract the private result package under data/prerelease (paths are relative inside ZIP). Frozen release CSV, source timestamps, predictions and indicative quotes preserve the original replay. Refreshing sources will not guarantee identical results. 
```sh
python -m astra.advance data/user-archive/mongo-us-complete.csv data/prerelease/h2-base --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12
python -m astra.prerelease data/user-archive/mongo-us-complete.csv data/prerelease/weekly-releases.csv data/prerelease/source-timestamps.csv data/competition/music-upload/test-release-adjusted-probabilities.csv.gz data/prerelease/h1 --horizon 1
python -m astra.prerelease data/user-archive/mongo-us-complete.csv data/prerelease/weekly-releases.csv data/prerelease/source-timestamps.csv data/prerelease/h2-base/test-probabilities.csv.gz data/prerelease/h2 --horizon 2
python examples/prerelease/replay_market.py --horizon 1
python examples/prerelease/replay_market.py --horizon 2
```
Market replay also requires prior verified quote and timing files and historical market JSON under data/research. Timestamp refresh: python examples/prerelease/verify_sources.py data/prerelease/source-audit.csv data/prerelease/source-timestamps.csv. Unit/regression suite including neural tests: 71 passed; lint passes. No changes to main or live trading.
