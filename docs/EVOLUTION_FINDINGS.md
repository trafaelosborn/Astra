# Astra historical evolutionary ablation — observed findings
**26 Dec 2026. Exploratory research, not a demonstrated trading edge.**

## Inputs and assessment

We reconstructed the archived rank-velocity transformations, including Cassandra 1.0's cubic VBRD and signed logarithmic hype cap, Cassandra 1.5's asymmetric velocity, Marius 2's age-weighted optimization idea, Morrigan's Fourier analysis and Astra's causal Hilbert phase shape. See [locked comparative protocol](EVOLUTION_PROTOCOL.md). This is a feature ablation, not a run of historical executables or reproduction of their originally leaky training/validation procedures. The archive is preserved unchanged.

- Uploaded Spotify chart export: 248,600 records / 1,243 complete Top200 charts (2022-03-01–2025-08-12); 1,231 eligible adjacent day pairs. Test 224 dates. Original historical data was used during prior prototype research.
- Independent compilation of historical Spotify Top100 (2017–2021): 181,300 rows, 1,813 complete charts, 1,808 adjacent day pairs; test 365 days in 2021. Data previously studied in Astra. Source: public GitHub HipsterVizNinja compilation pinned blob 3134461c35dc4dab7108002d325a0f451153acde; normalized inputs and acquisition documented in earlier observed research.
- NYC 311 (same 2022-03-01–2025-08-12 timeframe): official [NYC Open Data 311 service requests](https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9/about_data), aggregate counts by created date and complaint_type, 160,222 category-date rows across 1,261 consecutive days. 103–154 categories per day, no tied #1 categories. Top100 = 126,100 rows. 1,260 adjacent pairs; 224 test days. No individual request data retrieved. Category definitions and recorded counts are revisable; retrospective availability of the daily aggregate is not guaranteed. The domain is demand for municipal services, not a music/market dataset.
- In every evaluation, candidate identities come only from observations at or before origin (age 0 through 30 elapsed days), plus OTHER. No current/past track was allowed to use a future chart's count, identity or rank. Target = **next calendar day**, not next observed track appearance. All variants use the same candidates.

## Validation-selected model performance

NLL is average negative log probability of the actual winner (lower is better); accuracy is top-1. 25 models/cohort (12 feature variants × two families plus smoothed persistence); 75 fits evaluated on 813 test dates in total. Validation is separate from calibration; models chosen by validation NLL, independently for each cohort. A separate predeclared Marius-like selector prioritizes recent validation dates (tau 10).

| Cohort | Persistence NLL | Context-only NLL (same family) | Selected model | NLL | vs persistence | vs context | Top-1 base / model | Changed leader correct |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| Spotify upload | .73943 | .65578 | XGB phase | .62560 | 15.39% | 4.60% | 83.04% / 83.04% | 0/38 |
| Spotify 2021 | .73826 | .67484 | Linear seasonal | .62839 | 14.88% | 6.88% | 85.21% / 85.21% | 0/54 |
| NYC 311 | .81356 | .66834 | XGB phase | .63394 | 22.08% | 5.15% | 75.45% / 78.13% | 7/55 |

Paired exploratory 14-observation block-bootstrap 95% intervals (absolute NLL improvement over persistence): upload [.07960,.15546], 2021 [.04908,.17478], NYC [.07288,.26976]. Versus same-family context [.01409,.05086], [.02896,.06209], [.00089,.07062]. Intervals not multiplicity-adjusted; model families and feature variants share observations. Accuracy had no change on the Spotify cohorts; 29/92 music leader changes came from OTHER (not seen in the candidate history), and every model still missed all 92 changes as its top choice. Improved probability distributions are a distinct objective from top-1 and net trading profitability.

## Evolutionary matched contrasts
Positive NLL improvement = better. Percentage improvement is relative to the comparator. Full results and paired intervals per cohort and family are in `results/evolution/`.

| Intervention (otherwise identical) | Upload Linear / XGB | 2021 Linear / XGB | NYC Linear / XGB |
|---|---:|---:|---:|
| VBRD vs raw | -0.0050 / +0.0001 | +0.0068 / +0.0083 | -0.0024 / -0.0007 |
| LHC vs raw | +0.0002 / 0 | -0.0034 / 0 | +0.0039 / 0 |
| VBRD+LHC vs raw | -0.0012 / +0.0001 | -0.0026 / +0.0083 | +0.0038 / -0.0007 |
| Asymmetric both vs both | +0.0002 / 0 | -0.0012 / 0 | -0.0002 / 0 |
| Seasonal vs asymmetric both | +0.0342 / +0.0201 | +0.0448 / +0.0236 | +0.0124 / +0.0452 |
| Fourier vs seasonal | +0.0007 / +0.0046 | -0.0001 / -0.0020 | -0.0111 / -0.0001 |
| Phase vs seasonal | -0.0002 / +0.0054 | +0.0016 / -0.0001 | +0.0007 / -0.0096 |
| Full (FFT+phase) vs seasonal | +0.0005 / +0.0035 | +0.0016 / -0.0011 | -0.0105 / -0.0053 |

**Calendar/seasonality** is the strongest reproducible incremental feature group: all six family/cohort contrasts improve; all six nominal intervals exclude zero. Includes weekly/annual interactions and prior-year track/category position and share. Does not isolate which member of the calendar feature group produces the gain.

**VBRD**: original w(d)=1/(1+d^3) equals 1 for every current chart candidate. An as-of last-observation replay of stale candidates makes it estimable, but all 813 holdout winners are current or OTHER, never a stale candidate. No stale candidate picked by any model. The 30-day eligibility cap and inclusion of age are common, so this is the incremental effect of altering last-observed velocity, not the full original historical-pool suppression mechanism. Tree improvement on 2021 (+.00834, interval [.00026,.01632]); linear loss on uploaded data (-.00495, interval [-.01297,-.00018]); other estimates uncertain. Need explicit historical-pool ghost test for Brenda Lee effect.

**LHC**: H(v)=sign(v) * ln(1+abs(v)) * 50/ln(51), monotone, amplifies |v|<50, compresses |v|>50; not a hard clamp. Exact archived C=50. Linear NYC improvement 0.63% relative (absolute .00394; nominal [.00043,.00893]); upload +0.03%, 2021 -0.51%, intervals overlap zero for those two. Combined VBRD+LHC NYC linear also improved raw, but LHC alone slightly better. XGB raw, LHC and asym-LHC scores exactly tied in all three cohorts: monotone maps preserve histogram-tree ordering here. Earlier Astra ablations showed benefit in other feature/candidate configurations, including the 2024 holiday slice; new results show sensitivity, not a universal LHC benefit. Original Kanye mechanism specifically remains unreproduced.

**Wave features**: adding causal phase to seasonal XGB on uploaded data improved by .00541 (roughly 0.86%, nominal interval [.00016,.01107]), but not consistently elsewhere. Fourier linear on NYC worsened by .01113 (nominal interval [-.02477,-.00051]); other Fourier contrasts inconclusive. The complete wave model does not reliably improve on seasonal context. FFT magnitude/energy normalized for cross-domain count scale; phase uses archived trailing-observation shape and cohort phase; irregular observed gaps remain a modeling limitation. No physical wavefunction claim implied.

**Marius recency selection**: predeclared fixed exp(-validation age/10) ranking selected linear full without VBRD on both music cohorts and seasonal XGB on NYC. Test NLL .61299, .62742, .62435 respectively, modestly better than ordinary validation selection in all three. Exploratory, not the original same-day Marius simulation/tuning and not confirmatory.

2021 Christmas Dec 15–31 (17 days): previous year seasonal model does not reliably improve vs persistence in the selected linear family (1.10442 vs 1.00614). The 2021 XGB seasonal variant .89029 vs 1.00614, but not selected on validation. Linear LHC 1.12292 (raw 1.11153); VBRD 1.08566. Avoid generalizing from 17 dates.

## Repeated historical market replay
Applied the existing fixed, offline paper policy (assumed fees and one indicative contract; see original data audit) to the **same 146 previously matched Kalshi contracts on 24 dates**, 17 YES settlements, no new independent quotes. Selected music-upload XGB phase scored contract Brier .05864 vs market midpoint .02063; date-balanced Brier .10621 vs .03402. Hypothetical replay placed 10 one-contract trades, 2 wins, cost $3.63, net -$1.63. Previous season-only experiment -$1.22 (not a new independent market baseline); do not infer a trading edge. As before: candle closes don't establish depth or fills; automated unique-title mapping not manual verification of every artist/version; assumed fee coefficient and rounding; no real orders. Day-ahead chart availability is conservative, quotes often late during the target streaming day.

## Reproduction
From repository root after installing dependencies and reconstructing the two Spotify datasets from previous research archives:
```bash
python examples/evolution/acquire_nyc311.py
python -m astra.evolution data/user-archive/mongo-us-complete.csv data/evolution/music-upload --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12
python -m astra.evolution data/research/us-2017-2021-top100.csv data/evolution/music-2017-21 --cutoffs 2019-12-31 2020-06-30 2020-12-31 2021-12-31
python -m astra.evolution data/evolution/nyc311-ranked.csv data/evolution/nyc311 --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12 --max-rank 100
python examples/evolution/replay_market.py
python -m unittest discover -s tests -t . -q
```
Monthly source URLs and SHA-256 in `results/evolution/nyc311-provenance.json`; source counts can change as the city revises records. Test-daily results, candidate forecasts and cached aggregate source responses in separate research deliverable. All charts are retrospective, no future labels used in fit or calibration for test predictions. Refit same pipeline within each domain; no zero-shot transfer experiment. No prospective experiment, no novelty search. For a confirmatory next step, freeze context+calendar, add a challenger-specific probabilistic model, use prerelease/artist candidates and earlier verified price windows, and evaluate on fresh data never used for model choices.

