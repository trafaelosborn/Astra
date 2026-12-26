# Astra 0.3 — Research protocol: leadership transitions and market forecasts

**Status:** implemented experimental protocol and synthetic engineering demonstration.
No real-money transactions or real-world forecasting/trading advantage have been
established. The original Astra regression remains the default. The new layer is
opt-in. The synthetic dataset has previously been inspected and used in development,
so it is **not** a blind scientific test.

## Research question

Do Astra's causal transforms of popularity momentum add incremental information
about changes in leadership beyond rank, relative stream level, ordinary momentum,
and seasonality? Does that information translate into better calibrated probabilities
for matching prediction-market contracts, and eventually positive simulated net returns
using contemporaneous executable-price proxies?

A possible manuscript title is *Leakage-Controlled Time-Frequency Features for
Forecasting Leadership Transitions in Music Streaming Charts*.

Related prior work includes studies of streaming virality and popularity
([Predicting Music Popularity on Streaming Platforms](https://compmus.ime.usp.br/sbcm/2019/papers/sbcm-2019-21.pdf)),
early chart trajectories and popularity patterns
([Predicting Music Popularity Patterns based on Musical Complexity and Early Stage Popularity](https://static.aminer.org/pdf/20170130/pdfs/mm/ti62dxge45sltqhcny7g8yhdfscj0uba.pdf)),
and relationships between music virality and success
([On the Causal Relationship Between Music Virality and Success](https://ieeexplore.ieee.org/document/11079973)).
The novelty of Astra's exact combination is not yet established. The analytic
signal is a classical time-frequency representation, not a quantum wavefunction.

## Fixed representations and ablations

The original rank change is negative when a track improves. Let v be the rank
change multiplied by 1.5 for an improvement or 0.7 for a decline. Astra's original
logarithmic momentum feature is

    H(v) = sign(v) * C * log(1 + abs(v)) / log(1 + C)

with C=50 by default. It compresses large movements, but it is **not a hard
bound**. C/log(1+C) is only a positive scaling factor; standardized linear
features, min-max normalization and exact decision-tree splits cannot identify
an independent effect of that factor. The meaningful current ablation is
logarithmic *shape* versus raw velocity, not tuning C for an apparent threshold.
A truly bounded transform or winsorization would be a separate, predeclared
extension. XGBoost's tree splits are generally invariant to monotonic transforms
(up to numerical/histogram effects), so the study includes a ridge conditional
linear model as well as a fixed XGBoost classifier.

| Variant | Inputs |
|---|---|
| persistence | Smoothed empirical leader/challenger/unseen frequencies; distribute challenger mass by inverse squared rank. For artist windows, empirical rates conditional on horizon and current leadership. |
| rank_only | Current rank, depth, incumbent and unseen indicators |
| linear_momentum | Rank, stream share/gaps, recent share changes, volatility, observed tenure/streak and raw asymmetric velocity |
| log_momentum | Identical to linear_momentum except original logarithmic velocity |
| seasonal_log | log_momentum plus weekday, annual phase, Christmas indicator and exact prior-calendar-year same-track chart features |
| phase_log | seasonal_log plus original cohort-modulated Hilbert phase feature |
| fourier_log | seasonal_log plus original trailing Fourier amplitude and energy |
| full_wave | seasonal_log plus both phase and Fourier features |
| full_wave_linear | full_wave with raw velocity in place of logarithmic velocity |
| legacy_eleven | Original eleven features plus explicit unseen flag |

All learned variants use the same family and fixed hyperparameters in each family.
The phase, weighted velocity, and spectral features come from the original
implementation, retaining its asymmetry, observation-count windows and trailing
Hilbert endpoint evaluation. Legacy FFT on raw streams, limited observation
windows and endpoint behavior may be sensitive to level, windowing and chart
absence. The modern market features break streaks at absent dates, but the
legacy signal block deliberately preserves its original irregular-observation
semantics. Follow-up sensitivity studies (detrending/relative share, fixed-length
contiguous segments and endpoint stability) should be declared before analysis.

The prior-year indicators are unavailable until the relevant history exists.
The January–March synthetic demo cannot evaluate an actual Christmas seasonal
effect. A real study should include multiple holiday cycles and report holiday
and nonholiday strata separately.

## Outcome and data

1. **Next-day track leader:** a categorical outcome over all current chart tracks
   plus an explicit OTHER category. A previously unseen track that wins tomorrow
   realizes OTHER. The probabilities sum to one for each origin. OTHER cannot be
   traded as a named track contract.
2. **Artist any-day leader:** a separate binary target per artist and requested
   remaining horizon (1–31 calendar days). A credited artist is positive if any
   of their songs is #1 on any day in the complete window. Multiple artists can
   win, so these probabilities need not sum to one. Explicit per-track primary
   and featured artist IDs are required. A current artist is represented by its
   best-ranked track plus the number of its current chart tracks. Artists absent
   from today's chart have no forecast; unrepresented winning artists are counted.
   The model learns the window directly rather than multiplying independent
   daily probabilities. It does not automatically model a future period that
   has not yet begun or a contract whose prior qualifying condition has occurred.

Use one exact, contiguous chart source, market and definition (e.g. Spotify Daily
Top Songs USA). Input data must contain immutable track IDs where possible, with
the CSV schema from README. Artist credit mapping must cover all input tracks.
No missing future chart date is bridged or labeled. Source availability times
must be separately preserved for market replay; a chart date is not a publication
timestamp. The analyst must confirm the entire chart depth rather than a partial
download that happens to have contiguous ranks.

## Protocol and measures

Choose the four target cutoffs and model/horizon set *before* inspecting outcomes:
training, temperature/Platt calibration, validation selection, and later test.

- Fit only complete windows ending by the training cutoff. Causal features use
  only chart observations at or before their origin.
- Calibrate only on complete windows starting after training. For track
  forecasts, per-origin softmax converts scores into categorical probabilities
  and calibration fits one temperature. For artists, logistic calibration fits
  a positive slope and intercept to independent binary window scores.
- Select one model by validation mean log loss; ties favor earlier candidates,
  beginning with the empirical persistence baseline. Freeze selection before
  computing any test metrics. Do not select another model on test outcomes.
- For each later test forecast, record proper log loss and Brier score, plus
  calibration bin counts and observed frequencies. Track forecasts report
  overall top-one accuracy and top-one accuracy/log loss conditional on leadership
  change, including unrepresented winners. Artist forecasts use binary scores
  averaged by origin/horizon and report unrepresented winning artist appearances.
  See [Gneiting & Raftery, 2007, Strictly Proper Scoring Rules](https://doi.org/10.1198/016214506000001437).
- Predeclared primary mechanistic contrasts for a future real-data experiment:
  linear full_wave vs seasonal_log (incremental signal contribution) and linear
  full_wave vs full_wave_linear (incremental logarithmic weighting). Report the
  other fixed contrasts, persistence, and the exact original feature-set
  comparator as secondary/descriptive. Consider a multi-comparison correction
  before making multiple confirmatory claims. Do not change the design after
  inspecting the real test period.
- Paired mean log-loss improvements are calculated by origin day, averaging
  horizons within day. Moving-block bootstrap descriptive 95% intervals use
  fixed block size max(7, largest horizon), 2,000 replicates, and are omitted
  below four contiguous blocks or when origin dates have gaps. These are not
  definitive significance tests, particularly with overlapping artist windows.
  Test a second predeclared period and prospective out-of-sample forecasts;
  rare leadership transitions, not candidate rows, determine effective sample
  size. Retain full scores and candidate-level probabilities.
- All forecasts, including OTHER, are stored with chart market, origin and
  exact target boundaries. The selected model records a fingerprint of its
  complete training/calibration/validation history (and artist mapping if
  used). Saved models refuse changed history or earlier origins.

## Reproduce the synthetic demonstrations

These are generated songs/observations, not a factual Spotify dataset.

```sh
astra ablation --data examples/synthetic_chart.csv --market synthetic-demo --data-kind synthetic --train-through 2025-01-20 --calibration-through 2025-02-01 --validation-through 2025-02-12 --test-through 2025-03-01 --output outputs/ablation-demo
astra forecast-probabilities --data examples/synthetic_chart.csv --model outputs/ablation-demo/model --output outputs/probability-demo.csv
astra ablation --data examples/synthetic_chart.csv --market synthetic-demo --data-kind synthetic --train-through 2025-01-20 --calibration-through 2025-02-01 --validation-through 2025-02-12 --test-through 2025-03-01 --scope artist_any_day --horizons 1 3 7 --credits examples/synthetic_credits.csv --output outputs/artist-demo
python examples/generate_paper_demo.py --output outputs/fake-quotes.csv
astra paper-trade --forecasts outputs/ablation-demo/test-forecasts.csv --quotes outputs/fake-quotes.csv --output outputs/paper-demo
```

### Exploratory synthetic results

Daily track: 19 training, 12 calibration, 11 validation, 17 test targets; six
test leadership changes. No actual Christmas season or real market prices.
The synthetic fixture was inspected during development; the legacy feature
comparator was added during engineering for completeness, not a confirmatory study.

| Model | Validation log loss | Test log loss | Test Brier | Correct on changed days |
|---|---:|---:|---:|---:|
| Persistence | 1.6416 | **1.0212** | **0.5259** | 0/6 |
| Linear rank/stream momentum | 1.3655 | 1.1317 | 0.6629 | 3/6 |
| Linear logarithmic momentum | 1.3466 | 1.1304 | 0.6651 | 3/6 |
| Linear seasonal log | 1.3471 | 1.0658 | 0.6520 | 3/6 |
| Linear full wave (raw velocity) | 1.3039 | 1.1994 | 0.7263 | 2/6 |
| Linear full wave (log velocity, selected) | **1.2942** | 1.1577 | 0.7090 | 2/6 |
| XGB full wave | 1.7300 | 1.3260 | 0.6639 | 2/6 |

In this small invented example the log transform within the full linear model
improves its later-test log loss relative to raw velocity (about 3.5%), but
the selected full wave loses to persistence in overall test log loss. Simple
linear momentum identifies three of six leader changes, compared with two
for the full wave and zero for persistence. XGB's paired logarithmic/raw
variants produce identical predictions on the fixture, as expected for a
monotonic feature transformation in a tree-based model. The example provides
no support for claiming the wave features are superior overall.

Artist windows (1, 3, 7 days): 49 training, 28 calibration, 25 validation and
43 overlapping test windows. XGB full wave is selected on validation (0.1544
log loss), and later test binary log loss is 0.1826 versus 0.3341 for the
persistence baseline. XGB momentum alone scores 0.1801, slightly better than
the full wave in this example. Do not treat overlapping windows as independent
or compare binary scores directly with categorical daily-track scores.

Invented order-book replay: the synthetic quote generator applies predetermined
rank-based prices without looking at future outcomes; settlement labels come from
the invented chart. Every model is run with a fixed $100 simulation balance, up
to $1 per market including fees, $10 open cost cap and 2 percentage point
minimum net edge. Selected daily full wave: 25 simulated trades, 5 wins,
$23.949 aggregate stake and +$46.051 artificial P&L. Persistence: 34 trades,
5 wins, $32.589 stake and +$37.411 artificial P&L. These profits are **purely
fictional** and test arithmetic, cash reservation, fees and matching, not
economics. The generator is not calibrated to actual order books.

Full records: [daily ablation](results/synthetic-probability-ablation.json),
[daily scores](results/synthetic-probability-test-scores.csv),
[artist ablation](results/synthetic-artist-ablation.json),
[paper replay](results/synthetic-paper-replay.json).

## Real-data gate

Run the original read-only MongoDB export or provide an independently sourced
chart archive with provenance. Choose cutoffs based on coverage, not forecast
outcomes. The original 2025 period has already been explored and cannot be
described as a pristine confirmatory test. A prospective later interval and
multiple chart cycles should precede a journal submission.
For the intended Kalshi comparison, also obtain matching historical quotes,
verified market rule mappings, publication timestamps, settlement outcomes
and fee schedules. See [MARKET_REPLAY.md](MARKET_REPLAY.md). No matching
exchange quote archive and underlying chart database were available in the
development environment. The public archive adapter was tested with a mock,
not a live API response.
