# Astra

Experimental next-day music-chart forecasting, by Taylor Osborn.

Astra explores whether recent chart movement and signal-derived stream features
can improve on a simple baseline: tomorrow's chart looks like today's. It combines
trailing Fourier and Hilbert features with XGBoost and an optional XGBoost/LSTM
ensemble, then assigns unique chart positions with the Hungarian algorithm.

This repository develops the August 2025 Astra prototype from the Cassandra
project into independently testable components. It includes chronological
evaluation, a runnable synthetic example, and explicit limitations. **The project
does not claim an established predictive advantage.** See [findings](docs/FINDINGS.md).

The [dataset archive](datasets/) includes the published evaluation input, the
MongoDB collection exports, and earlier Cassandra chart files.

## Run the example

Python 3.11–3.13 is the supported test range. No database or GPU is needed for
the default XGBoost workflow. From a checkout:

```sh
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .

astra validate --data examples/synthetic_chart.csv
astra train --data examples/synthetic_chart.csv --train-through 2025-01-31 --config examples/quick.json --output artifacts/demo
astra backtest --data examples/synthetic_chart.csv --model artifacts/demo --start 2025-01-31 --end 2025-02-28 --output outputs/demo-backtest.csv
astra predict --data examples/synthetic_chart.csv --model artifacts/demo --output outputs/demo-forecast.csv
```

The example contains **invented tracks and generated observations**. Its scores
test the workflow; they are not evidence of real-world accuracy. Regenerate it
with `python examples/generate_demo.py`. Model destinations must be new/empty;
choose a different directory for another training run.

`python -m astra` and `python Astra.py` expose the same commands. Run
`astra --help` or `astra backtest --help` for options.

## Research: calibrated probabilities and market replay

Astra 0.3 adds a separate research layer for next-day track leadership and
multi-day artist leadership contracts. It preserves the original model and
tests the exact logarithmic velocity and phase/Fourier features in predeclared
ablations against persistence, rank, linear momentum and seasonality. The
linear and XGBoost families are calibrated on a separate period, selected by
validation log loss, then evaluated on later test targets.

```sh
astra ablation --data examples/synthetic_chart.csv --market synthetic-demo --data-kind synthetic --train-through 2025-01-20 --calibration-through 2025-02-01 --validation-through 2025-02-12 --test-through 2025-03-01 --output outputs/ablation-demo
astra forecast-probabilities --data examples/synthetic_chart.csv --model outputs/ablation-demo/model --output outputs/probability-demo.csv
python examples/generate_paper_demo.py --output outputs/fake-quotes.csv
astra paper-trade --forecasts outputs/ablation-demo/test-forecasts.csv --quotes outputs/fake-quotes.csv --output outputs/paper-demo
```

The demo charts and quote generator are **invented**; their profit/loss metrics
are arithmetic checks, not demonstrated market returns. Read the
[research protocol and exploratory results](docs/RESEARCH_PROTOCOL.md) and
[contract mapping / offline replay requirements](docs/MARKET_REPLAY.md).
Real charts, timestamped historical market quotes, and reviewed settlement
rules are required before measuring any actual trading advantage. No order
execution or account credentials are supported.

## Benchmark before choosing a model

Astra 0.2 introduces seven predeclared candidates: persistence, two relative-stream
momentum rules, the original XGBoost pipeline, and three turnover-aware
market-feature XGBoost forecasts with different degrees of shrinkage toward
today's rank. The objective is minimum validation censored rank error; ties favor
the earlier candidate, with persistence first. Only the winner, the fixed legacy
XGBoost comparator, and persistence are evaluated on the later test interval.

```sh
astra benchmark --data examples/synthetic_chart.csv --train-through 2025-01-25 --validation-through 2025-02-10 --test-through 2025-03-01 --output outputs/benchmark-demo
astra predict --data examples/synthetic_chart.csv --model outputs/benchmark-demo/model --output outputs/benchmark-forecast.csv
```

The three cutoff dates are **target-date boundaries**. Forecast targets in the
test set are strictly after the validation cutoff. The model is not refitted on
validation/test outcomes. A run creates `benchmark.json` (candidate validation
scores, selected configuration, test metrics, and provenance), `test.csv`
(paired daily test scores), and `model/` (the selected forecast artifact).
Persistence and momentum do not require fitted weights, but their artifacts
still record the historical snapshot and selection cutoff. Do not choose a
configuration using its test score or repeatedly tune against the same test set.

The new market profile uses chart-relative stream shares, neighboring stream
gaps, current rank, observed tenure, streaks, calendar-day velocity, volatility
and weekday features. Departures are included in training with tomorrow's
observed chart depth plus one as a **censoring boundary**, not their exact rank.
The ordered assignment ranks candidates by forecast score, with current rank
breaking ties. Direct training using `--config examples/market.json` opts in to
this method; the default training config and v1 artifacts retain legacy behavior.

See [the benchmark demonstration](docs/BENCHMARK.md) for the observed synthetic
results and the next real-data experiment. The public demo is invented and
cannot establish real-world accuracy.

## Components

| Module | Responsibility |
| --- | --- |
| `data.py` | CSV validation, track identity, optional MongoDB import/export |
| `config.py` | Validated JSON configuration |
| `features.py` | Trailing signal features, observed peak/tenure, next-day labels |
| `models.py` | Bounded training, optional neural model, artifact persistence |
| `ranking.py` | Unique predicted rank assignment |
| `evaluation.py` | Predictions and forward evaluation against persistence |
| `tuning.py`, `benchmark.py` | Candidate retraining, validation selection and separate test |
| `reporting.py` | CSV and optional Word output |
| `probability.py` | Calibrated probabilistic forecasting, fixed signal ablations, test scores |
| `paper.py`, `kalshi.py` | Offline paper replay, public read-only candle archives |
| `cli.py`, `gui.py` | Command-line and optional desktop interfaces |

Importing these modules does not connect to a database, train a model, prompt for
input, or start a GUI. TensorFlow, MongoDB, Word, and Qt dependencies are optional.

## Supply your own chart data

Use one CSV with a `date` column, or a folder of daily CSVs with `YYYY-MM-DD` in
their filenames. Required columns:

```csv
date,track_name,artist_names,rank,streams
2025-01-01,Example track,Example artist,1,10000
```

Supply **one market and one chart type**, with complete contiguous ranks from 1
on each date. Ranks must be unique positive integers, and streams finite and
nonnegative. Exact duplicate rows are collapsed; conflicting observations are
rejected. Invalid/incomplete charts are not silently repaired or discarded.

Prefer a consistently populated `track_id` or `uri` column. Otherwise identity
uses both the track title and artist string. That fallback cannot resolve name
changes, aliases, different recordings with identical credits, or inconsistent
artist formatting. Keep identifiers consistent across training and prediction.
Prediction and backtest inputs must include the unchanged training history plus
any new dates. A saved fingerprint detects truncated or revised training data;
retrain if the underlying historical snapshot changes.

Imported `peak_rank` and `days_on_chart` columns are deliberately ignored: these
features are recomputed from the available history. A truncated dataset therefore
has **observed**, not lifetime, peak rank and tenure.

## Optional workflows

### XGBoost + LSTM

```sh
python -m pip install -e ".[neural]"
astra train --data examples/synthetic_chart.csv --train-through 2025-01-31 --config examples/ensemble.json --output artifacts/ensemble
```

This preserves the prototype's **single-timestep LSTM**: a recurrent layer over
one engineered feature vector, not a model fed a historical sequence. Its value
relative to simpler models remains an empirical question. CPU operation is
supported; GPU acceleration is not required or benchmarked here.

### Configuration search

```sh
astra tune --data examples/synthetic_chart.csv --train-through 2025-01-20 --validation-through 2025-01-31 --candidates examples/quick.json examples/ensemble.json --output artifacts/tuned
astra backtest --data examples/synthetic_chart.csv --model artifacts/tuned --start 2025-01-31 --output outputs/tuned-test.csv
```

The example search needs the neural extra. Every candidate rebuilds its features
and model. Selection minimizes validation censored rank error; validation scores
are not test scores. Saved selection metadata prevents later backtests from
reusing the selection period as an unseen test. Use a later test interval and
avoid repeatedly selecting configurations using its outcomes.

### MongoDB

```sh
python -m pip install -e ".[mongo]"
astra mongo-export --database music_database --collection songs --output data/charts.csv
astra mongo-import --data examples/synthetic_chart.csv --collection chart_observations
```

Export reads the original song/history schema or the new flat schema. Import
uses idempotent per-track/per-date upserts into a **separate flat collection**;
the original `songs` collection is protected from this import command. The
default URI is local; set `ASTRA_MONGO_URI` in the environment for another server.
Keep credentials in the environment. Git ignores working exports under `data/`
and generated model artifacts. The mongo-export command accepts `--since` and
`--until` to select an interval before chart validation, for example when older
history is incomplete.

### Reports and desktop interface

```sh
python -m pip install -e ".[reports,gui]"
astra predict --data examples/synthetic_chart.csv --model artifacts/demo --output outputs/forecast.docx
astra gui
```

The GUI runs CLI jobs in child processes and displays their output. The research
interface replaces the prototype's animated video background and speech startup.
Forecasts deliberately omit the old uncalibrated “confidence” percentages.

## Evaluation and limits

- A training cutoff bounds both feature history and **label dates**. Scalers fit
  only on training rows. No random time-series split is used.
- FFT/Hilbert features use trailing observations. A test verifies that appending
  future data cannot change earlier feature values.
- `--start` and `--end` are **forecast origins**, inclusive. Each target is the
  next calendar day. Missing dates are reported and never bridged by labels.
- Predictions consider every track on the current chart. Tomorrow's newcomers
  remain in the scoring denominator; tomorrow's departures are not removed from
  the candidate pool using hindsight.
- A departed track's exact rank is unknown. `censored_mae_at_k` uses tomorrow's
  chart depth plus one as an explicit boundary penalty. It is **not** exact
  out-of-chart rank error. Spearman correlation is separately labeled as applying
  only to tracks observed on both days.
- The legacy regression is trained on surviving consecutive-day pairs and clips
  target changes to ±10. The opt-in market regression includes censored exits
  and does not clip changes. Neither can nominate unseen new entries.
- Reported historical results are exploratory reanalysis, not a prospective
  experiment. Automated tests establish software behavior, not scientific validity.

See [methodology](docs/METHODOLOGY.md) for metric definitions and
[migration notes](docs/MIGRATION.md) for differences from the prototype.

## Development

```sh
python -m pip install -e ".[dev]"
python -m unittest discover -v
ruff check .
ruff format --check .
python -m build
```

The default suite skips its optional TensorFlow integration check. To include it,
install `[neural]` and set `ASTRA_TEST_NEURAL=1` (`$env:ASTRA_TEST_NEURAL='1'` in
PowerShell). GitHub Actions runs core tests on Windows/Linux and a separate neural
integration job. No test needs access to the author's database.

The refactoring, documentation, and tests in this release were developed with
AI coding assistance. Generated implementation is subject to the same tests and review as
other code; AI involvement is not evidence that a result is correct.
