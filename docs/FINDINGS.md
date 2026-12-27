# Findings from the refactored Astra pipeline

> Historical September 2026 results for the original forecasting pipeline.
> See the separate [0.2 synthetic benchmark](BENCHMARK.md) for the newer
> validation-selection workflow; it is not a real-data reanalysis.

## Current result

The full ensemble produced **mixed results** on the selected chronological
evaluation period. It improved top-five overlap and average assigned-rank error,
while persistence was better at predicting exact positions, including the winner.
The XGBoost-only configuration trailed persistence on the top-five metrics.

These are descriptive results from one historical interval. They do not establish
an overall forecasting advantage, statistical significance, or generalization.

| Metric | Persistence | XGBoost | XGBoost + LSTM |
| --- | ---: | ---: | ---: |
| Top-1 correct | 83.87% | 64.52% | 70.97% |
| Rank-2 correct | 67.74% | 48.39% | 58.06% |
| Exact positions in top 5 | 60.65% | 41.94% | 53.55% |
| Top-5 overlap | 82.58% | 76.77% | 86.45% |
| Censored MAE at 5 (lower is better) | 1.0581 | 1.4710 | 0.9871 |
| Spearman, surviving tracks only | 0.9622 | 0.9645 | 0.9641 |

The distinction matters: selecting approximately the right group of tracks does
not imply placing them in the right order. No single favorable metric substitutes
for the full comparison.

## Protocol and provenance

Run date: September 22, 2026.

- Input: 36,000 observations, 200 chart positions per day, February 14-August 12,
  2025, exported read-only from the author's existing local historical collection.
- All 180 selected daily charts were complete; none were removed from this
  interval. Some earlier history was incomplete and is outside this snapshot.
- Training observations and labels ended July 12, 2025. Training contained
  27,536 surviving consecutive-day pairs.
- Evaluation origins: July 12-August 11, 2025, inclusive; targets: July 13-August
  12. All 31 scheduled origins were scored.
- Two fixed configurations: package defaults in XGBoost mode, then those same
  defaults with the original XGBoost/LSTM ensemble enabled. No parameter search
  was performed on this interval. The ensemble was run after the XGBoost result
  was inspected; this is exploratory comparison, not a preregistered experiment.
- The historical period overlaps data available to the original research
  prototype. It is held out from these new fits, not demonstrably untouched by
  the project's earlier research decisions.
- Models remain frozen throughout their evaluation. Both use the same input
  snapshot, cutoff, candidate universe, assignment rule, and persistence baseline.

Ten actual top-five track appearances were new relative to the preceding day's
candidate set. These remain in the scoring denominators. No predicted top-five
track left the observed chart during this particular interval.

Full configuration, package versions, data hashes, cutoffs, and summaries:
[XGBoost run](results/real-xgb-run.json) and
[ensemble run](results/real-ensemble-run.json).
Daily metrics: [XGBoost](results/real-xgb-backtest.csv) and
[ensemble](results/real-ensemble-backtest.csv).

The local ensemble run used the already-installed TensorFlow 2.20.0rc0. The
manifest records that prerelease dependency explicitly. Cross-platform/framework
runs may differ; the smoke tests do not assert identical trained weights.

## Repeat the calculation

The [archived chart snapshot](../datasets/astra/charts-2025-02-14-to-2025-08-12.csv)
is the original 36,000-row evaluation input. Install the neural extra for the
ensemble run. The public synthetic example provides a smaller software check.
Saved demo outputs include the [forecast](results/synthetic-demo-forecast.csv),
[daily backtest metrics](results/synthetic-demo-backtest.csv), and
[backtest summary](results/synthetic-demo-backtest.summary.json).

~~~sh
astra train --data datasets/astra/charts-2025-02-14-to-2025-08-12.csv --train-through 2025-07-12 --output artifacts/real-xgb-2025-07-12
astra backtest --data datasets/astra/charts-2025-02-14-to-2025-08-12.csv --model artifacts/real-xgb-2025-07-12 --start 2025-07-12 --end 2025-08-11 --output outputs/real-xgb-backtest.csv

astra train --data datasets/astra/charts-2025-02-14-to-2025-08-12.csv --train-through 2025-07-12 --config examples/research-ensemble.json --output artifacts/real-ensemble-2025-07-12
astra backtest --data datasets/astra/charts-2025-02-14-to-2025-08-12.csv --model artifacts/real-ensemble-2025-07-12 --start 2025-07-12 --end 2025-08-11 --output outputs/real-ensemble-backtest.csv
~~~

The run metadata records the snapshot fingerprint and package versions for
checking a replication.

## What was tested

The automated suite covers validation, stable track identity, causal feature
invariance, day gaps, training-only scaling, training/selection cutoff enforcement,
configuration rebuilding, newcomer/exit scoring, serialization, import safety,
and a complete CLI workflow. Its optional neural integration test trains and
roundtrips a single-layer LSTM; the historical ensemble run exercises the
two-layer path.

Local checks also exercised Word export and an offscreen GUI startup/shutdown.
These do not constitute a comprehensive interactive GUI review or a live MongoDB
write test. The author's database was read, not modified.

Tests establish the behavior asserted in the suite. They do not independently
validate the scientific usefulness of the feature design.

## Useful next experiments

- Compare rank/stream-only features with the full signal feature set.
- Compare the Hungarian assignment with direct ordering of predicted ranks.
- Test several predeclared later periods or maintain a prospective forecast log.
- Add entry/exit modeling and a candidate universe beyond today's chart.
- Compare the single-timestep LSTM with simpler tabular regressors and a genuine
  historical-sequence model.
- Quantify uncertainty using methods that account for dependence between days.

These are future experiments, not completed results.
