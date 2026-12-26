# Astra 0.2 benchmark demonstration

This is an engineering smoke experiment using the repository's **generated,
invented chart**, not a real music-chart accuracy claim. The fixed dates in
the README command partition the 60-day example into training through January
25, 2025; 16 validation targets (January 26–February 10); and 19 test targets
(February 11–March 1). All scheduled origins were scored. The candidate set was
specified in code before this demonstration. Do not use the test interval to
tune configurations.

## Validation: predeclared selection criterion

Lower censored mean absolute assigned-rank error at K=5 is better.

| Candidate | Validation MAE |
| --- | ---: |
| Persistence | 0.8125 |
| Stream momentum | 0.6750 |
| Half stream momentum | 0.6875 |
| Legacy XGBoost | 0.7500 |
| Market XGBoost | **0.6250** |
| Half-strength market XGBoost | 0.8000 |
| Quarter-strength market XGBoost | 0.8125 |

The full-strength market XGBoost candidate was selected solely on validation.
Its training prefix has no departures; the explicit exit-label behavior is
covered by separate unit tests, not demonstrated by this particular fit.

## Later test: selected model versus benchmarks

| Metric | Persistence | Legacy XGBoost | Selected market XGBoost |
| --- | ---: | ---: | ---: |
| Winner correct | 63.16% | 68.42% | 63.16% |
| Exact top-5 positions | 42.11% | 44.21% | 41.05% |
| Top-5 overlap | 93.68% | 93.68% | 94.74% |
| Censored MAE at 5 | **0.7789** | 0.8000 | 0.8000 |
| Spearman (common tracks) | 0.9488 | 0.9430 | 0.9547 |

The chosen market candidate tied the legacy model on the selection metric
in the later test and trailed persistence by approximately 0.0211 positions.
It improved the top-five membership overlap relative to both comparators,
but not exact positions. A validation winner need not be a test winner.
These results do not justify replacing the existing default model.

The [run record](results/synthetic-benchmark.json) and
[paired daily scores](results/synthetic-benchmark-test.csv) contain the complete
validation candidate configurations, data fingerprints, training metadata and
test results. Versions in the run record reflect this execution environment.
Small differences across builds are possible.

## Next real-data experiment

Use a complete, consistent market chart, ideally with a later period that
was not involved in the original prototype or September 2026 analysis.
Export a read-only snapshot from the author's MongoDB and choose cutoff dates
based on coverage before viewing outcomes:

```sh
astra mongo-export --output data/local-charts.csv
astra validate --data data/local-charts.csv
astra benchmark --data data/local-charts.csv --train-through YYYY-MM-DD --validation-through YYYY-MM-DD --test-through YYYY-MM-DD --output outputs/real-benchmark
```

The original historical collection may have incomplete older dates; if so,
use the export command's explicit `--since` and `--until` bounds rather than
silently removing incomplete days. Keep a record of the chosen bounds.
The previously analyzed July–August 2025 interval is exploratory, not a fresh
blind test. Never use a later-test result to select another candidate and then
describe that same test as untouched.

Astra still considers only today's chart membership. New releases and
re-entries are scored as potential misses, but the engine cannot nominate
them without an explicit wider candidate universe. Future experiments should
address that limitation, test more independent periods, and maintain a
prospective forecast log.
