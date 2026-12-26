# From the Cassandra prototype to Astra components

Source: the author's `Cassandra/Astra.py`, last modified August 12, 2025.
Source SHA-256: `ee0593b9ffe4bac152203a6a2b53d3911225987e82a380e37a4dfe053a2456b4`.

The original directory, model files, chart files, and reports remain intact.
This repository is a new implementation organized around the prototype's research
workflow; it is **not numerically equivalent** to the historical script.

| Prototype behavior | Current behavior |
| --- | --- |
| Menu and text-to-speech execute during import | Explicit CLI entry points; imports have no application side effects |
| Mandatory GPU/CuPy, TensorFlow, MongoDB and display dependencies | CPU core with optional neural, database, report and GUI extras |
| Identity groups on track title | Stable identifier when available; otherwise title plus artists |
| Whole-history FFT copied to each date | FFT recomputed on each trailing window |
| Stored peak/tenure can describe later history or default to zero | Peak and tenure recomputed from observed prefix |
| Next observed row used as “next day” | Calendar-day adjacency required |
| Scalers fit globally, then rows randomly split | Raw history and labels cut before fitting |
| One-layer LSTM retains a sequence dimension at output | Last recurrent layer always returns one feature vector |
| Tuning changes many parameters without rebuilding corresponding features/models | Every candidate rebuilds and retrains, then receives separate validation |
| Model trained through unknown dates used on historical lookback | Artifact cutoffs enforced against evaluation/selection overlap |
| Tomorrow's surviving tracks selected before prediction | Today's full candidates evaluated against tomorrow's full chart |
| Missing-track fallback can contribute zero error | Explicit off-chart boundary penalty, named as censored error |
| Gaussian display weights labeled confidence | No calibrated probability claim |
| Pickle artifacts and fixed local filenames | New-directory artifacts using native model formats plus JSON metadata |
| Animated GUI and speech startup | Optional responsive Qt command runner |

Retrain with the new pipeline. The prototype weights were fitted against
different features and preprocessing. The [archived Cassandra backtest](results/legacy-cassandra-backtest.csv)
contains daily aggregate metrics from May 2 through August 10, 2025, under the
prototype protocol. Use the runs in [Findings](FINDINGS.md) to compare the
refactored models.

The [archived Cassandra hyperparameters](results/legacy-cassandra-hyperparameters.json)
preserve the numeric settings in the legacy `music_database.hyperparameters`
document. The refactored pipeline uses the configuration format in `examples/`.

MongoDB exports are read-only. Imports target the new flat observation schema,
not the original song/history records. No database migration is required for
CSV-based use.
