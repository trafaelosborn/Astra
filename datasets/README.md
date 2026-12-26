# Astra dataset archive

## Published evaluation input

[Astra chart snapshot](astra/charts-2025-02-14-to-2025-08-12.csv) contains 36,000
observations across 180 daily charts of 200 positions each. It matches the
evaluation fingerprint in the [XGBoost run](../docs/results/real-xgb-run.json)
and the [ensemble run](../docs/results/real-ensemble-run.json). See
[Findings](../docs/FINDINGS.md) for the training and backtest commands.

## MongoDB collections

The files in [mongodb/](mongodb/) were exported from the local `music_database`
on December 26, 2026. Each line contains one document in canonical MongoDB
Extended JSON, including the original document ID.

| Collection | Documents | Contents |
| --- | ---: | --- |
| [songs](mongodb/music_database.songs.jsonl) | 4,429 | 252,181 dated observations on 1,261 dates from March 1, 2022 through August 12, 2025 |
| [hyperparameters](mongodb/music_database.hyperparameters.jsonl) | 1 | Legacy forecasting configuration |

The song documents contain track and artist names with nested date, rank, and
stream counts from [Spotify Charts](https://charts.spotify.com/). Some earlier
days have incomplete charts. Restrict training and evaluation to a validated
interval, such as the snapshot above.

## Earlier Cassandra files

| Archive | Original sources |
| --- | --- |
| [U.S. chart history](cassandra/us/charts-2024-03-01-to-2025-02-05.csv) | 64,797 rows stored as identical copies of `Data.csv` in `Versions/Cassandra 1.0` and `Versions/Alpha Branch` |
| [U.S. daily charts](cassandra/us/) | The February 5 file from `Versions/Alpha Branch` and the August 12 file from `MongoCharts` |
| [Global daily charts](cassandra/global/) | Five files from `International Edition/Global Charts` covering February 22–26, 2025 |
| [Tuning data](cassandra/tuning/) | Identical copies of `hyperparam_history.csv` from `Versions/April - August 2025` and `Versions/Morrigan V1`, plus the Marius configuration from `International Edition` |

Source files are preserved byte for byte. Each pair of identical legacy files
has a single archived copy. The [historical backtest](../docs/results/legacy-cassandra-backtest.csv)
is documented separately in the [migration notes](../docs/MIGRATION.md).
