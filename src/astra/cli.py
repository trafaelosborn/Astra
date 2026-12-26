"""Command-line composition of Astra's independently testable components."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .benchmark import run_benchmark
from .config import Config
from .data import import_mongo, read_chart_csv, read_mongo
from .evaluation import backtest, predict_next_day
from .kalshi import candle_quote_rows, fetch_candles
from .models import load_model, save_model, train_model
from .paper import run_paper_replay
from .probability import (
    SCOPES,
    forecast_probabilities,
    load_probability,
    run_ablation,
    save_probability,
)
from .reporting import write_predictions
from .tuning import tune_configs


def parser():
    root = argparse.ArgumentParser(
        description="Astra: experimental next-day music-chart forecasting"
    )
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("validate", "train", "predict", "backtest", "tune", "mongo-import"):
        command = commands.add_parser(name)
        command.add_argument("--data", required=True, help="CSV file or folder of dated daily CSVs")
        if name in {"train", "tune"}:
            command.add_argument(
                "--train-through", required=True, help="Last known date, YYYY-MM-DD"
            )
            command.add_argument("--output", required=True, help="New model artifact directory")
        if name == "train":
            command.add_argument("--config", help="JSON feature/model configuration")
        if name in {"predict", "backtest"}:
            command.add_argument("--model", required=True)
            command.add_argument("--output", required=True)
        if name in {"predict", "backtest", "tune"}:
            command.add_argument("--top-k", type=int, default=5)
        if name == "predict":
            command.add_argument("--as-of")
        if name == "backtest":
            command.add_argument(
                "--start", required=True, help="First forecast origin (target is next day)"
            )
            command.add_argument("--end", help="Last forecast origin, inclusive")
        if name == "tune":
            command.add_argument(
                "--validation-through", required=True, help="Last validation target date"
            )
            command.add_argument(
                "--candidates", nargs="+", required=True, help="Candidate JSON configurations"
            )
        if name == "mongo-import":
            command.add_argument("--database", default="music_database")
            command.add_argument("--collection", default="chart_observations")
    benchmark = commands.add_parser(
        "benchmark", help="Select on validation and test on later dates"
    )
    benchmark.add_argument("--data", required=True)
    benchmark.add_argument("--train-through", required=True)
    benchmark.add_argument("--validation-through", required=True)
    benchmark.add_argument("--test-through", required=True, help="Last test target date")
    benchmark.add_argument("--top-k", type=int, default=5)
    benchmark.add_argument("--output", required=True, help="New experiment directory")
    ablation = commands.add_parser(
        "ablation", help="Four-period calibrated winner-probability ablation"
    )
    ablation.add_argument("--data", required=True)
    ablation.add_argument("--market", required=True, help="Exact chart market identifier")
    ablation.add_argument(
        "--data-kind", choices=["observed", "synthetic", "unverified"], required=True
    )
    for cutoff in ("train-through", "calibration-through", "validation-through", "test-through"):
        ablation.add_argument("--" + cutoff, required=True)
    ablation.add_argument("--scope", choices=SCOPES, default="track_next_day")
    ablation.add_argument("--horizons", type=int, nargs="+", default=[1])
    ablation.add_argument("--credits", help="Explicit track_id,artist_id CSV for artist scope")
    ablation.add_argument("--hype-cap", type=float, default=50.0)
    ablation.add_argument(
        "--families", choices=["linear", "xgb"], nargs="+", default=["linear", "xgb"]
    )
    ablation.add_argument("--output", required=True)
    probability = commands.add_parser(
        "forecast-probabilities", help="Issue a calibrated forecast from a saved study"
    )
    probability.add_argument("--data", required=True)
    probability.add_argument("--model", required=True)
    probability.add_argument("--as-of")
    probability.add_argument("--credits")
    probability.add_argument("--output", required=True)
    paper = commands.add_parser(
        "paper-trade", help="Offline-only replay on verified historical market quotes"
    )
    paper.add_argument("--forecasts", required=True)
    paper.add_argument("--quotes", required=True)
    paper.add_argument("--initial-cash", type=float, default=100)
    paper.add_argument("--max-cost", type=float, default=1)
    paper.add_argument("--max-open-cost", type=float, default=10)
    paper.add_argument("--min-edge", type=float, default=0.02)
    paper.add_argument(
        "--allow-indicative",
        action="store_true",
        help="Allow one hypothetical contract on candle-close quotes without depth",
    )
    paper.add_argument("--output", required=True)
    candles = commands.add_parser(
        "kalshi-candles", help="Fetch public read-only market metadata and candle history"
    )
    candles.add_argument("--ticker", required=True)
    candles.add_argument("--start", required=True)
    candles.add_argument("--end", required=True)
    candles.add_argument("--period", type=int, choices=[1, 60, 1440], default=60)
    candles.add_argument("--live-dataset", action="store_true")
    candles.add_argument("--series")
    candles.add_argument("--output", required=True)
    export = commands.add_parser("mongo-export", help="Read MongoDB into a validated local CSV")
    export.add_argument("--database", default="music_database")
    export.add_argument("--collection", default="songs")
    export.add_argument("--output", required=True)
    export.add_argument("--since", help="First included observation date")
    export.add_argument("--until", help="Last included observation date")
    commands.add_parser("gui", help="Launch the optional desktop command runner")
    return root


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _new_directory(path):
    output = Path(path)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Experiment destination must be new or empty")
    return output


def _read_credits(path):
    return pd.read_csv(path, dtype=str) if path else None


def run(args):
    if args.command == "gui":
        from .gui import main

        return main()
    if args.command == "mongo-export":
        frame = read_mongo(args.database, args.collection, args.since, args.until)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.output, index=False, date_format="%Y-%m-%d")
        print(f"Exported {len(frame)} observations")
        return 0
    if args.command == "kalshi-candles":
        output = _new_directory(args.output)
        archive = fetch_candles(
            args.ticker, args.start, args.end, args.period, not args.live_dataset, args.series
        )
        _write_json(output / "archive.json", archive)
        candle_quote_rows(archive).to_csv(output / "candles.csv", index=False)
        print(
            f"Saved {len(archive['candlesticks'])} candles; contract mapping and publication times must be reviewed before replay"
        )
        return 0
    if args.command == "paper-trade":
        output = _new_directory(args.output)
        forecasts = pd.read_csv(args.forecasts, dtype={"candidate_id": str})
        quotes = pd.read_csv(args.quotes, dtype={"candidate_id": str, "ticker": str})
        ledger, report = run_paper_replay(
            forecasts,
            quotes,
            args.initial_cash,
            args.max_cost,
            args.max_open_cost,
            args.min_edge,
            args.allow_indicative,
        )
        _write_json(output / "paper.json", report)
        ledger.to_csv(output / "ledger.csv", index=False)
        print(json.dumps(report, indent=2))
        return 0
    frame = read_chart_csv(args.data)
    if args.command == "validate":
        print(
            json.dumps(
                {
                    "observations": len(frame),
                    "tracks": frame["track_id"].nunique(),
                    "days": frame["date"].nunique(),
                    "first_date": str(frame["date"].min().date()),
                    "last_date": str(frame["date"].max().date()),
                },
                indent=2,
            )
        )
    elif args.command == "train":
        model = train_model(frame, args.train_through, Config.load(args.config))
        save_model(model, args.output)
        print(json.dumps(model.metadata, indent=2))
    elif args.command == "predict":
        predictions = predict_next_day(frame, load_model(args.model), args.top_k, args.as_of)
        write_predictions(predictions, args.output)
        print(predictions.to_string(index=False))
    elif args.command == "backtest":
        results, summary = backtest(frame, load_model(args.model), args.start, args.end, args.top_k)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output, index=False)
        _write_json(output.with_suffix(".summary.json"), summary)
        print(json.dumps(summary, indent=2))
    elif args.command == "ablation":
        output = _new_directory(args.output)
        best, forecasts, scores, report = run_ablation(
            frame,
            args.market,
            args.train_through,
            args.calibration_through,
            args.validation_through,
            args.test_through,
            args.scope,
            tuple(args.horizons),
            _read_credits(args.credits),
            args.hype_cap,
            tuple(args.families),
            args.data_kind,
        )
        save_probability(best, output / "model")
        forecasts.to_csv(output / "test-forecasts.csv", index=False)
        scores.to_csv(output / "test-scores.csv", index=False)
        _write_json(output / "ablation.json", report)
        print(
            json.dumps(
                {
                    "selected": report["selected"],
                    "segments": report["segments"],
                    "test": [
                        {
                            "model": c["model"],
                            "log_loss": c["test"]["log_loss"],
                            "brier": c["test"]["brier"],
                        }
                        for c in report["candidates"]
                    ],
                },
                indent=2,
            )
        )
    elif args.command == "forecast-probabilities":
        model = load_probability(args.model)
        forecasts = forecast_probabilities(frame, model, args.as_of, _read_credits(args.credits))
        output = Path(args.output)
        if output.exists():
            raise FileExistsError("Forecast destination already exists")
        output.parent.mkdir(parents=True, exist_ok=True)
        forecasts.to_csv(output, index=False)
        print(f"Saved {len(forecasts)} probabilities")
    elif args.command == "benchmark":
        output = Path(args.output)
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError("Benchmark destination must be new or empty")
        best, results, report = run_benchmark(
            frame, args.train_through, args.validation_through, args.test_through, args.top_k
        )
        save_model(best, output / "model")
        results.to_csv(output / "test.csv", index=False)
        _write_json(output / "benchmark.json", report)
        print(json.dumps(report, indent=2))
    elif args.command == "tune":
        best, history = tune_configs(
            frame,
            [Config.load(path) for path in args.candidates],
            args.train_through,
            args.validation_through,
            args.top_k,
        )
        save_model(best, args.output)
        _write_json(Path(args.output) / "tuning.json", history)
        print(json.dumps(history, indent=2))
    elif args.command == "mongo-import":
        print(json.dumps(import_mongo(frame, args.database, args.collection)))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return run(args)
    except ImportError as error:
        print(
            f"Missing optional dependency: {error.name}. See README installation extras.",
            file=sys.stderr,
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(f"Astra: {error}", file=sys.stderr)
    return 2
