"""Command-line composition of Astra's independently testable components."""

import argparse
import json
import sys
from pathlib import Path

from .benchmark import run_benchmark
from .config import Config
from .data import import_mongo, read_chart_csv, read_mongo
from .evaluation import backtest, predict_next_day
from .models import load_model, save_model, train_model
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
