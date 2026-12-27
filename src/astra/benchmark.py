"""Predeclared candidate selection followed by a strictly later fixed-model test."""

from dataclasses import replace

import pandas as pd

from .config import Config, FeatureConfig, ModelConfig
from .data import chart_fingerprint, normalize_chart
from .evaluation import backtest
from .models import train_model
from .tuning import tune_configs


def benchmark_candidates():
    """Simple strategies come first, so exact validation ties favor simpler forecasts."""
    market = FeatureConfig(profile="market")
    modern = ModelConfig(target="censored", assignment="ordered", max_depth=3)
    return [
        ("persistence", Config(market, replace(modern, mode="persistence"))),
        ("stream_momentum", Config(market, replace(modern, mode="momentum"))),
        (
            "stream_momentum_half",
            Config(market, replace(modern, mode="momentum", prediction_weight=0.5)),
        ),
        ("legacy_xgb", Config()),
        ("market_xgb", Config(market, modern)),
        ("market_xgb_half", Config(market, replace(modern, prediction_weight=0.5))),
        ("market_xgb_quarter", Config(market, replace(modern, prediction_weight=0.25))),
    ]


def run_benchmark(frame, train_through, validation_through, test_through, top_k=5):
    """Evaluate candidates on validation only; publish a separate untouched test score."""
    train, validation, test = map(
        lambda value: pd.Timestamp(value).normalize(),
        (train_through, validation_through, test_through),
    )
    if not train < validation < test:
        raise ValueError("Require train-through < validation-through < test-through")
    raw = normalize_chart(frame)
    available = set(raw["date"])
    if not {train, validation, test}.issubset(available):
        raise ValueError("All three benchmark cutoff dates must have chart observations")
    raw = raw[raw["date"] <= test]
    validation_data = raw[raw["date"] <= validation]
    candidates = benchmark_candidates()
    best, history = tune_configs(
        validation_data, [config for _, config in candidates], train, validation, top_k
    )
    for item, (name, _) in zip(history, candidates):
        item["name"] = name
    winner = candidates[best.metadata["selected_candidate"]][0]
    # Test origins begin at the final validation target; test targets are strictly later.
    results, test_summary = backtest(raw, best, validation, test - pd.Timedelta(days=1), top_k)
    legacy = train_model(validation_data, train, Config())
    legacy_results, legacy_summary = backtest(
        raw, legacy, validation, test - pd.Timedelta(days=1), top_k
    )
    legacy_metrics = [name for name in legacy_results.columns if name.startswith("model_")]
    results = results.merge(
        legacy_results[["date_t", *legacy_metrics]].rename(
            columns={name: name.replace("model_", "legacy_", 1) for name in legacy_metrics}
        ),
        on="date_t",
        validate="one_to_one",
    )
    report = {
        "protocol": "predeclared_validation_selection_then_fixed_model_test",
        "selection_metric": "validation_censored_mae_at_k",
        "tie_break": "candidate order; persistence first",
        "train_through": train.strftime("%Y-%m-%d"),
        "validation_through": validation.strftime("%Y-%m-%d"),
        "test_through": test.strftime("%Y-%m-%d"),
        "selected_candidate": winner,
        "selected_model_metadata": best.metadata,
        "validation_candidates": history,
        "test": test_summary,
        "legacy_test_metrics": {
            key.replace("model_", "legacy_", 1): value
            for key, value in legacy_summary["metrics"].items()
            if key.startswith("model_")
        },
        "test_mae_improvement_vs_persistence": (
            test_summary["metrics"]["persist_censored_mae_at_k"]
            - test_summary["metrics"]["model_censored_mae_at_k"]
        ),
        "test_mae_improvement_vs_legacy": (
            legacy_summary["metrics"]["model_censored_mae_at_k"]
            - test_summary["metrics"]["model_censored_mae_at_k"]
        ),
        "data_sha256": chart_fingerprint(raw),
    }
    return best, results, report
