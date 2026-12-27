"""Small explicit candidate searches; every candidate rebuilds features and models."""

import pandas as pd

from .data import chart_fingerprint, normalize_chart
from .evaluation import backtest
from .models import train_model


def tune_configs(frame, candidates, train_through, validation_through, top_k=5):
    cutoff, validation_end = pd.Timestamp(train_through), pd.Timestamp(validation_through)
    if validation_end <= cutoff:
        raise ValueError("Validation must end after the training cutoff")
    if not candidates:
        raise ValueError("Supply at least one candidate configuration")
    raw = normalize_chart(frame)
    raw = raw[raw["date"] <= validation_end]
    if raw.empty or raw["date"].max() != validation_end:
        raise ValueError("Validation end must have a chart observation")
    history, best, best_error = [], None, float("inf")
    for index, config in enumerate(candidates):
        bundle = train_model(raw, cutoff, config)
        _, summary = backtest(raw, bundle, cutoff, validation_end - pd.Timedelta(days=1), top_k)
        error = summary["metrics"]["model_censored_mae_at_k"]
        history.append(
            {
                "candidate": index,
                "config": config.to_dict(),
                "validation_censored_mae_at_k": error,
                "days_evaluated": summary["days_evaluated"],
                "metrics": summary["metrics"],
                "skipped_origins": summary["skipped_origins"],
            }
        )
        if error < best_error:
            best, best_error = bundle, error
            best.metadata["selected_candidate"] = index
    # Selection uses validation outcomes: later testing must begin AFTER those labels.
    best.metadata["selection_through"] = validation_end.strftime("%Y-%m-%d")
    best.metadata["selection_metric"] = "validation_censored_mae_at_k"
    best.metadata["selection_data_sha256"] = chart_fingerprint(raw)
    return best, history
