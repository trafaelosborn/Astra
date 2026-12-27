"""Forward holdout evaluation against persistence, including chart turnover."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import chart_fingerprint, normalize_chart
from .features import build_features
from .ranking import assign_ranks


def _require_training_history(raw, bundle):
    prefix = raw[raw["date"] <= pd.Timestamp(bundle.metadata["observed_through"])]
    if prefix.empty or chart_fingerprint(prefix) != bundle.metadata["training_data_sha256"]:
        raise ValueError(
            "Input must include the unchanged training history; append new days or retrain"
        )

    if "selection_data_sha256" in bundle.metadata:
        selection = raw[raw["date"] <= pd.Timestamp(bundle.metadata["selection_through"])]
        if chart_fingerprint(selection) != bundle.metadata["selection_data_sha256"]:
            raise ValueError("Input must include the unchanged configuration-selection history")


def score_day(today, tomorrow, predicted_ranks, top_k=5, method="hungarian"):
    if len(predicted_ranks) != len(today):
        raise ValueError("One predicted rank is required for each current track")
    assignment = assign_ranks(predicted_ranks, top_k, method, today["rank"].to_numpy())
    if tomorrow.empty:
        raise ValueError("Cannot score without a next-day chart")
    k = min(top_k, len(tomorrow))
    actual = tomorrow.set_index("track_id")["rank"].to_dict()
    actual_slots = tomorrow.set_index("rank")["track_id"].to_dict()
    predicted = {slot: today.iloc[index]["track_id"] for slot, index in assignment.items()}
    actual_top = {track for track, rank in actual.items() if rank <= k}
    predicted_top = {track for slot, track in predicted.items() if slot <= k}
    # An absent track's true rank is censored. N+1 is a boundary penalty, not its true rank.
    off_chart = int(tomorrow["rank"].max()) + 1
    errors = [abs(slot - actual.get(predicted.get(slot), off_chart)) for slot in range(1, k + 1)]
    exact = sum(predicted.get(slot) == actual_slots[slot] for slot in range(1, k + 1))
    aligned = np.array([actual.get(track, np.nan) for track in today["track_id"]], dtype=float)
    mask = np.isfinite(aligned)
    rho = np.nan
    ranks = np.asarray(predicted_ranks, dtype=float)
    if mask.sum() >= 3 and np.ptp(ranks[mask]) > 0 and np.ptp(aligned[mask]) > 0:
        rho = float(spearmanr(ranks[mask], aligned[mask]).statistic)
    return {
        "top1_hit": float(predicted.get(1) == actual_slots[1]),
        "rank2_hit": float(predicted.get(2) == actual_slots[2]) if k >= 2 else np.nan,
        "exact_at_k": exact / k,
        "overlap_at_k": len(predicted_top & actual_top) / k,
        "censored_mae_at_k": float(np.mean(errors)),
        "spearman_common": rho,
        "new_entries_at_k": len(actual_top - set(today["track_id"])),
        "predicted_exits_at_k": len(predicted_top - set(actual)),
        "effective_k": k,
    }


def predict_next_day(frame, bundle, top_k=5, as_of=None):
    raw = normalize_chart(frame)
    _require_training_history(raw, bundle)
    origin = raw["date"].max() if as_of is None else pd.Timestamp(as_of).normalize()
    if origin < bundle.available_through:
        raise ValueError("Prediction origin precedes data used to train/select this model")
    raw = raw[raw["date"] <= origin]
    if raw.empty or origin not in set(raw["date"]):
        raise ValueError("No observations on the requested prediction date")
    features = build_features(raw, bundle.config.features)
    today = features[features["date"] == origin].reset_index(drop=True)
    delta = bundle.predict_delta(today)
    predicted_ranks = today["rank"].to_numpy() + delta
    assignment = assign_ranks(
        predicted_ranks, top_k, bundle.config.model.assignment, today["rank"].to_numpy()
    )
    rows = []
    for slot, index in sorted(assignment.items()):
        row = today.iloc[index]
        rows.append(
            {
                "forecast_date": (origin + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                "rank": slot,
                "track_id": row["track_id"],
                "track_name": row["track_name"],
                "artist_names": row["artist_names"],
                "current_rank": int(row["rank"]),
                "predicted_delta": float(delta[index]),
                "raw_predicted_rank": float(predicted_ranks[index]),
            }
        )
    return pd.DataFrame(rows)


def backtest(frame, bundle, start, end=None, top_k=5):
    raw = normalize_chart(frame)
    _require_training_history(raw, bundle)
    start = pd.Timestamp(start).normalize()
    end = raw["date"].max() - pd.Timedelta(days=1) if end is None else pd.Timestamp(end).normalize()
    if start < bundle.available_through:
        raise ValueError("Backtest overlaps data used to train/select this model")
    if end < start:
        raise ValueError("Backtest end must be on or after its start")
    raw = raw[raw["date"] <= end + pd.Timedelta(days=1)]
    features = build_features(raw, bundle.config.features)
    days = {date: day.reset_index(drop=True) for date, day in features.groupby("date")}
    rows, skipped = [], []
    # Dates are forecast origins; every scored target is the following calendar day.
    for origin in pd.date_range(start, end):
        target = origin + pd.Timedelta(days=1)
        if origin not in days or target not in days:
            skipped.append(origin.strftime("%Y-%m-%d"))
            continue
        today, tomorrow = days[origin], days[target]
        persistence = today["rank"].to_numpy(dtype=float)
        model_ranks = persistence + bundle.predict_delta(today)
        row = {"date_t": origin.strftime("%Y-%m-%d"), "target_date": target.strftime("%Y-%m-%d")}
        for label, ranks, method in (
            ("model", model_ranks, bundle.config.model.assignment),
            ("persist", persistence, "hungarian"),
        ):
            row.update(
                {
                    f"{label}_{name}": value
                    for name, value in score_day(today, tomorrow, ranks, top_k, method).items()
                }
            )
        rows.append(row)
    if not rows:
        raise ValueError("No consecutive chart dates available in the evaluation interval")
    result = pd.DataFrame(rows)
    means = result.select_dtypes(include="number").mean()
    summary = {
        "protocol": "fixed_model_forward_holdout",
        "days_evaluated": len(result),
        "first_origin": result["date_t"].iloc[0],
        "last_origin": result["date_t"].iloc[-1],
        "top_k_requested": top_k,
        "skipped_origins": skipped,
        "model_available_through": bundle.available_through.strftime("%Y-%m-%d"),
        "evaluation_data_sha256": chart_fingerprint(raw),
        "metrics": {
            name: float(value) if np.isfinite(value) else None for name, value in means.items()
        },
    }
    return result, summary
