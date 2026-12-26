"""Astra's original waveform features, made causal at every observation."""

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from .config import FeatureConfig
from .data import normalize_chart

FEATURE_COLUMNS = [
    "rank_moving_avg",
    "peak_rank",
    "days_on_chart",
    "streams",
    "weighted_velocity",
    "days_since_start",
    "play_delta_weight",
    "rank_change_ratio",
    "stream_delta",
    "dominant_freq_amplitude",
    "wave_energy",
]


MARKET_FEATURE_COLUMNS = [
    "rank",
    "chart_depth",
    "rank_fraction",
    "log_streams",
    "log_share",
    "log_gap_above",
    "log_gap_below",
    "log_gap_leader",
    "observed_tenure",
    "observed_peak",
    "streak",
    "rank_delta_1",
    "rank_delta_3",
    "share_delta_1",
    "share_delta_3",
    "share_volatility_7",
    "weekday_sin",
    "weekday_cos",
]


def feature_columns(config):
    return MARKET_FEATURE_COLUMNS if config.profile == "market" else FEATURE_COLUMNS


def _market_features(df):
    """Daily market-relative signals and trailing consecutive-chart history."""
    df = df.copy()
    df["chart_depth"] = df.groupby("date")["rank"].transform("max")
    df["rank_fraction"] = df["rank"] / df["chart_depth"]
    df["log_streams"] = np.log1p(df["streams"].astype(float))
    # Use log-sum-exp for robustness and smooth zero streams with a pseudocount.
    daily_max = df.groupby("date")["log_streams"].transform("max")
    df["scaled_streams"] = np.exp(df["log_streams"] - daily_max)
    log_total = daily_max + np.log(df.groupby("date")["scaled_streams"].transform("sum"))
    df["log_share"] = df["log_streams"] - log_total
    market = df.sort_values(["date", "rank"])
    g = market.groupby("date")["log_streams"]
    df["log_gap_above"] = (g.shift(1) - market["log_streams"]).fillna(0)
    df["log_gap_below"] = (market["log_streams"] - g.shift(-1)).fillna(0)
    df["log_gap_leader"] = g.transform("first") - market["log_streams"]
    by_track = df.groupby("track_id", sort=False)
    df["observed_tenure"] = by_track.cumcount() + 1
    df["observed_peak"] = by_track["rank"].cummin()
    # A missing observation breaks a streak; do not bridge dates or exits.
    run = by_track["date"].diff().ne(pd.Timedelta(days=1)).cumsum()
    streak = df.groupby(run, sort=False)
    df["streak"] = streak.cumcount() + 1
    for col, label in (("rank", "rank"), ("log_share", "share")):
        df[f"{label}_delta_1"] = streak[col].diff().fillna(0)
        # Average per-day change over up to three calendar days of current streak.
        lagged = streak[col].shift(3)
        first = streak[col].transform("first")
        df[f"{label}_delta_3"] = (df[col] - lagged.fillna(first)) / (df["streak"] - 1).clip(1, 3)
    df["share_volatility_7"] = streak["log_share"].transform(
        lambda series: series.rolling(7, min_periods=1).std(ddof=0)
    )
    angle = 2 * np.pi * df["date"].dt.dayofweek / 7
    df["weekday_sin"], df["weekday_cos"] = np.sin(angle), np.cos(angle)
    return df.drop(columns="scaled_streams")


def trailing_hilbert(values, window):
    real, imag = np.zeros(len(values)), np.zeros(len(values))
    for i in range(len(values)):
        history = values[max(0, i - window + 1) : i + 1]
        if len(history) >= 3:
            sample = hilbert(history)[-1]
            real[i], imag[i] = sample.real, sample.imag
    return real, imag


def trailing_fft(values, config):
    amplitudes, energies = np.zeros(len(values)), np.zeros(len(values))
    for i in range(len(values)):
        history = np.asarray(
            values[max(0, i - config.fft_window_size + 1) : i + 1], dtype=float
        ).copy()
        if len(history) < 2:
            continue
        if config.fft_window == "hann":
            history *= np.hanning(len(history))
        spectrum = np.abs(np.fft.fft(history)[1:]) * config.fft_scaling_factor
        amplitudes[i], energies[i] = spectrum.max(), np.square(spectrum).sum()
    return amplitudes, energies


def build_features(frame, config=None):
    config = config or FeatureConfig()
    df = normalize_chart(frame)
    if config.profile == "market":
        result = _market_features(df)
        if not np.isfinite(result[MARKET_FEATURE_COLUMNS].to_numpy(dtype=float)).all():
            raise ValueError("Feature calculation produced nonfinite values")
        return result
    groups = []
    for _, group in df.groupby("track_id", sort=True):
        group = group.copy()
        rank = group["rank"]
        previous = rank.shift(1)
        group["days_since_start"] = (group["date"] - group["date"].iloc[0]).dt.days
        group["days_on_chart"] = np.arange(1, len(group) + 1)
        group["peak_rank"] = rank.cummin()
        group["rank_change_ratio"] = ((previous - rank) / (previous + 1e-6)).fillna(0)
        group["stream_delta"] = group["streams"].diff().fillna(0)
        group["analytic_real"], group["analytic_imag"] = trailing_hilbert(
            group["stream_delta"].to_numpy(dtype=float), config.hilbert_window
        )
        velocity = (rank - previous).fillna(0).to_numpy()
        velocity = np.where(velocity < 0, velocity * 1.5, velocity * 0.7)
        group["weighted_velocity"] = (
            np.sign(velocity)
            * np.log1p(np.abs(velocity))
            * config.hype_cap
            / np.log1p(config.hype_cap)
        )
        group["rank_moving_avg"] = rank.rolling(config.rolling_window, min_periods=1).mean()
        group["dominant_freq_amplitude"], group["wave_energy"] = trailing_fft(
            group["streams"].to_numpy(dtype=float), config
        )
        groups.append(group)
    df = pd.concat(groups, ignore_index=True)
    phase = ((np.arctan2(df["analytic_imag"], df["analytic_real"]) + np.pi) / (2 * np.pi)) % 1
    cohort = df.groupby("date")[["analytic_real", "analytic_imag"]].mean()
    cohort_phase = (np.angle(cohort["analytic_real"] + 1j * cohort["analytic_imag"]) + np.pi) / (
        2 * np.pi
    )
    inter_phase = (phase - df["date"].map(pd.Series(cohort_phase, index=cohort.index))) % 1
    shape = np.select(
        [phase < 0.25, phase < 0.5, phase < 0.75],
        [
            np.sin(2 * np.pi * phase),
            2 * (phase - np.floor(phase + 0.5)),
            2 * (0.5 - np.abs(phase - 0.5)),
        ],
        default=np.log1p(phase * 9) / np.log(10),
    )
    df["play_delta_weight"] = shape * 0.5 * (1 + np.cos(2 * np.pi * inter_phase))
    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Feature calculation produced nonfinite values")
    return df


def next_day_targets(features):
    """Labels only for consecutive calendar days; never bridge a chart absence."""
    df = features.sort_values(["track_id", "date"]).copy()
    grouped = df.groupby("track_id")
    df["target_date"] = grouped["date"].shift(-1)
    df["next_rank"] = grouped["rank"].shift(-1)
    df = df[df["target_date"] == df["date"] + pd.Timedelta(days=1)].copy()
    df["delta_rank"] = (df["next_rank"] - df["rank"]).clip(-10, 10)
    return df


def censored_next_day_targets(features):
    """Label all current tracks when tomorrow is observed, censoring departures at N+1."""
    df = features.copy()
    df["target_date"] = df["date"] + pd.Timedelta(days=1)
    depth = df.groupby("date")["rank"].max()
    df["target_depth"] = df["target_date"].map(depth)
    df = df[df["target_depth"].notna()].copy()
    future = features[["track_id", "date", "rank"]].rename(
        columns={"date": "target_date", "rank": "next_rank"}
    )
    df = df.merge(future, on=["track_id", "target_date"], how="left", validate="one_to_one")
    df["departed"] = df["next_rank"].isna()
    df["next_rank"] = df["next_rank"].fillna(df["target_depth"] + 1)
    df["delta_rank"] = df["next_rank"] - df["rank"]
    return df
