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
