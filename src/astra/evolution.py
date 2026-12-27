"""Reconstruct archived Astra's nonlinear features in a causal comparative study."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from xgboost import XGBClassifier

from .data import normalize_chart
from .probability import OTHER, signal_features

CONTEXT = [
    "is_other",
    "is_leader",
    "is_current",
    "log_rank",
    "rank_fraction",
    "depth",
    "log_age",
    "log_share",
    "log_gap_leader",
    "log_gap_above",
    "log_gap_below",
    "share_delta_1",
    "share_delta_3",
    "share_volatility_7",
    "log_tenure",
    "log_streak",
]
SEASON = [
    "weekday_sin",
    "weekday_cos",
    "year_sin",
    "year_cos",
    "christmas",
    "year_seen",
    "year_rank",
    "year_share",
    "weekday_share_sin",
    "weekday_share_cos",
    "annual_share_sin",
    "annual_share_cos",
    "christmas_share",
]
FFT = ["fft_amplitude", "fft_energy"]
PHASE = ["play_delta_weight"]
VARIANTS = {
    "context": CONTEXT,
    "raw": CONTEXT + ["raw"],
    "vbrd": CONTEXT + ["vbrd"],
    "lhc": CONTEXT + ["lhc"],
    "vbrd_lhc": CONTEXT + ["vbrd_lhc"],
    "asym_lhc": CONTEXT + ["asym_lhc"],
    "asym_vbrd_lhc": CONTEXT + ["asym_vbrd_lhc"],
    "seasonal": CONTEXT + ["asym_vbrd_lhc"] + SEASON,
    "fourier": CONTEXT + ["asym_vbrd_lhc"] + SEASON + FFT,
    "phase": CONTEXT + ["asym_vbrd_lhc"] + SEASON + PHASE,
    "full": CONTEXT + ["asym_vbrd_lhc"] + SEASON + FFT + PHASE,
    "full_no_vbrd": CONTEXT + ["asym_lhc"] + SEASON + FFT + PHASE,
}
CONTRASTS = [
    ("raw", "vbrd"),
    ("raw", "lhc"),
    ("raw", "vbrd_lhc"),
    ("vbrd", "vbrd_lhc"),
    ("lhc", "vbrd_lhc"),
    ("vbrd_lhc", "asym_vbrd_lhc"),
    ("asym_lhc", "asym_vbrd_lhc"),
    ("asym_vbrd_lhc", "seasonal"),
    ("seasonal", "fourier"),
    ("seasonal", "phase"),
    ("seasonal", "full"),
    ("full_no_vbrd", "full"),
]


def logarithmic_hype(velocity, cap=50.0):
    return np.sign(velocity) * np.log1p(np.abs(velocity)) * cap / np.log1p(cap)


def add_transforms(rows):
    v = rows["raw"].to_numpy(dtype=float)
    age = rows["age"].to_numpy(dtype=float)
    w = 1.0 / (1.0 + age**3)
    asym = np.where(v < 0, 1.5 * v, 0.7 * v)
    rows["vbrd"] = v * w
    rows["lhc"] = logarithmic_hype(v)
    rows["vbrd_lhc"] = logarithmic_hype(v * w)
    rows["asym_lhc"] = logarithmic_hype(asym)
    rows["asym_vbrd_lhc"] = logarithmic_hype(asym * w)
    return rows


def candidate_features(raw, history_days=30, *, forward=False):
    """Build historical examples, or just the last origin with no outcome for forward use."""
    raw = normalize_chart(raw)
    features = signal_features(raw).sort_values(["track_id", "date"]).reset_index(drop=True)
    # Mark archived first-observation convention deliberately; rank 0 is not a true rank.
    previous = features.groupby("track_id")["rank"].shift(1).fillna(0)
    features["raw"] = features["rank"] - previous
    features["log_tenure"] = np.log1p(features["observed_tenure"])
    features["log_streak"] = np.log1p(features["streak"])
    features["fft_amplitude"] = np.log1p(
        features["dominant_freq_amplitude"] / features["streams"].clip(lower=1)
    )
    features["fft_energy"] = np.log1p(
        features["wave_energy"] / features["streams"].clip(lower=1).astype(float) ** 2
    )
    features["log_rank"] = np.log(features["rank"])
    dates = features["date"].to_numpy(dtype="datetime64[D]").astype(np.int64)
    next_dates = features.groupby("track_id")["date"].shift(-1)
    gap = (next_dates - features["date"]).dt.days.fillna(history_days + 1).astype(int)
    lengths = np.minimum(gap.to_numpy(), history_days + 1)
    ix = np.repeat(np.arange(len(features)), lengths)
    offsets = np.arange(lengths.sum()) - np.repeat(np.r_[0, np.cumsum(lengths)[:-1]], lengths)
    cols = [
        "track_id",
        "date",
        "rank",
        "raw",
        "log_tenure",
        "log_streak",
        "log_rank",
        "rank_fraction",
        "log_share",
        "log_gap_leader",
        "log_gap_above",
        "log_gap_below",
        "share_delta_1",
        "share_delta_3",
        "share_volatility_7",
        *FFT,
        *PHASE,
    ]
    pool = features.loc[ix, cols].reset_index(drop=True)
    pool["age"] = offsets
    pool["origin"] = pd.to_datetime(dates[ix] + offsets, unit="D")
    depth = raw.groupby("date")["rank"].max()
    winner = raw.loc[raw["rank"].eq(1)].set_index("date")["track_id"]
    pool["target"] = pool.origin + pd.Timedelta(days=1)
    if forward:
        pool = pool[pool.origin.eq(depth.index.max())].copy()
    else:
        pool = pool[pool.origin.isin(depth.index) & pool.target.isin(winner.index)].copy()
    pool["depth"] = pool.origin.map(depth)
    pool["is_current"] = pool.age.eq(0).astype(int)
    pool["is_leader"] = (pool.age.eq(0) & pool["rank"].eq(1)).astype(int)
    pool["is_other"] = 0
    pool["log_age"] = np.log1p(pool.age)
    pool = add_transforms(pool)
    prior = features[["track_id", "date", "rank_fraction", "log_share"]].rename(
        columns={"date": "prior", "rank_fraction": "year_rank", "log_share": "year_share"}
    )
    pool["prior"] = pool.origin - pd.DateOffset(years=1)
    pool = pool.merge(prior, on=["track_id", "prior"], how="left", validate="many_to_one")
    pool["year_seen"] = pool.year_rank.notna().astype(int)
    pool[["year_rank", "year_share"]] = pool[["year_rank", "year_share"]].fillna(0)
    # Calendar values evaluated at forecast origin, not last observation.
    weekday = pool.origin.dt.dayofweek * 2 * np.pi / 7
    year = (pool.origin.dt.dayofyear - 1) * 2 * np.pi / 365.25
    pool["weekday_sin"], pool["weekday_cos"] = np.sin(weekday), np.cos(weekday)
    pool["year_sin"], pool["year_cos"] = np.sin(year), np.cos(year)
    pool["christmas"] = (pool.origin.dt.month.eq(12) & pool.origin.dt.day.ge(15)).astype(int)
    for label, src in [
        ("weekday_share_sin", "weekday_sin"),
        ("weekday_share_cos", "weekday_cos"),
        ("annual_share_sin", "year_sin"),
        ("annual_share_cos", "year_cos"),
        ("christmas_share", "christmas"),
    ]:
        pool[label] = pool.log_share * pool[src]
    pool["winner"] = pool.target.map(winner)
    pool["y"] = pool.track_id.eq(pool.winner).astype(int)
    origins = (
        pool.groupby("origin", sort=True)
        .agg(
            target=("target", "first"),
            winner=("winner", "first"),
            depth=("depth", "first"),
            represented=("y", "sum"),
        )
        .reset_index()
    )
    other = origins[["origin", "target", "winner", "depth"]].copy()
    other["track_id"] = OTHER
    other["y"] = 1 - origins.represented
    other["is_other"] = 1
    all_cols = set(sum(VARIANTS.values(), [])) | {"rank", "age"}
    for col in sorted(all_cols - set(other.columns)):
        other[col] = 0
    pool = pd.concat(
        [pool[["origin", "target", "track_id", "winner", "y", *sorted(all_cols)]], other],
        ignore_index=True,
    )
    pool = pool.sort_values(["origin", "track_id"]).reset_index(drop=True)
    if forward:
        # Keep the shared feature schema without fabricating an OTHER win.
        pool["y"] = np.nan
    if pool.duplicated(["origin", "track_id"]).any() or (
        not forward and not pool.groupby("origin").y.sum().eq(1).all()
    ):
        raise ValueError("Invalid candidate universe")
    if not np.isfinite(pool[sorted(all_cols)].to_numpy()).all():
        raise ValueError("Nonfinite features")
    return pool


class Groups:
    """Fast grouped softmax; input must be sorted and contiguous by origin."""

    def __init__(self, rows):
        self.rows = rows
        self.y = rows.y.to_numpy(dtype=float)
        origin = rows.origin.to_numpy()
        self.starts = np.r_[0, np.flatnonzero(origin[1:] != origin[:-1]) + 1]
        self.sizes = np.diff(np.r_[self.starts, len(rows)])
        self.index = np.repeat(np.arange(len(self.starts)), self.sizes)
        self.n = len(self.starts)

    def logp(self, scores):
        maxima = np.maximum.reduceat(scores, self.starts)
        shifted = scores - maxima[self.index]
        log_total = np.log(np.add.reduceat(np.exp(shifted), self.starts))
        return shifted - log_total[self.index]

    def objective(self, scores):
        lp = self.logp(scores)
        return -float(np.dot(self.y, lp)) / self.n, (np.exp(lp) - self.y) / self.n

    def metrics(self, scores):
        lp = self.logp(scores)
        p = np.exp(lp)
        y = self.y
        rows = self.rows
        win_indices = np.flatnonzero(y)
        max_p = np.maximum.reduceat(p, self.starts)
        # Stable first occurrence for exact ties.
        is_max = p == max_p[self.index]
        chosen = np.minimum.reduceat(np.where(is_max, np.arange(len(p)), len(p)), self.starts)
        win = rows.iloc[win_indices]
        pick = rows.iloc[chosen]
        return pd.DataFrame(
            {
                "origin": win.origin.to_numpy(),
                "target": win.target.to_numpy(),
                "actual_id": win.winner.to_numpy(),
                "predicted_id": pick.track_id.to_numpy(),
                "log_loss": -lp[win_indices],
                "brier": np.add.reduceat((p - y) ** 2, self.starts),
                "winner_probability": p[win_indices],
                "top1": y[chosen],
                "changed": 1 - win.is_leader.to_numpy(),
                "stale_winner": ((win.is_other == 0) & (win.is_current == 0))
                .to_numpy()
                .astype(int),
                "other_winner": win.is_other.to_numpy(),
                "stale_pick": ((pick.is_other == 0) & (pick.is_current == 0))
                .to_numpy()
                .astype(int),
                "stale_mass": np.add.reduceat(
                    p * ((rows.is_current == 0) & (rows.is_other == 0)).to_numpy(), self.starts
                ),
            }
        )


def fit_baseline(train):
    cls = np.select(
        [train.is_leader.eq(1), train.is_current.eq(1), train.is_other.eq(1)], [0, 1, 3], default=2
    )
    counts = np.bincount(cls, weights=train.y, minlength=4) + 0.5
    return counts / counts.sum()


def baseline_scores(rows, groups, prior):
    cls = np.select(
        [rows.is_leader.eq(1), rows.is_current.eq(1), rows.is_other.eq(1)], [0, 1, 3], default=2
    )
    # Within class, allocate mass by last rank and age (leader and OTHER unique).
    weights = 1 / np.maximum(rows["rank"].to_numpy(dtype=float), 1) ** 2
    weights /= 1 + rows.age.to_numpy(dtype=float)
    totals = np.bincount(groups.index * 4 + cls, weights=weights, minlength=groups.n * 4)
    p = prior[cls] * weights / totals[groups.index * 4 + cls]
    return np.log(p)


def fit_variant(train, group, family, cols):
    matrix = train[cols].to_numpy(dtype=float)
    if family == "linear":
        mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
        scale[scale == 0] = 1
        x = (matrix - mean) / scale
        ridge = 0.01

        def obj(beta):
            loss, grad = group.objective(x @ beta)
            return loss + ridge * np.dot(beta, beta) / 2, x.T @ grad + ridge * beta

        fit = minimize(
            obj,
            np.zeros(x.shape[1]),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 300, "ftol": 1e-9},
        )
        if not fit.success:
            raise RuntimeError(f"linear fit failed: {fit.message}")
        return lambda r: ((r[cols].to_numpy(dtype=float) - mean) / scale) @ fit.x
    if family != "xgb":
        raise ValueError(family)
    model = fit_challenger_xgb(matrix, group)
    return lambda r: model.predict(r[cols].to_numpy(dtype=float), output_margin=True).astype(float)


def fit_challenger_xgb(matrix, group):
    """Expose the fitted estimator for native XGBoost export."""
    weights = 1 / group.sizes[group.index]
    model = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        tree_method="hist",
        n_jobs=2,
        random_state=42,
        objective="binary:logistic",
        eval_metric="logloss",
    )
    model.fit(matrix, group.y, sample_weight=weights / weights.mean())
    return model


def calibration(scores, group):
    opt = minimize_scalar(
        lambda t: group.objective(scores * np.exp(t))[0], bounds=(-3, 3), method="bounded"
    )
    if not opt.success:
        raise RuntimeError("calibration failed")
    return float(np.exp(opt.x))


def summarize(day):
    change = day[day.changed.eq(1)]
    return dict(
        days=len(day),
        log_loss=day.log_loss.mean(),
        brier=day.brier.mean(),
        top1=day.top1.mean(),
        changed_days=len(change),
        changed_hits=int(change.top1.sum()),
        changed_log_loss=change.log_loss.mean(),
        stale_winners=int(day.stale_winner.sum()),
        other_winners=int(day.other_winner.sum()),
        stale_picks=int(day.stale_pick.sum()),
        stale_mass=day.stale_mass.mean(),
    )


def paired_interval(a, b, seed=42):
    difference = a - b
    n = len(difference)
    block = min(14, n)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(2000, int(np.ceil(n / block))))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(2000, -1)[:, :n]
    boot = difference[idx].mean(axis=1)
    return dict(
        improvement=float(difference.mean()),
        ci_low=float(np.quantile(boot, 0.025)),
        ci_high=float(np.quantile(boot, 0.975)),
    )


def run(raw_path, output, cutoffs, max_rank=None, families=("linear", "xgb")):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(raw_path)
    raw["artist_names"] = raw["artist_names"].fillna("External category")
    if max_rank:
        raw = raw[raw["rank"] <= max_rank]
    raw = normalize_chart(raw)
    pool = candidate_features(raw)
    del raw
    print("candidate rows", len(pool), "origins", pool.origin.nunique(), flush=True)
    splits = {}
    previous = pd.Timestamp.min
    for name, cutoff in zip(("train", "calibration", "validation", "test"), cutoffs, strict=True):
        d = pd.Timestamp(cutoff)
        splits[name] = pool[(pool.target > previous) & (pool.target <= d)].reset_index(drop=True)
        previous = d
    groups = {name: Groups(rows) for name, rows in splits.items()}
    if any(g.n < 10 for g in groups.values()):
        raise ValueError("Insufficient split")
    del pool
    print({k: (g.n, len(g.rows)) for k, g in groups.items()}, flush=True)
    test = {}
    val = {}
    all_results = []
    models = {}
    train, tr = splits["train"], groups["train"]
    prior = fit_baseline(train)
    candidates = [
        ("baseline", "persistence", lambda rows: baseline_scores(rows, Groups(rows), prior))
    ]
    # Fit lazily to avoid holding every feature matrix.
    for family, variant in [("baseline", "persistence")] + [
        (family, v) for family in families for v in VARIANTS
    ]:
        label = family + ":" + variant
        score = (
            candidates[0][2]
            if family == "baseline"
            else fit_variant(train, tr, family, VARIANTS[variant])
        )
        temp = calibration(score(splits["calibration"]), groups["calibration"])
        day_val = groups["validation"].metrics(score(splits["validation"]) * temp)
        day_test = groups["test"].metrics(score(splits["test"]) * temp)
        val[label], test[label] = day_val, day_test
        ages = (day_val.target.max() - day_val.target).dt.days
        result = {
            "model": label,
            "temp": temp,
            "validation_nll": day_val.log_loss.mean(),
            "validation_recency_nll": np.average(day_val.log_loss, weights=np.exp(-ages / 10)),
            **summarize(day_test),
        }
        all_results.append(result)
        models[label] = (score, temp)
        print(
            label,
            "validation",
            round(result["validation_nll"], 5),
            "test",
            round(result["log_loss"], 5),
            "changed",
            result["changed_hits"],
            flush=True,
        )
    scores = pd.DataFrame(all_results)
    scores.to_csv(output / "scores.csv", index=False)
    pd.concat([d.assign(model=k) for k, d in test.items()], ignore_index=True).to_csv(
        output / "test-daily.csv", index=False
    )
    pd.concat([d.assign(model=k) for k, d in val.items()], ignore_index=True).to_csv(
        output / "validation-daily.csv", index=False
    )
    contrasts = []
    for family in families:
        for a, b in CONTRASTS:
            ar, br = test[f"{family}:{a}"], test[f"{family}:{b}"]
            contrasts.append(
                {
                    "family": family,
                    "before": a,
                    "after": b,
                    **paired_interval(ar.log_loss.to_numpy(), br.log_loss.to_numpy()),
                }
            )
    pd.DataFrame(contrasts).to_csv(output / "paired-contrasts.csv", index=False)
    holidays = []
    for name, d in test.items():
        holiday = d[d.target.dt.month.eq(12) & d.target.dt.day.ge(15)]
        if len(holiday):
            holidays.append({"model": name, **summarize(holiday)})
    pd.DataFrame(holidays).to_csv(output / "christmas.csv", index=False)
    selected = scores.loc[scores.validation_nll.idxmin(), "model"]
    recent = scores.loc[scores.validation_recency_nll.idxmin(), "model"]
    meta = {
        "input": str(raw_path),
        "sha256": hashlib.sha256(Path(raw_path).read_bytes()).hexdigest(),
        "cutoffs": list(cutoffs),
        "max_rank": max_rank,
        "history_days": 30,
        "splits": {k: {"days": g.n, "rows": len(g.rows)} for k, g in groups.items()},
        "selected": selected,
        "marius_recency_selected": recent,
        "selected_test": summarize(test[selected]),
        "marius_test": summarize(test[recent]),
        "persistence": summarize(test["baseline:persistence"]),
    }
    (output / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False))
    # A narrow candidate snapshot for direct checks / calibration and optional research quote replay.
    chosen_score, chosen_temp = models[selected]
    rows = splits["test"]
    preds = rows[
        ["origin", "target", "track_id", "age", "rank", "is_leader", "is_other", "y"]
    ].copy()
    preds["probability"] = np.exp(groups["test"].logp(chosen_score(rows) * chosen_temp))
    preds.to_csv(output / "selected-probabilities.csv.gz", index=False, compression="gzip")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--cutoffs", nargs=4, required=True)
    parser.add_argument("--max-rank", type=int)
    parser.add_argument("--families", nargs="+", default=["linear", "xgb"])
    args = parser.parse_args()
    run(args.input, args.output, args.cutoffs, args.max_rank, args.families)


if __name__ == "__main__":
    main()
