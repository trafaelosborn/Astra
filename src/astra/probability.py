"""Leakage-safe winner probabilities and predeclared signal ablations."""

import hashlib
import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit
from xgboost import XGBClassifier

from .config import FeatureConfig
from .data import chart_fingerprint, normalize_chart
from .features import FEATURE_COLUMNS, build_features

OTHER = "__ASTRA_OTHER__"
SCOPES = ("track_next_day", "artist_any_day")
KEYS = ["origin", "target_start", "target_end", "candidate_id"]
COMMON = ["is_other", "is_leader", "log_rank", "rank_fraction", "chart_depth"]
MOMENTUM = COMMON + [
    "log_share",
    "log_gap_leader",
    "log_gap_above",
    "log_gap_below",
    "share_delta_1",
    "share_delta_3",
    "share_volatility_7",
    "streak",
    "observed_tenure",
]
SEASON = [
    "weekday_sin",
    "weekday_cos",
    "year_sin",
    "year_cos",
    "christmas_window",
    "prior_year_observed",
    "prior_year_rank_fraction",
    "prior_year_log_share",
]
PHASE = ["play_delta_weight"]
SPECTRUM = ["dominant_freq_amplitude", "wave_energy"]
VARIANTS = {
    "rank_only": COMMON,
    "linear_momentum": MOMENTUM + ["linear_velocity"],
    "log_momentum": MOMENTUM + ["weighted_velocity"],
    "seasonal_log": MOMENTUM + ["weighted_velocity"] + SEASON,
    "phase_log": MOMENTUM + ["weighted_velocity"] + SEASON + PHASE,
    "fourier_log": MOMENTUM + ["weighted_velocity"] + SEASON + SPECTRUM,
    "full_wave": MOMENTUM + ["weighted_velocity"] + SEASON + PHASE + SPECTRUM,
    "full_wave_linear": MOMENTUM + ["linear_velocity"] + SEASON + PHASE + SPECTRUM,
    "legacy_eleven": ["is_other", *FEATURE_COLUMNS],
}
VERSION = 1


def signal_features(frame, hype_cap=50.0):
    """Reuse the exact legacy phase, spectrum and logarithmic velocity features."""
    config = FeatureConfig(hype_cap=hype_cap)
    raw = normalize_chart(frame)
    if raw["track_id"].eq(OTHER).any():
        raise ValueError("Reserved track identity")
    market = build_features(raw, FeatureConfig(profile="market"))
    legacy = build_features(raw, config)
    columns = ["track_id", "date", *(col for col in FEATURE_COLUMNS if col != "streams")]
    # Raw comparator uses precisely the same asymmetric velocity before compression.
    delta = legacy.groupby("track_id")["rank"].diff().fillna(0)
    legacy["linear_velocity"] = np.where(delta < 0, delta * 1.5, delta * 0.7)
    df = market.merge(
        legacy[columns + ["linear_velocity"]], on=["track_id", "date"], validate="one_to_one"
    )
    df["is_other"] = 0
    df["is_leader"] = df["rank"].eq(1).astype(int)
    df["log_rank"] = np.log(df["rank"])
    angle = 2 * np.pi * (df["date"].dt.dayofyear - 1) / 365.25
    df["year_sin"], df["year_cos"] = np.sin(angle), np.cos(angle)
    df["christmas_window"] = ((df["date"].dt.month == 12) & (df["date"].dt.day >= 15)).astype(int)
    # Exact prior calendar-year observation, never a future match. Feb 29 maps to Feb 28.
    df["prior_date"] = df["date"] - pd.DateOffset(years=1)
    previous = df[["track_id", "date", "rank_fraction", "log_share"]].rename(
        columns={
            "date": "prior_date",
            "rank_fraction": "prior_year_rank_fraction",
            "log_share": "prior_year_log_share",
        }
    )
    df = df.merge(previous, on=["track_id", "prior_date"], how="left", validate="many_to_one")
    df["prior_year_observed"] = df["prior_year_rank_fraction"].notna().astype(int)
    for col in ("prior_year_rank_fraction", "prior_year_log_share"):
        df[col] = df[col].fillna(0)
    return df.drop(columns="prior_date").sort_values(["date", "rank"]).reset_index(drop=True)


def normalize_credits(credits, raw):
    """Explicit complete track-to-credited-artist mapping; no name guessing."""
    if credits is None or not {"track_id", "artist_id"}.issubset(credits.columns):
        raise ValueError("Artist-window research requires credits CSV with track_id,artist_id")
    mapping = credits[["track_id", "artist_id"]].copy()
    if mapping.isna().any().any():
        raise ValueError("Artist credits cannot be missing")
    mapping = mapping.astype(str).apply(lambda col: col.str.strip()).drop_duplicates()
    if mapping.eq("").any().any() or mapping["artist_id"].eq(OTHER).any():
        raise ValueError("Artist credits contain blank or reserved identity")
    missing = set(raw["track_id"]) - set(mapping["track_id"])
    if missing:
        raise ValueError(f"Missing explicit artist credits for {len(missing)} chart tracks")
    return (
        mapping[mapping["track_id"].isin(raw["track_id"])]
        .sort_values(["track_id", "artist_id"])
        .reset_index(drop=True)
    )


def credits_fingerprint(credits):
    if credits is None:
        return None
    return hashlib.sha256(credits.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def candidate_table(
    frame,
    scope="track_next_day",
    horizons=(1,),
    credits=None,
    hype_cap=50.0,
    labeled=True,
    as_of=None,
):
    """Construct origin-only candidates; label only complete future chart windows."""
    if scope not in SCOPES:
        raise ValueError("Unknown forecast scope")
    horizons = tuple(sorted(set(horizons)))
    if not horizons or any(
        not isinstance(h, int) or isinstance(h, bool) or not 1 <= h <= 31 for h in horizons
    ):
        raise ValueError("Horizons must be integer days from 1 through 31")
    if scope == "track_next_day" and horizons != (1,):
        raise ValueError("Track winner scope supports exactly one next-day target")
    raw = normalize_chart(frame)
    if not labeled:
        origin = raw["date"].max() if as_of is None else pd.Timestamp(as_of).normalize()
        raw = raw[raw["date"] <= origin]
        if raw.empty or origin != raw["date"].max():
            raise ValueError("No observations on requested forecast origin")
    df = signal_features(raw, hype_cap)
    if scope == "artist_any_day":
        mapping = normalize_credits(credits, raw)
        df = df.merge(mapping, on="track_id", validate="many_to_many")
        df["artist_track_count"] = df.groupby(["date", "artist_id"])["track_id"].transform("size")
        # Best current track as artist representative, all credits counted for outcomes.
        df = df.sort_values(["date", "rank", "artist_id"]).drop_duplicates(["date", "artist_id"])
        df["candidate_id"] = df["artist_id"]
        winners = raw[raw["rank"].eq(1)].merge(mapping, on="track_id")
        truth = winners.groupby("date")["artist_id"].agg(set).to_dict()
    else:
        df["candidate_id"] = df["track_id"]
        truth = raw[raw["rank"].eq(1)].set_index("date")["track_id"].to_dict()
    rows = []
    for origin, day in df.groupby("date", sort=True):
        if not labeled and origin != raw["date"].max():
            continue
        today = day.copy()
        if scope == "track_next_day":
            # Unknown winner is a single exhaustive outcome, not a tradable identity.
            other = {col: 0 for col in set(sum(VARIANTS.values(), []))}
            other.update(
                is_other=1,
                chart_depth=len(day),
                candidate_id=OTHER,
                track_id=OTHER,
                rank=0,
                track_name="Other / unseen",
                artist_names="",
            )
            today = pd.concat([today, pd.DataFrame([other])], ignore_index=True)
        for horizon in horizons:
            start = origin + pd.Timedelta(days=1)
            end = origin + pd.Timedelta(days=horizon)
            target_dates = pd.date_range(start, end)
            if labeled and not all(date in truth for date in target_dates):
                continue
            sample = today.copy()
            sample["origin"], sample["target_start"], sample["target_end"] = origin, start, end
            sample["horizon_days"] = horizon
            sample["scope"] = scope
            if labeled:
                if scope == "track_next_day":
                    winner = truth[end]
                    if winner not in set(day["candidate_id"]):
                        winner = OTHER
                    sample["observed_yes"] = sample["candidate_id"].eq(winner).astype(int)
                else:
                    winning_artists = set().union(*(truth[date] for date in target_dates))
                    sample["observed_yes"] = (
                        sample["candidate_id"].isin(winning_artists).astype(int)
                    )
                    sample["unrepresented_winners"] = len(
                        winning_artists - set(today["candidate_id"])
                    )
            rows.append(sample)
    if not rows:
        raise ValueError("No eligible observations with complete target windows")
    return pd.concat(rows, ignore_index=True).sort_values(KEYS).reset_index(drop=True)


def _groups(rows):
    return pd.factorize(pd.MultiIndex.from_frame(rows[["origin", "target_end"]]))[0]


def _log_prob(scores, groups):
    count = int(groups.max()) + 1
    maxima = np.full(count, -np.inf)
    np.maximum.at(maxima, groups, scores)
    adjusted = scores - maxima[groups]
    totals = np.bincount(groups, weights=np.exp(adjusted), minlength=count)
    return adjusted - np.log(totals[groups])


def _objective(scores, y, groups, scope):
    count = int(groups.max()) + 1
    if scope == "track_next_day":
        logp = _log_prob(scores, groups)
        return float(-np.dot(y, logp) / count), (np.exp(logp) - y) / count
    weights = 1 / (np.bincount(groups)[groups] * count)
    return float(np.dot(weights, np.logaddexp(0, scores) - y * scores)), (
        expit(scores) - y
    ) * weights


def _columns(variant, scope):
    columns = VARIANTS[variant].copy()
    if scope == "artist_any_day":
        columns += ["horizon_days", "artist_track_count"]
    return columns


def _baseline_fit(rows, scope):
    if scope == "track_next_day":
        winners = rows[rows["observed_yes"].eq(1)]
        counts = (
            np.array(
                [
                    winners["is_leader"].sum(),
                    ((winners["is_other"] == 0) & (winners["is_leader"] == 0)).sum(),
                    winners["is_other"].sum(),
                ],
                dtype=float,
            )
            + 0.5
        )
        return {"class_probs": (counts / counts.sum()).tolist()}
    rates = {}
    for (h, leader), group in rows.groupby(["horizon_days", "is_leader"]):
        rates[f"{h}:{leader}"] = float((group["observed_yes"].sum() + 0.5) / (len(group) + 1))
    return {"rates": rates, "fallback": float((rows["observed_yes"].sum() + 0.5) / (len(rows) + 1))}


def _baseline_scores(rows, scope, state):
    if scope == "track_next_day":
        leader, challenger, other = state["class_probs"]
        weights = np.where(
            (rows["rank"] > 1) & (rows["is_other"] == 0),
            1 / np.maximum(rows["rank"].astype(float), 1) ** 2,
            0,
        )
        groups = _groups(rows)
        totals = np.bincount(groups, weights=weights)
        no_challenger = totals[groups] == 0
        weights = weights / np.maximum(totals[groups], 1e-12)
        p = np.where(
            rows["is_leader"] == 1,
            leader + challenger * no_challenger,
            np.where(rows["is_other"] == 1, other, challenger * weights),
        )
        return np.log(np.maximum(p, 1e-15))
    p = np.array(
        [
            state["rates"].get(f"{h}:{leader}", state["fallback"])
            for h, leader in zip(rows["horizon_days"], rows["is_leader"])
        ]
    )
    return np.log(p / (1 - p))


@dataclass
class ProbabilityModel:
    variant: str
    family: str
    scope: str
    columns: list
    state: dict
    calibration: dict
    metadata: dict
    xgb: object = None

    def scores(self, rows):
        if self.family == "baseline":
            return _baseline_scores(rows, self.scope, self.state)
        matrix = rows[self.columns].to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Nonfinite probability features")
        if self.family == "linear":
            normalized = (matrix - np.array(self.state["mean"])) / np.array(self.state["scale"])
            return normalized @ np.array(self.state["coef"]) + self.state["intercept"]
        if "constant" in self.state:
            return np.full(len(rows), self.state["constant"])
        return np.asarray(self.xgb.predict(matrix, output_margin=True), dtype=float)

    def probabilities(self, rows):
        scores = self.scores(rows) * self.calibration["slope"] + self.calibration["intercept"]
        if self.scope == "track_next_day":
            return np.exp(_log_prob(scores, _groups(rows)))
        return expit(scores)


def fit_probability(rows, variant, family, scope):
    y = rows["observed_yes"].to_numpy(dtype=float)
    groups = _groups(rows)
    columns = [] if family == "baseline" else _columns(variant, scope)
    state, model = {}, None
    if family == "baseline":
        state = _baseline_fit(rows, scope)
    else:
        matrix = rows[columns].to_numpy(dtype=float)
        if family == "linear":
            mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
            scale[scale == 0] = 1
            x = (matrix - mean) / scale
            x = np.c_[x, np.ones(len(x))]
            ridge = 0.01

            def objective(beta):
                loss, gradient = _objective(x @ beta, y, groups, scope)
                return loss + ridge * np.dot(
                    beta[:-1], beta[:-1]
                ) / 2, x.T @ gradient + ridge * np.r_[beta[:-1], 0]

            result = minimize(
                objective,
                np.zeros(x.shape[1]),
                jac=True,
                method="L-BFGS-B",
                options={"maxiter": 500, "ftol": 1e-10},
            )
            if not result.success:
                raise ValueError(f"Linear fit did not converge: {result.message}")
            state = {
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "coef": result.x[:-1].tolist(),
                "intercept": float(result.x[-1]),
                "ridge": ridge,
            }
        elif family == "xgb":
            if len(np.unique(y)) == 1:
                p = (y.sum() + 0.5) / (len(y) + 1)
                state = {"constant": float(np.log(p / (1 - p)))}
            else:
                weights = 1 / np.bincount(groups)[groups]
                weights /= weights.mean()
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
                model.fit(matrix, y, sample_weight=weights)
        else:
            raise ValueError("Unknown probability model family")
    return ProbabilityModel(
        variant, family, scope, columns, state, {"slope": 1.0, "intercept": 0.0}, {}, model
    )


def calibrate(model, rows):
    scores = model.scores(rows)
    y, groups = rows["observed_yes"].to_numpy(dtype=float), _groups(rows)
    if model.scope == "track_next_day":
        result = minimize_scalar(
            lambda log_slope: _objective(scores * np.exp(log_slope), y, groups, model.scope)[0],
            bounds=(-3, 3),
            method="bounded",
        )
        if not result.success:
            raise ValueError("Temperature calibration failed")
        model.calibration = {"slope": float(np.exp(result.x)), "intercept": 0.0}
    else:

        def objective(params):
            return _objective(scores * np.exp(params[0]) + params[1], y, groups, model.scope)[0]

        result = minimize(objective, [0.0, 0.0], bounds=[(-3, 3), (-12, 12)], method="L-BFGS-B")
        if not result.success:
            raise ValueError("Binary calibration failed")
        model.calibration = {"slope": float(np.exp(result.x[0])), "intercept": float(result.x[1])}
    return model


def predict_table(model, rows, market):
    result = rows[
        [
            *KEYS,
            "scope",
            "horizon_days",
            "is_leader",
            "is_other",
            "rank",
            "track_name",
            "artist_names",
        ]
    ].copy()
    result["chart_market"] = market
    result["model"] = f"{model.family}:{model.variant}"
    result["probability"] = model.probabilities(rows)
    if "observed_yes" in rows:
        result["observed_yes"] = rows["observed_yes"].to_numpy()
    if "unrepresented_winners" in rows:
        result["unrepresented_winners"] = rows["unrepresented_winners"].to_numpy()
    return result


def probability_metrics(predictions):
    daily = []
    for (origin, end), day in predictions.groupby(["origin", "target_end"]):
        p = np.clip(day["probability"].to_numpy(), 1e-15, 1 - 1e-15)
        y = day["observed_yes"].to_numpy()
        track = day["scope"].iloc[0] == "track_next_day"
        if track and y.sum() != 1:
            raise ValueError("Daily track forecast requires exactly one realized winner")
        loss = -np.dot(y, np.log(p)) if track else -np.mean(y * np.log(p) + (1 - y) * np.log1p(-p))
        brier = np.square(p - y).sum() if track else np.square(p - y).mean()
        changed = bool(track and not day.loc[day["observed_yes"].eq(1), "is_leader"].any())
        chosen = day.iloc[int(np.argmax(p))]
        daily.append(
            {
                "origin": origin,
                "target_end": end,
                "log_loss": float(loss),
                "brier": float(brier),
                "top1_hit": float(chosen.observed_yes) if track else None,
                "leadership_changed": changed if track else None,
                "challenger_top1_hit": float(chosen.observed_yes) if changed else None,
                "positives": int(y.sum()),
                "candidates": len(day),
            }
        )
    per_day = pd.DataFrame(daily)
    summary = {
        "windows": len(per_day),
        "positives": int(per_day.positives.sum()),
        "log_loss": float(per_day.log_loss.mean()),
        "brier": float(per_day.brier.mean()),
    }
    if predictions["scope"].iloc[0] == "track_next_day":
        changes = per_day[per_day.leadership_changed]
        summary.update(
            top1_accuracy=float(per_day.top1_hit.mean()),
            changed_days=len(changes),
            challenger_top1_accuracy=float(changes.challenger_top1_hit.mean())
            if len(changes)
            else None,
            challenger_log_loss=float(changes.log_loss.mean()) if len(changes) else None,
            other_wins=int(predictions.loc[predictions.is_other.eq(1), "observed_yes"].sum()),
        )
    if "unrepresented_winners" in predictions:
        summary["unrepresented_artist_wins"] = int(
            predictions.groupby(["origin", "target_end"]).unrepresented_winners.first().sum()
        )
    # Fixed probability bins, reported with counts; no fitting to test labels.
    bins = [0, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.00000001]
    assigned = pd.cut(predictions.probability, bins, right=False, include_lowest=True)
    summary["calibration_bins"] = [
        {
            "lower": bins[i],
            "upper": min(bins[i + 1], 1),
            "count": len(group),
            "mean_probability": float(group.probability.mean()),
            "observed_frequency": float(group.observed_yes.mean()),
        }
        for i, (_, group) in enumerate(predictions.groupby(assigned, observed=False))
        if len(group)
    ]
    return per_day, summary


def paired_contrasts(scores, horizons):
    """Mean paired log-loss lift, with a predeclared moving-block interval when feasible."""
    days = scores.groupby(["model", "origin"])["log_loss"].mean().unstack("model")
    block = max(7, max(horizons))
    pairs = []
    for family in ("linear", "xgb"):
        for treatment, control in (
            ("log_momentum", "linear_momentum"),
            ("phase_log", "seasonal_log"),
            ("fourier_log", "seasonal_log"),
            ("full_wave", "seasonal_log"),
            ("full_wave", "full_wave_linear"),
        ):
            pairs.append((f"{family}:{treatment}", f"{family}:{control}"))
        pairs.append((f"{family}:full_wave", "baseline:persistence"))
    result = []
    for treatment, control in pairs:
        if treatment not in days or control not in days:
            continue
        delta = (days[control] - days[treatment]).dropna().sort_index()
        values = delta.to_numpy()
        n = len(values)
        record = {
            "treatment": treatment,
            "control": control,
            "days": n,
            "mean_log_loss_improvement": float(values.mean()),
            "block_days": block,
            "interval_95": None,
        }
        # Do not make an inferential statement from fewer than four blocks or bridge date gaps.
        if n >= 4 * block and pd.Series(delta.index).diff().iloc[1:].eq(pd.Timedelta(days=1)).all():
            rng = np.random.default_rng(42)
            starts = rng.integers(0, n - block + 1, size=(2000, int(np.ceil(n / block))))
            indices = (starts[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :n]
            record["interval_95"] = np.quantile(
                values[indices].mean(axis=1), [0.025, 0.975]
            ).tolist()
        result.append(record)
    return result


def _date(value):
    return pd.Timestamp(value).normalize()


def run_ablation(
    frame,
    market,
    train_through,
    calibration_through,
    validation_through,
    test_through,
    scope="track_next_day",
    horizons=(1,),
    credits=None,
    hype_cap=50.0,
    families=("linear", "xgb"),
    data_kind="unverified",
):
    """Train, calibrate, choose on validation; report all fixed variants on later test."""
    bounds = list(
        map(_date, (train_through, calibration_through, validation_through, test_through))
    )
    if not bounds[0] < bounds[1] < bounds[2] < bounds[3]:
        raise ValueError("Require train < calibration < validation < test cutoff")
    raw = normalize_chart(frame)
    if not set(bounds).issubset(set(raw.date)):
        raise ValueError("All cutoff dates must be observed")
    raw = raw[raw.date <= bounds[-1]]
    if data_kind not in {"synthetic", "observed", "unverified"}:
        raise ValueError("Unknown data provenance kind")
    if not market.strip():
        raise ValueError("Specify the exact chart market")
    if not families or not set(families).issubset({"linear", "xgb"}):
        raise ValueError("Select linear and/or xgb")
    rows = candidate_table(raw, scope, horizons, credits, hype_cap)
    segments = {
        "train": rows[rows.target_end <= bounds[0]],
        "calibration": rows[(rows.origin >= bounds[0]) & (rows.target_end <= bounds[1])],
        "validation": rows[(rows.origin >= bounds[1]) & (rows.target_end <= bounds[2])],
        "test": rows[(rows.origin >= bounds[2]) & (rows.target_end <= bounds[3])],
    }
    for name, segment in segments.items():
        if segment.empty or set(segment.horizon_days) != set(horizons):
            raise ValueError(
                f"{name} lacks complete windows for every requested horizon; widen the interval"
            )
    specs = [("baseline", "persistence")] + [
        (family, variant) for family in dict.fromkeys(families) for variant in VARIANTS
    ]
    models, report, forecasts, scores = {}, [], [], []
    for family, variant in specs:
        model = fit_probability(segments["train"], variant, family, scope)
        calibrate(model, segments["calibration"])
        name = f"{family}:{variant}"
        models[name] = model
        validation_predictions = predict_table(model, segments["validation"], market)
        _, validation = probability_metrics(validation_predictions)
        report.append(
            {
                "model": name,
                "features": model.columns,
                "calibration": model.calibration,
                "validation": validation,
            }
        )
    # Freeze choice before even calculating the test forecasts/metrics.
    selected = min(report, key=lambda item: item["validation"]["log_loss"])["model"]
    for item in report:
        model = models[item["model"]]
        predictions = predict_table(model, segments["test"], market)
        daily, summary = probability_metrics(predictions)
        item["test"] = summary
        forecasts.append(predictions)
        scores.append(daily.assign(model=item["model"]))
    winner = models[selected]
    prefix = raw[raw.date <= bounds[2]]
    mapping = normalize_credits(credits, prefix) if scope == "artist_any_day" else None
    winner.metadata = {
        "scope": scope,
        "market": market,
        "data_kind": data_kind,
        "horizons": sorted(set(horizons)),
        "hype_cap": hype_cap,
        "train_through": str(bounds[0].date()),
        "calibration_through": str(bounds[1].date()),
        "selection_through": str(bounds[2].date()),
        "selection_data_sha256": chart_fingerprint(prefix),
        "credits_sha256": credits_fingerprint(mapping),
    }
    summary = {
        "protocol": "fixed_ablation_train_calibrate_validate_test",
        "selected": selected,
        "metadata": winner.metadata,
        "test_through": str(bounds[3].date()),
        "input_sha256": chart_fingerprint(raw),
        "versions": {p: version(p) for p in ("numpy", "pandas", "scipy", "xgboost")},
        "segments": {
            name: {
                "windows": segment[["origin", "target_end"]].drop_duplicates().shape[0],
                "rows": len(segment),
                "positives": int(segment.observed_yes.sum()),
            }
            for name, segment in segments.items()
        },
        "candidates": report,
        "paired_test_contrasts": paired_contrasts(pd.concat(scores, ignore_index=True), horizons),
    }
    return (
        winner,
        pd.concat(forecasts, ignore_index=True).assign(data_kind=data_kind),
        pd.concat(scores, ignore_index=True),
        summary,
    )


def save_probability(model, path):
    path = Path(path)
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError("Probability model destination must be new or empty")
    path.mkdir(parents=True, exist_ok=True)
    if model.xgb is not None:
        model.xgb.save_model(path / "xgboost.json")
    manifest = {
        key: getattr(model, key)
        for key in ("variant", "family", "scope", "columns", "state", "calibration", "metadata")
    }
    manifest["format_version"] = VERSION
    (path / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def load_probability(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.pop("format_version") != VERSION:
        raise ValueError("Unsupported probability model format")
    model = ProbabilityModel(**manifest)
    if model.scope not in SCOPES or model.family not in {"baseline", "linear", "xgb"}:
        raise ValueError("Invalid probability model scope or family")
    expected = [] if model.family == "baseline" else _columns(model.variant, model.scope)
    if model.columns != expected:
        raise ValueError("Incompatible probability feature schema")
    if model.family == "xgb" and "constant" not in model.state:
        model.xgb = XGBClassifier()
        model.xgb.load_model(path / "xgboost.json")
    return model


def forecast_probabilities(frame, model, as_of=None, credits=None):
    raw = normalize_chart(frame)
    cutoff = _date(model.metadata["selection_through"])
    origin = raw.date.max() if as_of is None else _date(as_of)
    if origin < cutoff:
        raise ValueError("Forecast origin precedes selection cutoff")
    prefix = raw[raw.date <= cutoff]
    if prefix.empty or chart_fingerprint(prefix) != model.metadata["selection_data_sha256"]:
        raise ValueError("Input must include unchanged selection history")
    if model.scope == "artist_any_day":
        mapping = normalize_credits(credits, prefix)
        if credits_fingerprint(mapping) != model.metadata["credits_sha256"]:
            raise ValueError("Selection-period artist credits changed")
    rows = candidate_table(
        raw,
        model.scope,
        tuple(model.metadata["horizons"]),
        credits,
        model.metadata["hype_cap"],
        labeled=False,
        as_of=origin,
    )
    return predict_table(model, rows, model.metadata["market"]).assign(
        data_kind=model.metadata["data_kind"]
    )
