"""Factorized, chronological leadership-transition and sequence-LSTM experiments."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .data import normalize_chart
from .evolution import (
    VARIANTS,
    Groups,
    baseline_scores,
    calibration,
    candidate_features,
    fit_baseline,
    fit_variant,
    logarithmic_hype,
)

WINDOW = 14
CHALLENGER = VARIANTS["phase"] + [
    "relative_delta1",
    "relative_delta3",
    "projected_gap1",
    "projected_gap3",
]
DAY = [
    "leader_share",
    "leader_delta1",
    "leader_delta3",
    "leader_volatility",
    "gap2",
    "gap3",
    "gap5",
    "r2_relative_delta1",
    "r2_relative_delta3",
    "best_projected_gap1",
    "best_projected_gap3",
    "strongest_relative_delta1",
    "strongest_relative_delta3",
    "new_top20",
    "new_top50",
    "reign",
    "target_weekday_sin",
    "target_weekday_cos",
    "target_year_sin",
    "target_year_cos",
    "target_christmas",
    "prior_change",
]
EPS = 1e-12


def augment_context(pool, raw):
    """Append origin-only competitive spread and trajectory features."""
    leaders = pool[pool.is_leader.eq(1)].set_index("origin")
    pool = pool.copy()
    pool["relative_delta1"] = pool.share_delta_1 - pool.origin.map(leaders.share_delta_1)
    pool["relative_delta3"] = pool.share_delta_3 - pool.origin.map(leaders.share_delta_3)
    pool["projected_gap1"] = pool.log_gap_leader - pool.relative_delta1
    pool["projected_gap3"] = pool.log_gap_leader - pool.relative_delta3
    pool.loc[pool.is_other.eq(1), CHALLENGER[-4:]] = 0
    days = leaders[["target", "y"]].rename(columns={"y": "incumbent_won"}).copy()
    days["change"] = 1 - days.incumbent_won
    days["leader_share"] = leaders.log_share
    days["leader_delta1"] = leaders.share_delta_1
    days["leader_delta3"] = leaders.share_delta_3
    days["leader_volatility"] = leaders.share_volatility_7
    current = pool[pool.is_current.eq(1)]
    for rank in [2, 3, 5]:
        rival = current[current["rank"].eq(rank)].set_index("origin")
        days[f"gap{rank}"] = rival.log_gap_leader
        if rank == 2:
            days["r2_relative_delta1"] = rival.relative_delta1
            days["r2_relative_delta3"] = rival.relative_delta3
    top = current[current["rank"].between(2, 20)]
    agg = top.groupby("origin").agg(
        best_projected_gap1=("projected_gap1", "min"),
        best_projected_gap3=("projected_gap3", "min"),
        strongest_relative_delta1=("relative_delta1", "max"),
        strongest_relative_delta3=("relative_delta3", "max"),
    )
    days = days.join(agg)
    for limit in [20, 50]:
        new = current[current["rank"].le(limit) & current.log_streak.le(np.log(2) + 1e-7)]
        days[f"new_top{limit}"] = new.groupby("origin").size().reindex(days.index, fill_value=0)
    reign = raw[raw["rank"].eq(1)].sort_values("date").set_index("date")
    same = reign.track_id.eq(reign.track_id.shift()) & (
        reign.index.to_series().diff().dt.days.eq(1)
    )
    days["reign"] = np.log1p(
        (~same).cumsum().groupby((~same).cumsum()).cumcount().add(1).reindex(days.index)
    )
    days["prior_change"] = (
        (reign.track_id.ne(reign.track_id.shift()) & reign.index.to_series().diff().dt.days.eq(1))
        .astype(int)
        .reindex(days.index)
    )
    tw = days.target.dt.dayofweek * 2 * np.pi / 7
    ty = (days.target.dt.dayofyear - 1) * 2 * np.pi / 365.25
    days["target_weekday_sin"], days["target_weekday_cos"] = np.sin(tw), np.cos(tw)
    days["target_year_sin"], days["target_year_cos"] = np.sin(ty), np.cos(ty)
    days["target_christmas"] = (days.target.dt.month.eq(12) & days.target.dt.day.ge(15)).astype(int)
    unknown = pool[pool.is_other.eq(1)].set_index("origin").y
    days["unknown"] = unknown
    days[DAY] = days[DAY].fillna(0)
    return pool, days.reset_index()


class CandidateHistory:
    """Lookup of observed trailing calendar-day features; missingness explicit."""

    def __init__(self, raw):
        r = raw.sort_values(["track_id", "date"]).copy()
        ids = sorted(r.track_id.unique())
        self.ids = {k: i + 1 for i, k in enumerate(ids)}
        self.min_day = int(r.date.min().to_datetime64().astype("datetime64[D]").astype(int))
        self.width = int((r.date.max() - r.date.min()).days) + WINDOW + 2
        day = r.date.to_numpy(dtype="datetime64[D]").astype(int) - self.min_day + WINDOW
        code = r.track_id.map(self.ids).to_numpy(dtype=np.int64)
        self.keys = code * self.width + day
        self.observed_days = np.unique(day)
        share = np.log1p(r.streams) - np.log(r.groupby("date").streams.transform("sum") + 1)
        gap = np.log1p(r.groupby("date").streams.transform("max")) - np.log1p(r.streams)
        g = r.groupby("track_id")
        adjacent = g.date.diff().dt.days.eq(1)
        vel = g["rank"].diff().where(adjacent, 0).fillna(0)
        ds = share.groupby(r.track_id).diff().where(adjacent, 0).fillna(0)
        self.values = np.column_stack(
            [
                np.log1p(r["rank"]) / np.log(201),
                np.clip(share, -14, 0) / 14,
                np.clip(gap, 0, 12) / 12,
                logarithmic_hype(vel.to_numpy()) / 100,
                np.clip(ds, -2, 2) / 2,
                np.ones(len(r)),
            ]
        ).astype(np.float32)
        assert np.all(np.diff(self.keys) > 0)

    def get(self, rows):
        code = rows.track_id.map(self.ids).fillna(0).to_numpy(dtype=np.int64)
        date = rows.origin.to_numpy(dtype="datetime64[D]").astype(int) - self.min_day + WINDOW
        output = np.zeros((len(rows), WINDOW, self.values.shape[1] + 1), dtype=np.float32)
        for i, offset in enumerate(range(-WINDOW + 1, 1)):
            day = date + offset
            key = code * self.width + day
            idx = np.searchsorted(self.keys, key)
            safe = np.minimum(idx, len(self.keys) - 1)
            match = (idx < len(self.keys)) & (self.keys[safe] == key) & (code != 0)
            output[match, i, :-1] = self.values[safe[match]]
            output[:, i, -1] = np.isin(day, self.observed_days)
        return output


def daily_sequences(all_days, target_days, scaler):
    days = all_days.set_index("origin")
    values = scaler.transform(days[DAY]).astype(np.float32)
    out = np.zeros((len(target_days), WINDOW, len(DAY) + 1), dtype=np.float32)
    for j, offset in enumerate(range(-WINDOW + 1, 1)):
        idx = days.index.get_indexer(target_days.origin + pd.Timedelta(days=offset))
        found = idx >= 0
        out[found, j, :-1] = values[idx[found]]
        out[found, j, -1] = 1
    return out


def safe_logit(p):
    return logit(np.clip(p, EPS, 1 - EPS))


def binary_calibration(scores, y):
    y = np.asarray(y, float)
    if len(y) == 0 or np.unique(y).size < 2:
        return 1.0, 0.0
    scores = np.asarray(scores, float)

    def objective(beta):
        z = np.exp(beta[0]) * scores + beta[1]
        return np.mean(np.logaddexp(0, z) - y * z) + 0.01 * (beta @ beta)

    fit = minimize(objective, np.zeros(2), method="L-BFGS-B", bounds=[(-2, 2), (-5, 5)])
    if not fit.success:
        raise RuntimeError(f"binary calibration failed: {fit.message}")
    return float(np.exp(fit.x[0])), float(fit.x[1])


def fit_binary(train, label, family, cols=DAY):
    y = train[label].to_numpy()
    if np.unique(y).size < 2:
        constant = safe_logit((y.sum() + 0.5) / (len(y) + 1))
        return lambda r: np.full(len(r), constant)
    if family == "linear":
        scaler = StandardScaler().fit(train[cols])
        model = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
        model.fit(scaler.transform(train[cols]), y)
        return lambda r: model.decision_function(scaler.transform(r[cols]))
    model = fit_binary_xgb(train, label, cols)
    return lambda r: model.predict(r[cols].to_numpy(), output_margin=True).astype(float)


def fit_binary_xgb(train, label, cols=DAY):
    """Expose the fitted estimator for native XGBoost export."""
    model = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        min_child_weight=3,
        tree_method="hist",
        n_jobs=2,
        random_state=42,
        objective="binary:logistic",
    )
    model.fit(train[cols].to_numpy(), train[label].to_numpy())
    return model


def tf_setup():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    try:
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(1)
    except RuntimeError:
        pass
    return tf


def fit_lstm_hazard(all_days, train, out):
    tf = tf_setup()
    scaler = StandardScaler().fit(train[DAY])
    x = daily_sequences(all_days, train, scaler)
    y = train.change.to_numpy(dtype=np.float32)
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(WINDOW, len(DAY) + 1)),
            tf.keras.layers.LSTM(16),
            tf.keras.layers.Dense(16, activation="tanh"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.003, clipnorm=1),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
    )
    rng = np.random.default_rng(42)
    history = []
    for epoch in range(20):
        ix = rng.permutation(len(x))
        losses = [
            float(model.train_on_batch(x[ix[i : i + 32]], y[ix[i : i + 32], None]))
            for i in range(0, len(ix), 32)
        ]
        history.append(float(np.mean(losses)))
    model.save(out / "hazard-lstm.keras")
    (out / "hazard-lstm-state.json").write_text(
        json.dumps(
            {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "features": DAY,
                "window": WINDOW,
                "epoch_batch_loss": history,
                "training_days": len(train),
                "parameters": model.count_params(),
            },
            indent=2,
        )
    )

    def score(rows):
        x = daily_sequences(all_days, rows, scaler)
        return np.asarray(model(x, training=False)).reshape(-1).astype(float)

    print("trained hazard LSTM", model.count_params(), "parameters", flush=True)
    return score


def fit_lstm_challenger(train, history, out):
    tf = tf_setup()
    group = Groups(train)
    scaler = StandardScaler().fit(train[CHALLENGER])
    x = scaler.transform(train[CHALLENGER]).astype(np.float32)
    seq = history.get(train)
    y = group.y.astype(np.float32)
    a = tf.keras.Input(shape=(WINDOW, seq.shape[-1]), name="history")
    b = tf.keras.Input(shape=(len(CHALLENGER),), name="context")
    z = tf.keras.layers.LSTM(16)(a)
    z = tf.keras.layers.Concatenate()([z, b])
    z = tf.keras.layers.Dense(16, activation="tanh")(z)
    model = tf.keras.Model([a, b], tf.keras.layers.Dense(1)(z))
    opt = tf.keras.optimizers.Adam(0.002, clipnorm=1)

    @tf.function(
        input_signature=[
            tf.TensorSpec((None, WINDOW, seq.shape[-1]), tf.float32),
            tf.TensorSpec((None, len(CHALLENGER)), tf.float32),
            tf.TensorSpec((None,), tf.float32),
            tf.TensorSpec((None,), tf.int32),
            tf.TensorSpec((), tf.int32),
        ]
    )
    def step(sequences, statics, labels, segments, count):
        with tf.GradientTape() as tape:
            logits = tf.reshape(model([sequences, statics], training=True), (-1,))
            maxima = tf.math.unsorted_segment_max(logits, segments, count)
            centered = logits - tf.gather(maxima, segments)
            totals = tf.math.unsorted_segment_sum(tf.exp(centered), segments, count)
            lp = centered - tf.math.log(tf.gather(totals, segments))
            penalty = 0.0002 * tf.add_n([tf.reduce_sum(v * v) for v in model.trainable_variables])
            loss = -tf.reduce_sum(lp * labels) / tf.cast(count, tf.float32) + penalty
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    rng = np.random.default_rng(42)
    losses = []
    bounds = np.r_[group.starts, len(train)]
    for epoch in range(12):
        perm = rng.permutation(group.n)
        batch_losses = []
        for i in range(0, len(perm), 8):
            g = perm[i : i + 8]
            ix = np.concatenate([np.arange(bounds[k], bounds[k + 1]) for k in g])
            ids = np.repeat(np.arange(len(g), dtype=np.int32), group.sizes[g])
            batch_losses.append(float(step(seq[ix], x[ix], y[ix], ids, np.int32(len(g)))))
        losses.append(float(np.mean(batch_losses)))
        print("challenger LSTM epoch", epoch + 1, "loss", round(losses[-1], 4), flush=True)
    model.save(out / "challenger-lstm.keras")
    (out / "challenger-lstm-state.json").write_text(
        json.dumps(
            {
                "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist(),
                "features": CHALLENGER,
                "window": WINDOW,
                "training_groups": group.n,
                "training_rows": len(train),
                "epoch_loss": losses,
                "parameters": model.count_params(),
            },
            indent=2,
        )
    )

    def score(rows):
        result = []
        # Limit sequence construction/prediction memory, even on full universe.
        for i in range(0, len(rows), 4096):
            r = rows.iloc[i : i + 4096]
            s = history.get(r)
            x = scaler.transform(r[CHALLENGER]).astype(np.float32)
            result.append(np.asarray(model([s, x], training=False)).reshape(-1))
        return np.concatenate(result).astype(float)

    print("trained challenger LSTM", model.count_params(), "parameters", flush=True)
    return score


def named_rows(rows):
    return rows[(rows.is_leader.eq(0)) & (rows.is_other.eq(0))].reset_index(drop=True)


def named_change_rows(rows, days):
    selected = days.loc[days.change.eq(1) & days.unknown.eq(0), "origin"]
    r = named_rows(rows[rows.origin.isin(selected)])
    if not r.groupby("origin").y.sum().eq(1).all():
        raise ValueError("Conditional training label mismatch")
    return r


def factor_probabilities(rows, day, h, u, named_p):
    """Assemble a coherent exhaustive distribution from conditional factors."""
    groups = Groups(rows)
    if len(day) != groups.n or len(h) != groups.n or len(u) != groups.n:
        raise ValueError("One hazard and unknown probability per date required")
    if not np.array_equal(day.origin.to_numpy(), rows.origin.to_numpy()[groups.starts]):
        raise ValueError("Hazard date order mismatch")
    if not (
        np.isfinite(h).all()
        and np.isfinite(u).all()
        and np.all((h >= 0) & (h <= 1))
        and np.all((u >= 0) & (u <= 1))
    ):
        raise ValueError("Invalid hazard or unknown probability")
    leader = rows.is_leader.to_numpy(dtype=bool)
    other = rows.is_other.to_numpy(dtype=bool)
    named = ~(leader | other)
    p = np.zeros(len(rows))
    hp, up = h[groups.index], u[groups.index]
    p[leader] = 1 - hp[leader]
    p[other] = (hp * up)[other]
    p[named] = (hp * (1 - up))[named] * named_p
    if not np.allclose(np.add.reduceat(p, groups.starts), 1, atol=1e-8):
        raise ValueError("Non-normalized factored probability")
    return p


def forecast_metrics(rows, p):
    group = Groups(rows)
    g = group.index
    leader = rows.is_leader.to_numpy(dtype=bool)
    other = rows.is_other.to_numpy(dtype=bool)
    y = rows.y.to_numpy()
    logp = np.log(np.clip(p, EPS, 1))
    base = group.metrics(logp)
    # Use exact p (not re-normalized after clipping).
    base["log_loss"] = -logp[y == 1]
    base["brier"] = np.add.reduceat((p - y) ** 2, group.starts)
    base["h"] = 1 - p[leader]
    base["u_mass"] = p[other]

    # Conditional top choice among non-incumbents, and among named challengers.
    def best(exclude):
        values = np.where(exclude, -np.inf, p)
        mx = np.maximum.reduceat(values, group.starts)
        return np.minimum.reduceat(
            np.where(values == mx[g], np.arange(len(p)), len(p)), group.starts
        )

    challenger = best(leader)
    named = best(leader | other)
    base["challenger_id"] = rows.track_id.to_numpy()[challenger]
    base["challenger_hit"] = y[challenger]
    base["named_id"] = rows.track_id.to_numpy()[named]
    base["named_hit"] = y[named]
    # Rank of the actual winner among named alternatives; ties resolved by candidate identity.
    actual = np.flatnonzero(y == 1)
    ap = p[actual][g]
    outranked = (~(leader | other)) & ((p > ap) | ((p == ap) & (np.arange(len(p)) < actual[g])))
    base["named_rank"] = np.add.reduceat(outranked.astype(int), group.starts) + 1
    base["named_change"] = base.changed.eq(1) & base.other_winner.eq(0)
    return base


def policy(day, threshold):
    alert = day.h.ge(threshold)
    changed = day.changed.eq(1)
    named = day.named_change
    # Alert proposes best conditional outcome, including OTHER if dominant.
    hit = np.where(alert, day.challenger_hit, 1 - day.changed)
    correct_named = alert & changed & named & day.challenger_hit.eq(1)
    tp = int((alert & changed).sum())
    fp = int((alert & ~changed).sum())
    return {
        "threshold": float(threshold),
        "alerts": int(alert.sum()),
        "change_alerts": tp,
        "false_alerts": fp,
        "false_alarm_rate": fp / max(1, int((~changed).sum())),
        "change_recall": tp / max(1, int(changed.sum())),
        "alert_precision": tp / max(1, int(alert.sum())),
        "changed_hits": int((alert & changed & day.challenger_hit.eq(1)).sum()),
        "named_changed_hits": int(correct_named.sum()),
        "other_changed_hits": int(
            (alert & changed & day.other_winner.eq(1) & day.challenger_hit.eq(1)).sum()
        ),
        "accuracy": float(np.mean(hit)),
    }


def select_threshold(day):
    choices = [policy(day, t) for t in [*np.arange(0.05, 0.801, 0.025), 1.01]]
    eligible = [a for a in choices if a["false_alarm_rate"] <= 0.20]
    return max(
        eligible, key=lambda x: (x["named_changed_hits"], -x["false_alerts"], x["threshold"])
    )


def summarize(day):
    changed = day[day.changed.eq(1)]
    named = day[day.named_change]
    h = np.clip(day.h, EPS, 1 - EPS)
    y = day.changed.to_numpy()
    return {
        "days": len(day),
        "changed_days": len(changed),
        "named_change_days": len(named),
        "other_change_days": int(changed.other_winner.sum()),
        "log_loss": float(day.log_loss.mean()),
        "brier": float(day.brier.mean()),
        "accuracy": float(day.top1.mean()),
        "changed_log_loss": float(changed.log_loss.mean()),
        "argmax_changed_hits": int(changed.top1.sum()),
        "argmax_named_hits": int(named.top1.sum()),
        "conditional_challenger_hits": int(changed.challenger_hit.sum()),
        "conditional_named_hits": int(named.named_hit.sum()),
        "conditional_named_top3": int(named.named_rank.le(3).sum()),
        "hazard_log_loss": float(np.mean(-y * np.log(h) - (1 - y) * np.log(1 - h))),
        "hazard_brier": float(np.mean((h - y) ** 2)),
        "hazard_auroc": float(roc_auc_score(y, h)) if len(np.unique(y)) > 1 else None,
        "hazard_ap": float(average_precision_score(y, h)) if len(np.unique(y)) > 1 else None,
    }


def run(path, output, cutoffs, previous=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = normalize_chart(pd.read_csv(path))
    pool, all_days = augment_context(candidate_features(raw), raw)
    history = CandidateHistory(raw)
    names = ["train", "calibration", "validation", "test"]
    rows = {}
    day = {}
    prior = pd.Timestamp.min
    for name, cut in zip(names, cutoffs, strict=True):
        boundary = pd.Timestamp(cut)
        rows[name] = pool[(pool.target > prior) & (pool.target <= boundary)].reset_index(drop=True)
        day[name] = all_days[(all_days.target > prior) & (all_days.target <= boundary)].reset_index(
            drop=True
        )
        prior = boundary
    del pool, raw
    print(
        {
            k: {
                "days": len(day[k]),
                "change": int(day[k].change.sum()),
                "other": int(day[k].unknown.sum()),
                "rows": len(rows[k]),
            }
            for k in names
        },
        flush=True,
    )
    train = day["train"]
    cal = day["calibration"]
    chtrain = named_change_rows(rows["train"], train)
    chcal = named_change_rows(rows["calibration"], cal)
    ch_eval = {k: named_rows(rows[k]) for k in ["validation", "test"]}
    changed_train = train[train.change.eq(1)]
    changed_cal = cal[cal.change.eq(1)]
    unknown_model = fit_binary(changed_train, "unknown", "linear")
    ua, ub = binary_calibration(unknown_model(changed_cal), changed_cal.unknown)
    unknown = {k: expit(ua * unknown_model(day[k]) + ub) for k in ch_eval}
    probability = {k: {} for k in ch_eval}
    calibrations = {}
    baseprior = fit_baseline(rows["train"])
    # Re-use prior evolutionary persistence distribution, separately calibrated.
    bt = calibration(
        baseline_scores(rows["calibration"], Groups(rows["calibration"]), baseprior),
        Groups(rows["calibration"]),
    )
    for k in ch_eval:
        group = Groups(rows[k])
        probability[k]["persistence_prior"] = np.exp(
            group.logp(bt * baseline_scores(rows[k], group, baseprior))
        )
    if previous:
        prev = Path(previous)
        for k in ch_eval:
            f = prev / f"selected-probabilities-{k}.csv.gz"
            if k == "test" and not f.exists():
                f = prev / "selected-probabilities.csv.gz"
            if not f.exists():
                continue
            prev_df = pd.read_csv(f, parse_dates=["origin"])
            join = rows[k][["origin", "track_id"]].merge(
                prev_df[["origin", "track_id", "probability"]],
                on=["origin", "track_id"],
                how="left",
                validate="one_to_one",
            )
            if join.probability.isna().any():
                raise ValueError("Previous forecast candidates differ")
            probability[k]["previous_evolution"] = join.probability.to_numpy()
    for family in ["linear", "xgb", "lstm"]:
        print("training", family, flush=True)
        if family == "lstm":
            hscore = fit_lstm_hazard(all_days, train, output)
            rscore = fit_lstm_challenger(chtrain, history, output)
        else:
            hscore = fit_binary(train, "change", family)
            rscore = fit_variant(chtrain, Groups(chtrain), family, CHALLENGER)
        ha, hb = binary_calibration(hscore(cal), cal.change)
        rt = calibration(rscore(chcal), Groups(chcal))
        calibrations[family] = {
            "hazard_slope": ha,
            "hazard_intercept": hb,
            "named_temperature": rt,
            "unknown_slope": ua,
            "unknown_intercept": ub,
        }
        for k in ch_eval:
            h = expit(ha * hscore(day[k]) + hb)
            rn = np.exp(Groups(ch_eval[k]).logp(rt * rscore(ch_eval[k])))
            probability[k][family] = factor_probabilities(rows[k], day[k], h, unknown[k], rn)
        print(
            family,
            "val",
            summarize(forecast_metrics(rows["validation"], probability["validation"][family])),
            flush=True,
        )
    for k in ch_eval:
        for w in [0.25, 0.50, 0.75]:
            probability[k][f"ensemble_{int(w * 100)}lstm"] = (1 - w) * probability[k][
                "xgb"
            ] + w * probability[k]["lstm"]
    val = {m: forecast_metrics(rows["validation"], p) for m, p in probability["validation"].items()}
    test = {m: forecast_metrics(rows["test"], p) for m, p in probability["test"].items()}
    # Scientific probability choice and alert choice frozen from validation, excluding
    # old forecast lacking a matching validation candidate-probability table.
    selected = min(val, key=lambda m: val[m].log_loss.mean())
    vp = {m: select_threshold(d) for m, d in val.items()}
    alert = min(
        vp,
        key=lambda m: (
            -vp[m]["named_changed_hits"],
            vp[m]["false_alerts"],
            -vp[m]["threshold"],
            val[m].log_loss.mean(),
        ),
    )
    result = []
    for m, d in test.items():
        item = {"model": m, **summarize(d)}
        if m in val:
            item["validation_nll"] = float(val[m].log_loss.mean())
            item.update({"val_" + k: v for k, v in vp[m].items()})
            item.update({"alert_" + k: v for k, v in policy(d, vp[m]["threshold"]).items()})
        result.append(item)
    pd.DataFrame(result).to_csv(output / "scores.csv", index=False)
    for k, metrics in [("validation", val), ("test", test)]:
        pd.concat([d.assign(model=m) for m, d in metrics.items()], ignore_index=True).to_csv(
            output / f"{k}-daily.csv", index=False
        )
        for m in set([selected, alert, "xgb", "lstm", "persistence_prior"]):
            r = rows[k][
                ["origin", "target", "track_id", "age", "rank", "is_leader", "is_other", "y"]
            ].copy()
            r["probability"] = probability[k][m]
            r.to_csv(output / f"{k}-{m}-probabilities.csv.gz", index=False, compression="gzip")
    report = {
        "input": str(path),
        "cutoffs": list(cutoffs),
        "sequence_days": WINDOW,
        "selected_probability": selected,
        "selected_alert": alert,
        "selected_probability_test": summarize(test[selected]),
        "selected_alert_validation": vp[alert],
        "selected_alert_test": policy(test[alert], vp[alert]["threshold"]),
        "selected_alert_model_metrics": summarize(test[alert]),
        "calibrations": calibrations,
        "results": result,
        "training": {
            "days": len(train),
            "changed": int(train.change.sum()),
            "named_change": int(train.change.sum() - train.unknown.sum()),
            "unknown": int(train.unknown.sum()),
        },
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(
        "SELECTED",
        selected,
        "ALERT",
        alert,
        "TEST",
        report["selected_probability_test"],
        "ALERT TEST",
        report["selected_alert_test"],
        flush=True,
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--cutoffs", nargs=4, required=True)
    parser.add_argument(
        "--previous", help="Evolution output directory (optional held-out comparator)"
    )
    args = parser.parse_args()
    run(args.input, args.output, args.cutoffs, args.previous)


if __name__ == "__main__":
    main()
