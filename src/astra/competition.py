"""Independent vulnerability and rank-prior challenger experiments."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data import normalize_chart
from .evolution import Groups, calibration, candidate_features, fit_variant
from .transition import (
    CHALLENGER,
    DAY,
    EPS,
    augment_context,
    binary_calibration,
    factor_probabilities,
    fit_binary,
    forecast_metrics,
    named_change_rows,
    named_rows,
    policy,
    summarize,
)

PRESSURE = [
    "close_05",
    "close_15",
    "cross1",
    "cross3",
    "top5_share",
    "gap2_d1",
    "gap2_d3",
    "gap2_history1",
    "gap2_history3",
    "turnover7",
    "turnover28",
    "debut_top20",
    "debut_top50",
    "gap_accel",
    "target_fri",
    "target_sat",
]
COMPACT = [
    "gap2",
    "gap3",
    "leader_delta1",
    "leader_delta3",
    "r2_relative_delta1",
    "r2_relative_delta3",
    "best_projected_gap1",
    "reign",
    "target_fri",
    "target_sat",
    "target_christmas",
    "turnover7",
    "gap2_d1",
    "gap2_history1",
]
RANK_FEATURES = [
    "is_current",
    "log_age",
    "log_gap_leader",
    "relative_delta1",
    "relative_delta3",
    "projected_gap1",
    "projected_gap3",
    "gap_acceleration",
    "share_volatility_7",
    "log_streak",
    "log_tenure",
    "asym_vbrd_lhc",
    "year_seen",
    "year_share",
    "lead_days7",
    "lead_days30",
    "credit_breadth",
    "credit_share",
    "same_credit",
]


def enrich(pool, days, raw):
    """All features available on origin date; labels have no role in construction."""
    pool = pool.copy()
    days = days.copy()
    pool["gap_acceleration"] = pool.relative_delta1 - pool.relative_delta3 / 3
    # Exact credited string on date of last observation, not a future artist ID mapping.
    credits = raw[["track_id", "date", "artist_names"]].copy()
    credits["last_date"] = credits.pop("date")
    pool["last_date"] = pool.origin - pd.to_timedelta(pool.age, unit="D")
    pool = pool.merge(credits, on=["track_id", "last_date"], how="left", validate="many_to_one")
    daily = raw.copy()
    daily["share"] = daily.streams / daily.groupby("date").streams.transform("sum").clip(lower=1)
    strength = (
        daily.groupby(["date", "artist_names"])
        .agg(
            credit_breadth=("track_id", "size"),
            credit_share=("share", "sum"),
        )
        .reset_index()
        .rename(columns={"date": "origin"})
    )
    pool = pool.merge(strength, on=["origin", "artist_names"], how="left", validate="many_to_one")
    pool[["credit_breadth", "credit_share"]] = pool[["credit_breadth", "credit_share"]].fillna(0)
    pool["credit_breadth"] = np.log1p(pool.credit_breadth)
    lead = raw[raw["rank"].eq(1)].set_index("date")
    pool["same_credit"] = pool.artist_names.eq(pool.origin.map(lead.artist_names)).astype(int)
    orig = pool.origin
    ids = pool.track_id
    count = np.zeros(len(pool), dtype=np.int16)
    for lag in range(30):
        count += ids.eq((orig - pd.Timedelta(days=lag)).map(lead.track_id)).to_numpy(np.int16)
        if lag == 6:
            pool["lead_days7"] = count.copy()
    pool["lead_days30"] = count
    pool = pool.drop(columns=["last_date", "artist_names"])
    pool = pool.sort_values(["origin", "track_id"]).reset_index(drop=True)
    current = pool[pool.is_current.eq(1) & pool["rank"].between(2, 20)].copy()
    for key, mask in {
        "close_05": current.log_gap_leader.lt(0.05),
        "close_15": current.log_gap_leader.lt(0.15),
        "cross1": current.projected_gap1.lt(0),
        "cross3": current.projected_gap3.lt(0),
    }.items():
        days[key] = days.origin.map(current[mask].groupby("origin").size()).fillna(0)
    shares = daily[daily["rank"].between(2, 5)].groupby("date").share.sum()
    days["top5_share"] = days.origin.map(shares).fillna(0)
    indexed = days.set_index("origin")
    for lag in [1, 3]:
        old = (days.origin - pd.Timedelta(days=lag)).map(indexed.gap2)
        days[f"gap2_history{lag}"] = old.notna().astype(int)
        days[f"gap2_d{lag}"] = (days.gap2 - old).fillna(0)
    days["gap_accel"] = days.gap2_d1 - days.gap2_d3 / 3
    # Previous changes are observable from raw consecutive chart leaders, independent of
    # availability of tomorrow's chart.
    lead = lead.sort_index()
    contiguous = lead.index.to_series().diff().dt.days.eq(1)
    change = lead.track_id.ne(lead.track_id.shift()).astype(float).where(contiguous)
    for window in [7, 28]:
        days[f"turnover{window}"] = days.origin.map(
            change.rolling(f"{window}D", min_periods=1).mean()
        ).fillna(0)
    first = daily.sort_values("date").groupby("track_id").cumcount().eq(0)
    for depth in [20, 50]:
        counts = daily[first & daily["rank"].le(depth)].groupby("date").size()
        days[f"debut_top{depth}"] = days.origin.map(counts).fillna(0)
    days["target_fri"] = days.target.dt.dayofweek.eq(4).astype(int)
    days["target_sat"] = days.target.dt.dayofweek.eq(5).astype(int)
    assert np.isfinite(days[DAY + PRESSURE].to_numpy()).all()
    assert np.isfinite(pool[RANK_FEATURES].to_numpy()).all()
    return pool, days


def rank_scores(rows):
    rank = rows["rank"].to_numpy(float)
    effective = rank + rows.depth.to_numpy(float) * rows.is_current.eq(0).to_numpy()
    return -2 * np.log(np.maximum(effective, 1))


def projected_scores(rows):
    # Bounded momentum correction to strong present-rank prior.
    delta = 0.65 * rows.relative_delta1.to_numpy() + 0.35 * rows.relative_delta3.to_numpy() / 3
    return rank_scores(rows) + 6 * np.clip(delta, -0.5, 0.5) * rows.is_current.to_numpy()


def proxy_rows(train_rows, raw):
    """Use tomorrow's highest-ranked known rival even if incumbent wins. Training only."""
    r = named_rows(train_rows)
    future = raw[["track_id", "date", "rank"]].rename(
        columns={"date": "target", "rank": "next_rank"}
    )
    r = r.merge(future, on=["target", "track_id"], how="left", validate="many_to_one")
    best = r.groupby("origin").next_rank.transform("min")
    r = r[best.notna()].copy()
    r["y"] = r.next_rank.eq(best[best.notna()]).astype(int)
    r = r.drop(columns="next_rank").sort_values(["origin", "track_id"]).reset_index(drop=True)
    assert r.groupby("origin").y.sum().eq(1).all()
    return r


def fit_residual(rows, prior, ridge):
    """Shrink conditional softmax toward a fixed (or auxiliary learned) log-score."""
    group = Groups(rows)
    scaler = StandardScaler().fit(rows[RANK_FEATURES])
    x = np.clip(scaler.transform(rows[RANK_FEATURES]), -8, 8)
    offset = np.asarray(prior(rows), float)

    def obj(b):
        loss, grad = group.objective(offset + x @ b)
        return loss + ridge * (b @ b) / 2, x.T @ grad + ridge * b

    fit = minimize(
        obj,
        np.zeros(x.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-9},
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return lambda r: prior(r) + np.clip(scaler.transform(r[RANK_FEATURES]), -8, 8) @ fit.x


def hazard_metrics(day, h):
    y = day.change.to_numpy()
    h = np.clip(h, EPS, 1 - EPS)
    return {
        "nll": float(np.mean(-y * np.log(h) - (1 - y) * np.log1p(-h))),
        "brier": float(np.mean((h - y) ** 2)),
        "auc": float(roc_auc_score(y, h)),
        "ap": float(average_precision_score(y, h)),
    }


def alert_metrics(day, h, t):
    y = day.change.to_numpy(bool)
    a = h >= t
    tp, fp = int((a & y).sum()), int((a & ~y).sum())
    return {
        "threshold": float(t),
        "alerts": int(a.sum()),
        "true": tp,
        "false": fp,
        "recall": tp / max(1, y.sum()),
        "fpr": fp / max(1, (~y).sum()),
        "precision": tp / max(1, a.sum()),
    }


def alert_threshold(day, h, budget):
    # Each achievable operating point, only on validation.
    candidates = [alert_metrics(day, h, t) for t in np.r_[np.unique(h), 1.01]]
    return max(
        (v for v in candidates if v["fpr"] <= budget),
        key=lambda v: (v["true"], -v["false"], v["threshold"]),
    )


def rank_metrics(rows, p):
    g = Groups(rows)
    ix = np.flatnonzero(g.y)
    if len(ix) != g.n:
        raise ValueError("Exactly one known rival target required per group")
    target = p[ix][g.index]
    ranks = 1 + np.add.reduceat(
        ((p > target) | ((p == target) & (np.arange(len(p)) < ix[g.index]))).astype(int), g.starts
    )
    return {
        "days": g.n,
        "nll": float(-np.log(np.clip(p[ix], EPS, 1)).mean()),
        "top1": int((ranks == 1).sum()),
        "top3": int((ranks <= 3).sum()),
        "mrr": float(np.mean(1 / ranks)),
    }


def run(path, output, cutoffs, previous):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    raw = normalize_chart(pd.read_csv(path))
    print("Building causal features", flush=True)
    pool, all_day = enrich(*augment_context(candidate_features(raw), raw), raw)
    R, D = {}, {}
    prior = pd.Timestamp.min
    for k, cut in zip(["train", "cal", "val", "test"], cutoffs, strict=True):
        cut = pd.Timestamp(cut)
        R[k] = pool[pool.target.gt(prior) & pool.target.le(cut)].reset_index(drop=True)
        D[k] = all_day[all_day.target.gt(prior) & all_day.target.le(cut)].reset_index(drop=True)
        prior = cut
    del pool, all_day
    print("splits", {k: (len(v), int(v.change.sum())) for k, v in D.items()}, flush=True)
    H, HC = {k: {} for k in ["val", "test"]}, {}
    for name, family, cols in [
        ("v1_linear", "linear", DAY),
        ("v1_xgb", "xgb", DAY),
        ("compact", "linear", COMPACT),
        ("pressure_linear", "linear", DAY + PRESSURE),
        ("pressure_xgb", "xgb", DAY + PRESSURE),
    ]:
        model = fit_binary(D["train"], "change", family, cols)
        a, b = binary_calibration(model(D["cal"]), D["cal"].change)
        HC[name] = [a, b]
        for k in H:
            H[k][name] = expit(a * model(D[k]) + b)
    for k in H:
        H[k]["xgb_blend"] = 0.5 * (H[k]["v1_xgb"] + H[k]["pressure_xgb"])
    hv = {m: hazard_metrics(D["val"], h) for m, h in H["val"].items()}
    ht = {m: hazard_metrics(D["test"], h) for m, h in H["test"].items()}
    hselect = min(hv, key=lambda m: hv[m]["nll"])
    operating = {}
    for cap in [0.05, 0.10, 0.20]:
        choices = {m: alert_threshold(D["val"], h, cap) for m, h in H["val"].items()}
        winner = max(
            choices, key=lambda m: (choices[m]["true"], -choices[m]["false"], -hv[m]["nll"])
        )
        operating[str(cap)] = {
            "selected": winner,
            "validation": choices,
            "test": {
                m: alert_metrics(D["test"], H["test"][m], v["threshold"])
                for m, v in choices.items()
            },
        }
    print("hazard selected", hselect, "alert selected", operating["0.2"]["selected"], flush=True)
    N = {k: named_rows(R[k]) for k in ["val", "test"]}
    C = {k: named_change_rows(R[k], D[k]) for k in D}
    proxy = proxy_rows(R["train"], raw)
    del raw
    print(
        "rank supervised groups", Groups(C["train"]).n, "proxy groups", Groups(proxy).n, flush=True
    )
    rp = fit_residual(C["train"], rank_scores, 0.15)
    aux = fit_residual(proxy, rank_scores, 0.08)
    fine = fit_residual(C["train"], aux, 0.25)
    print("residual models trained", flush=True)
    scorers = {
        "rank2": rank_scores,
        "projection": projected_scores,
        "v1_linear": fit_variant(C["train"], Groups(C["train"]), "linear", CHALLENGER),
        "v1_xgb": fit_variant(C["train"], Groups(C["train"]), "xgb", CHALLENGER),
        "rank_residual": rp,
        "proxy": aux,
        "proxy_finetune": fine,
    }
    P = {k: {} for k in N}
    RC = {}
    for name, score in scorers.items():
        t = calibration(np.asarray(score(C["cal"])), Groups(C["cal"]))
        RC[name] = t
        for k in P:
            P[k][name] = np.exp(Groups(N[k]).logp(t * np.asarray(score(N[k]))))
    for k in P:
        P[k]["proxy_blend"] = 0.5 * (P[k]["rank2"] + P[k]["proxy_finetune"])

    def rm(k):
        ix = N[k].origin.isin(C[k].origin)
        return {m: rank_metrics(C[k], p[ix]) for m, p in P[k].items()}

    rv, rt = rm("val"), rm("test")
    rselect = min(rv, key=lambda m: rv[m]["nll"])
    print("rank selected", rselect, rv[rselect], rt[rselect], flush=True)
    # Unknown stage kept identical to v1.
    ch_train, ch_cal = D["train"].query("change == 1"), D["cal"].query("change == 1")
    uscore = fit_binary(ch_train, "unknown", "linear")
    a, b = binary_calibration(uscore(ch_cal), ch_cal.unknown)
    alert_name = operating["0.2"]["selected"]
    threshold = operating["0.2"]["validation"][alert_name]["threshold"]
    report = {
        "cutoffs": cutoffs,
        "hazard": {
            "selected": hselect,
            "val": hv,
            "test": ht,
            "operating_points": operating,
            "calibration": HC,
        },
        "rank": {
            "selected": rselect,
            "val": rv,
            "test": rt,
            "calibration": RC,
            "proxy_groups": Groups(proxy).n,
            "named_train_groups": Groups(C["train"]).n,
        },
        "combined": {},
        "same_alerts": {},
        "previous": {},
    }
    for k in ["val", "test"]:
        u = expit(a * uscore(D[k]) + b)
        h = H[k][hselect]
        ha = H[k][alert_name]
        ds = D[k][["origin", "target", "change", "unknown"]].copy()
        for name, values in H[k].items():
            ds["hazard_" + name] = values
        ds.to_csv(output / f"{k}-hazard.csv", index=False)
        detail = R[k][
            ["origin", "target", "track_id", "rank", "age", "is_leader", "is_other", "y"]
        ].copy()
        p = factor_probabilities(R[k], D[k], h, u, P[k][rselect])
        detail["probability"] = p
        detail.to_csv(output / f"{k}-selected-probabilities.csv.gz", index=False)
        report["combined"][k] = summarize(forecast_metrics(R[k], p))
        alert = ha >= threshold
        report["same_alerts"][k] = {}
        daily = []
        for m, rn in P[k].items():
            prob = factor_probabilities(R[k], D[k], ha, u, rn)
            d = forecast_metrics(R[k], prob)
            d["h"] = ha  # retain exact hazard at observed threshold boundary
            named_hits = int((alert & d.named_hit.eq(1) & d.named_change).sum())
            report["same_alerts"][k][m] = {
                **policy(d, threshold),
                "forced_named_hits": named_hits,
            }
            daily.append(d.assign(model=m, alert=alert))
        pd.concat(daily, ignore_index=True).to_csv(output / f"{k}-rank-daily.csv", index=False)
        # Match fixed prior selected v1 probability on exact candidate identities.
        oldname = "validation" if k == "val" else "test"
        prev = Path(previous)
        s = json.loads((prev / "summary.json").read_text())
        for m in [s["selected_probability"], "persistence_prior"]:
            old = pd.read_csv(prev / f"{oldname}-{m}-probabilities.csv.gz", parse_dates=["origin"])
            j = R[k][["origin", "track_id"]].merge(
                old[["origin", "track_id", "probability"]],
                on=["origin", "track_id"],
                validate="one_to_one",
                how="left",
            )
            assert j.probability.notna().all()
            report["previous"][f"{k}_{m}"] = summarize(
                forecast_metrics(R[k], j.probability.to_numpy())
            )
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("selected combined", report["combined"]["test"], flush=True)
    print("selected alerts", report["same_alerts"]["test"][rselect], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--cutoffs", nargs=4, required=True)
    p.add_argument("--previous", required=True)
    a = p.parse_args()
    run(a.input, a.output, a.cutoffs, a.previous)


if __name__ == "__main__":
    main()
