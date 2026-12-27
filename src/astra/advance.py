"""Two-chart-day forecasting for pre-midnight release-market decisions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from .data import normalize_chart
from .evolution import Groups, calibration, candidate_features, fit_variant
from .transition import (
    CHALLENGER,
    augment_context,
    binary_calibration,
    factor_probabilities,
    fit_binary,
    forecast_metrics,
    named_change_rows,
    named_rows,
    summarize,
)


def relabel(pool, raw, horizon=2):
    """Origin-only existing features with independently relabeled future target."""
    p = pool.copy()
    p["target"] = p.origin + pd.Timedelta(days=horizon)
    truth = raw[raw["rank"].eq(1)].set_index("date").track_id
    p = p[p.target.isin(truth.index)].copy()
    p["winner"] = p.target.map(truth)
    p["y"] = (p.track_id.eq(p.winner) & p.is_other.eq(0)).astype(int)
    represented = p.groupby("origin").y.transform("sum")
    p.loc[p.is_other.eq(1), "y"] = 1 - represented[p.is_other.eq(1)]
    p = p.reset_index(drop=True)
    if not p.groupby("origin").y.sum().eq(1).all():
        raise ValueError("Invalid horizon labels")
    return p


def run(path, output, cutoffs):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    raw = normalize_chart(pd.read_csv(path))
    print("building two-day origin features", flush=True)
    pool, days = augment_context(relabel(candidate_features(raw), raw), raw)
    R = {}
    D = {}
    prior = pd.Timestamp.min
    for k, cut in zip(["train", "cal", "val", "test"], cutoffs, strict=True):
        cut = pd.Timestamp(cut)
        R[k] = pool[pool.target.gt(prior) & pool.target.le(cut)].reset_index(drop=True)
        D[k] = days[days.target.gt(prior) & days.target.le(cut)].reset_index(drop=True)
        prior = cut
    del pool, raw
    print(
        {k: (len(v), int(v.change.sum()), int(v.unknown.sum())) for k, v in D.items()}, flush=True
    )
    # Friday conditional unseen prior, estimated on training changes only.
    ch = D["train"].query("change == 1").copy()
    overall = (ch.unknown.sum() + 2) / (len(ch) + 4)
    tab = ch.groupby(ch.target.dt.dayofweek.eq(4)).unknown.agg(["sum", "size"])
    q = (tab["sum"] + 4 * overall) / (tab["size"] + 4)
    U = {k: v.target.dt.dayofweek.eq(4).map(q).fillna(overall).to_numpy() for k, v in D.items()}
    C = {k: named_change_rows(R[k], D[k]) for k in R}
    named = {k: named_rows(R[k]) for k in ["val", "test"]}
    by = {}
    probs = {}
    for m in ["linear", "xgb"]:
        hs = fit_binary(D["train"], "change", m)
        a, b = binary_calibration(hs(D["cal"]), D["cal"].change)
        rs = fit_variant(C["train"], Groups(C["train"]), m, CHALLENGER)
        t = calibration(rs(C["cal"]), Groups(C["cal"]))
        by[m] = {}
        probs[m] = {}
        for k in named:
            h = expit(a * hs(D[k]) + b)
            rn = np.exp(Groups(named[k]).logp(t * rs(named[k])))
            p = factor_probabilities(R[k], D[k], h, U[k], rn)
            probs[m][k] = p
            by[m][k] = summarize(forecast_metrics(R[k], p))
        print(m, by[m]["val"], flush=True)
    selected = min(by, key=lambda m: by[m]["val"]["log_loss"])
    for k in named:
        f = R[k][
            ["origin", "target", "track_id", "rank", "age", "is_leader", "is_other", "y"]
        ].copy()
        f["probability"] = probs[selected][k]
        f.to_csv(out / f"{k}-probabilities.csv.gz", index=False)
    report = {"horizon": 2, "selected": selected, "cutoffs": cutoffs, "scores": by}
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("selected", selected, by[selected]["test"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("chart")
    p.add_argument("output")
    p.add_argument("--cutoffs", nargs=4, required=True)
    a = p.parse_args()
    run(a.chart, a.output, a.cutoffs)


if __name__ == "__main__":
    main()
