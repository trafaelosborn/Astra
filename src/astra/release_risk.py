"""Audit unseen chart leaders and a smoothed weekday release-risk benchmark."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import normalize_chart
from .evolution import Groups
from .transition import EPS, factor_probabilities, forecast_metrics, summarize


def label_days(raw):
    """Truth-only labels for observed adjacent dates; no release-date inference."""
    observed = raw.sort_values(["track_id", "date"]).copy()
    observed["last_seen"] = observed.groupby("track_id").date.shift()
    lead = observed[observed["rank"].eq(1)].sort_values("date").copy()
    lead["origin"] = lead.date - pd.Timedelta(days=1)
    lead["change"] = lead.track_id.ne(lead.track_id.shift())
    adjacent = lead.date.diff().dt.days.eq(1)
    lead = lead[adjacent].rename(columns={"date": "target"}).reset_index(drop=True)
    lead["first_observed"] = lead.last_seen.isna()
    lead["unknown"] = lead.first_observed | (lead.target - lead.last_seen).dt.days.gt(31)
    lead["friday"] = lead.target.dt.dayofweek.eq(4)
    lead["unknown"] &= lead.change
    return lead


def train_prior(train, stratified):
    """Beta(2,2) shrinkage toward broad uncertainty, fitted on changed days only."""
    changed = train[train.change]
    overall = (changed.unknown.sum() + 2) / (len(changed) + 4)
    if not stratified:
        return lambda day: np.full(len(day), overall)
    # Share a global prior with the two calendar strata.
    groups = changed.groupby("friday").unknown.agg(["sum", "size"])
    probs = (groups["sum"] + 4 * overall) / (groups["size"] + 4)
    return lambda day: day.friday.map(probs).fillna(overall).to_numpy(float)


def metrics(y, score):
    score = np.clip(score, EPS, 1 - EPS)
    y = np.asarray(y, float)
    return {
        "n": len(y),
        "nll": float(np.mean(-y * np.log(score) - (1 - y) * np.log1p(-score))),
        "brier": float(np.mean((y - score) ** 2)),
    }


def replace_unknown(rows, p, unknown):
    """Replace the conditional unseen probability; preserve hazard and named ordering."""
    groups = Groups(rows)
    leader = rows.is_leader.to_numpy(bool)
    other = rows.is_other.to_numpy(bool)
    named = ~(leader | other)
    h = 1 - p[leader]
    mass = np.add.reduceat(np.where(named, p, 0), groups.starts)
    if np.any(mass <= 0):
        raise ValueError("Named probability mass must be positive")
    rn = p[named] / mass[groups.index[named]]
    return factor_probabilities(rows, rows.loc[leader, ["origin"]], h, unknown, rn)


def adjusted_replay(dest, split, score):
    """Supplemental replay of the selected competition distribution, not new tuning."""
    result = {}
    for k in ["val", "test"]:
        rows = pd.read_csv(
            dest / f"{k}-selected-probabilities.csv.gz", parse_dates=["origin", "target"]
        )
        rows["is_current"] = (rows.age.eq(0) & rows.is_other.eq(0)).astype(int)
        day = split[k].set_index("origin")
        origins = rows.loc[rows.is_leader.eq(1), "origin"]
        u = score(day.loc[origins])
        rows["winner"] = rows.origin.map(rows.loc[rows.y.eq(1)].set_index("origin").track_id)
        p = rows.probability.to_numpy()
        adjusted = replace_unknown(rows, p, u)
        result[k] = {
            "before": summarize(forecast_metrics(rows, p)),
            "after": summarize(forecast_metrics(rows, adjusted)),
        }
        rows.drop(columns=["is_current", "winner"]).assign(probability=adjusted).to_csv(
            dest / f"{k}-release-adjusted-probabilities.csv.gz", index=False
        )
    return result


def run(path, output, cutoffs, previous):
    days = label_days(normalize_chart(pd.read_csv(path)))
    split = {}
    prior = pd.Timestamp.min
    for name, cutoff in zip(["train", "cal", "val", "test"], cutoffs, strict=True):
        cut = pd.Timestamp(cutoff)
        split[name] = days[days.target.gt(prior) & days.target.le(cut)]
        prior = cut
    scores = {
        "constant": train_prior(split["train"], False),
        "friday": train_prior(split["train"], True),
    }
    res = {"cutoffs": cutoffs, "splits": {}, "model_scores": {}}
    prev = Path(previous)
    selected = json.loads((prev / "summary.json").read_text())["selected_probability"]
    for k in split:
        d = split[k]
        c = d[d.change]
        u = c[c.unknown]
        res["splits"][k] = {
            "days": len(d),
            "changes": len(c),
            "unseen": len(u),
            "first_observed": int(u.first_observed.sum()),
            "unseen_friday": int(u.friday.sum()),
            "friday_changes": int(c.friday.sum()),
        }
        if k not in ["val", "test"]:
            continue
        metrics_by = {name: metrics(c.unknown, score(c)) for name, score in scores.items()}
        daily = pd.read_csv(
            prev / ("validation-daily.csv" if k == "val" else "test-daily.csv"),
            parse_dates=["target"],
        )
        v1 = daily[daily.model.eq(selected)][["target", "h", "u_mass", "other_winner", "changed"]]
        joined = c.merge(v1, on="target", validate="one_to_one", how="left")
        assert joined.h.notna().all() and joined.changed.eq(1).all()
        assert joined.unknown.eq(joined.other_winner.astype(bool)).all()
        metrics_by["v1"] = metrics(joined.unknown, joined.u_mass.to_numpy() / joined.h.to_numpy())
        res["model_scores"][k] = metrics_by
    res["selected"] = min(
        res["model_scores"]["val"], key=lambda m: res["model_scores"]["val"][m]["nll"]
    )
    dest = Path(output)
    dest.mkdir(parents=True, exist_ok=True)
    if res["selected"] in scores and (dest / "test-selected-probabilities.csv.gz").exists():
        res["adjusted_competition"] = adjusted_replay(dest, split, scores[res["selected"]])
    (dest / "release-risk.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    split["test"][split["test"].unknown][
        [
            "target",
            "track_id",
            "track_name",
            "artist_names",
            "last_seen",
            "first_observed",
            "friday",
        ]
    ].to_csv(dest / "unseen-leaders.csv", index=False)
    print(json.dumps(res, indent=2))
    return res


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
