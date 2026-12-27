"""Post-hoc robustness checks. These do not feed into parameter selection."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from astra.launch import group_scores

ROOT = Path("data/album-study")


def paired(days, unique):
    diff = days.dynamic_log - days.singles
    keep = ~days.index.astype(str).isin(["2025-04-18", "2025-05-16"])
    out = {
        "dates": len(days),
        "better": int(diff.lt(0).sum()),
        "worse": int(diff.gt(0).sum()),
        "mean_new_minus_old": diff.mean(),
        "without_two_wallen_dates": diff[keep].mean() if keep.any() else None,
        "without_april_18": diff[days.index.astype(str) != "2025-04-18"].mean(),
    }
    if unique:
        # Short release weeks can be dependent. Describe influence only.
        out["largest_gain_date"] = str(diff.idxmin())
        out["largest_loss_date"] = str(diff.idxmax())
    return out


def detail(h):
    path = ROOT / f"h{h}"
    daily = pd.read_csv(path / "daily.csv")
    forecasts = pd.read_csv(path / "forecasts.csv.gz", low_memory=False)
    test = daily[daily.split.eq("test")]
    old = test[test.model.eq("singles")]
    new = test[test.model.eq("dynamic_log")]
    assert old.target.tolist() == new.target.tolist()
    labels = pd.read_csv(path / "candidates.csv.gz", low_memory=False)
    joined = forecasts[forecasts.is_release.eq(1)].merge(
        labels[
            [
                "candidate_id",
                "target",
                "matched_rank",
                "kind",
                "position",
                "guest_keys",
                "album_artist",
                "album_id",
                "group_id",
                "bonus_log",
                "score_log",
                "attention",
                "lead",
            ]
        ],
        on=["target", "candidate_id"],
        validate="many_to_one",
    )
    rows = []
    for (date, model), g in joined.groupby(["target", "model"]):
        best = g[g.matched_rank.gt(0)].sort_values("matched_rank")
        top = g.nlargest(2, "probability")
        pick = top.iloc[0]
        winner = best.iloc[0] if len(best) else None
        rows.append(
            dict(
                target=date,
                model=model,
                listed=len(g),
                charted=len(best),
                pick=pick.title,
                artist=pick.artist,
                pick_probability=pick.probability,
                second=top.iloc[1].title,
                second_probability=top.iloc[1].probability,
                chart_rank=pick.matched_rank,
                best_name=winner.title if len(best) else "",
                best_chart_rank=winner.matched_rank if len(best) else None,
                correct=bool(
                    len(best)
                    and pick.candidate_id == winner.candidate_id
                    and pick.probability > top.iloc[1].probability
                ),
            )
        )
    rankings = pd.DataFrame(rows)
    rankings.to_csv(path / "weekly-picks.csv", index=False)
    checks = []
    for date, g in joined[joined.model.eq("dynamic_log")].groupby("target"):
        if not g.kind.eq("album_track").any():
            continue
        for kind in ("equal", "order", "guest", "both"):
            tmp = g.copy()
            if kind in ("equal", "guest"):
                tmp["position"] = 1
            if kind in ("equal", "order"):
                tmp["bonus_log"] = 0
            _, conditional = group_scores(tmp, "dynamic_log")
            p = conditional * g.probability.sum()
            if kind == "both":
                np.testing.assert_allclose(p, g.probability, rtol=1e-10, atol=1e-14)
            for key in g.album_id.dropna().unique():
                mask = g.album_id.eq(key).to_numpy()
                actual = np.flatnonzero(mask & g.y.eq(1).to_numpy())
                winner = actual[0] if len(actual) else None
                checks.append(
                    dict(
                        target=date,
                        artist=g.loc[mask, "album_artist"].iloc[0],
                        split=kind,
                        tracks=int(mask.sum()),
                        album_mass=p[mask].sum(),
                        best_release=g.iloc[int(p.argmax())].title,
                        top_ties=int((p == p.max()).sum()),
                        winner_prob=p[winner] if winner is not None else None,
                        worst_tied_rank=int((p >= p[winner]).sum()) if winner is not None else None,
                    )
                )
    check = pd.DataFrame(checks)
    check.to_csv(path / "album-split-sensitivity.csv", index=False)
    assert check.groupby(["target", "artist"]).album_mass.std().max() < 1e-12
    active = test[test.has_catalog].pivot(index="target", columns="model", values="brier")
    full = paired(active, True)
    full["named_persistence_hits"] = int((~new.changed).sum())
    full["named_dynamic_hits"] = int(new.named_top1.sum())
    full["named_argmax_changes_vs_singles"] = int(
        (old.argmax.to_numpy() != new.argmax.to_numpy()).sum()
    )
    full["unique_best_weekly_picks"] = rankings.groupby("model").correct.sum().to_dict()
    full["market"] = {}
    for name in ["market"] + (["late"] if h == 2 else []):
        market = ROOT / f"h{h}-{name}"
        q = pd.read_csv(market / "matched.csv")
        table = q.groupby(["target_end", "model"]).brier.mean().unstack()
        full["market"][name] = paired(table, False)
        full["market"][name]["new_titles_on_quote_sheet"] = int(
            q[q.candidate_id.str.startswith("release:")].ticker.nunique()
        )
        full["market"][name]["changed_trade_sets"] = 0
        trades = pd.read_csv(market / "ledger.csv")
        identities = ["ticker", "quote_at", "contracts", "ask", "fee", "total_cost"]
        if trades.model.nunique() != q.model.nunique():
            raise ValueError("Missing replay variant")
        control = (
            trades[trades.model.eq("singles")][identities]
            .sort_values("ticker")
            .reset_index(drop=True)
        )
        for _, g in trades.groupby("model"):
            full["market"][name]["changed_trade_sets"] += int(
                not g[identities].sort_values("ticker").reset_index(drop=True).equals(control)
            )
    return full


if __name__ == "__main__":
    r = {f"h{h}": detail(h) for h in [1, 2]}
    (ROOT / "diagnostics.json").write_text(json.dumps(r, indent=2, allow_nan=False))
    print(json.dumps(r, indent=2))
