"""Point-in-time release catalog and conservative cold-start probability allocation."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import normalize_chart
from .release_risk import label_days

FEATURES = [
    "artist_share90",
    "artist_share365",
    "artist_hits90",
    "artist_top1_365",
    "artist_best365",
    "artist_recent7",
    "artist_days90",
    "n_credits",
]
EPS = 1e-12


def norm(s):
    return "".join(c for c in unicodedata.normalize("NFKD", str(s)).casefold() if c.isalnum())


def title_key(s):
    return norm(re.sub(r"\s*[(\[]\s*(?:feat\.?|ft\.?)\s+[^)\]]+[)\]]\s*$", "", str(s), flags=re.I))


def artist_keys(s):
    # Archive uses comma-delimited credits; retain the complete string too.
    # Protect a known comma-bearing name rather than treat it as two artists.
    s = re.sub(r"Tyler,\s*The Creator", "Tyler The Creator", str(s), flags=re.I)
    s = re.sub(r"Earth,\s*Wind\s*&\s*Fire", "Earth Wind and Fire", s, flags=re.I)
    parts = re.split(
        r"\s*(?:,\s+|\s+&\s+|\s+[xX×]\s+|\s+\+\s+|\s+feat\.?\s+|\s+ft\.?\s+|\s*\(feat\.?\s+)", s
    )
    return tuple(dict.fromkeys(k for k in [norm(s), *map(norm, parts)] if len(k) > 1))


def release_keys(artist, title):
    m = re.search(r"[(\[]\s*(?:feat\.?|ft\.?)\s+([^)\]]+)", str(title), re.I)
    return tuple(dict.fromkeys(artist_keys(artist) + (artist_keys(m.group(1)) if m else ())))


def release_id(artist, title):
    # Identity independent of future chart IDs or source chronology.
    # Primary credit avoids duplicate listings of same lead + featured performer.
    clean = re.sub(r"Tyler,\s*The Creator", "Tyler The Creator", str(artist), flags=re.I)
    primary = re.split(r",\s+|\s+&\s+|\s+[xX×]\s+|\s+feat\.?\s+", clean, maxsplit=1)[0]
    return (
        "release:"
        + hashlib.sha256((norm(primary) + "|" + title_key(title)).encode()).hexdigest()[:24]
    )


def strict_catalog(rows, metadata):
    """Require reported latest publish/update before UTC target midnight."""
    r = rows.merge(metadata, on=["source_url", "release_date"], how="left", validate="many_to_one")
    fields = ["datePublished", "dateModified", "article_modified_time", "article_published_time"]
    for col in fields:
        if col not in r:
            r[col] = pd.NaT
        r[col] = pd.to_datetime(r[col], utc=True, errors="coerce", format="mixed")
    pub = r.datePublished.fillna(r.article_published_time)
    modification = r[["dateModified", "article_modified_time"]].max(axis=1)
    r["known_at"] = r[fields].max(axis=1)
    r["target"] = pd.to_datetime(r.release_date)
    cutoff = pd.to_datetime(r.release_date, utc=True)
    r["strict"] = pub.notna() & modification.notna() & pub.le(modification) & r.known_at.lt(cutoff)
    return r


class ArtistHistory:
    """Causal chart strength aggregated only from dates <= origin."""

    def __init__(self, raw):
        r = raw.copy()
        r["share"] = r.streams / r.groupby("date").streams.transform("sum").clip(lower=1)
        lookup = {a: artist_keys(a) for a in r.artist_names.unique()}
        r["key"] = r.artist_names.map(lookup)
        self.daily = (
            r.explode("key")
            .dropna(subset=["key"])
            .groupby(["key", "date"])
            .agg(share=("share", "sum"), rank=("rank", "min"))
            .reset_index()
        )
        self.by_artist = {
            k: v.sort_values("date").reset_index(drop=True) for k, v in self.daily.groupby("key")
        }
        self.cache = {}

    def stats(self, keys, origin):
        values = []
        for key in keys:
            cachekey = (key, origin)
            if cachekey not in self.cache:
                d = self.by_artist.get(key)
                if d is None:
                    result = np.zeros(7)
                else:
                    x = d[d.date.le(origin) & d.date.gt(origin - pd.Timedelta(days=365))]
                    y = x[x.date.gt(origin - pd.Timedelta(days=90))]
                    z = y[y.date.gt(origin - pd.Timedelta(days=7))]
                    result = np.array(
                        [
                            y.share.max() if len(y) else 0,
                            x.share.max() if len(x) else 0,
                            int(y["rank"].le(20).sum()),
                            int(x["rank"].eq(1).sum()),
                            1 / max(1, x["rank"].min()) if len(x) else 0,
                            z.share.max() if len(z) else 0,
                            len(y),
                        ],
                        float,
                    )
                self.cache[cachekey] = result
            values.append(self.cache[cachekey])
        v = np.max(values, axis=0) if values else np.zeros(7)
        # Scale large dynamic range, keep nonzero artists distinct from missing.
        v = np.log1p(v * np.array([1000, 1000, 1, 1, 100, 1000, 1]))
        return np.r_[v, np.log1p(len(keys))]


def chart_index(raw):
    out = {}
    for row in raw.itertuples(index=False):
        out.setdefault(title_key(row.track_name), []).append(
            (row.track_id, set(artist_keys(row.artist_names)), int(row.rank))
        )
    return out


def match_title(index, title, keys):
    return [r for r in index.get(title_key(title), []) if r[1].intersection(keys)]


def candidate_features(catalog, raw, horizon=1, include_albums=False):
    """Feature generation is origin-only; outcomes are joined separately."""
    pick = catalog[catalog.strict].copy()
    allowed = ["single", "album_track"] + (["album"] if include_albums else [])
    pick = pick[pick.kind.isin(allowed)]
    # A slash-separated listing may represent several distinct songs, not a stable title.
    pick = pick[~pick.title.str.contains(r"\s/\s", regex=True)]
    pick["candidate_id"] = [release_id(a, t) for a, t in zip(pick.artist, pick.title)]
    pick = pick.sort_values(["target", "candidate_id", "known_at", "source_url"]).drop_duplicates(
        ["target", "candidate_id"]
    )
    history = ArtistHistory(raw)
    chart_dates = set(raw.date)
    records = []
    for target, day in pick.groupby("target"):
        origin = target - pd.Timedelta(days=horizon)
        if origin not in chart_dates:
            continue
        known = raw[raw.date.between(origin - pd.Timedelta(days=30), origin)]
        # Deduplicate track identity so repeated past chart appearances aren't ambiguity.
        index = chart_index(known.drop_duplicates("track_id"))
        for r in day.itertuples(index=False):
            keys = set(release_keys(r.artist, r.title))
            if r.kind != "album" and match_title(index, r.title, keys):
                continue
            record = {
                "origin": origin,
                "target": target,
                "candidate_id": r.candidate_id,
                "title": r.title,
                "artist": r.artist,
                "kind": r.kind,
                "known_at": r.known_at,
                "source_url": r.source_url,
            }
            record.update(zip(FEATURES, history.stats(tuple(sorted(keys)), origin)))
            records.append(record)
    return pd.DataFrame(records)


def attach_outcomes(candidates, raw):
    """Only here consult target chart; novel synthetic identifiers never change."""
    out = []
    for target, rows in candidates.groupby("target"):
        day = raw[raw.date.eq(target)]
        if day.empty:
            continue
        index = chart_index(day)
        for r in rows.to_dict("records"):
            matches = match_title(index, r["title"], set(release_keys(r["artist"], r["title"])))
            r["matched_rank"] = matches[0][2] if len(matches) == 1 else 0
            r["matched_id"] = matches[0][0] if len(matches) == 1 else ""
            r["ambiguous"] = len(matches) > 1
            r["top20"] = int(1 <= r["matched_rank"] <= 20)
            r["winner"] = int(r["matched_rank"] == 1)
            out.append(r)
    return pd.DataFrame(out)


def weights(rows, method, model):
    if method == "uniform":
        w = np.ones(len(rows))
    elif method == "artist":
        # Artist chart presence alone is an explicit cold-start comparator.
        w = (
            0.02
            + np.expm1(rows.artist_share90.to_numpy())
            + 0.1 * np.expm1(rows.artist_share365.to_numpy())
        )
    elif method == "proxy":
        w = model.predict_proba(rows[FEATURES])[:, 1]
    else:
        raise ValueError(method)
    # A small uniform mixture prevents unjustified zero probabilities.
    return 0.95 * w / w.sum() + 0.05 / len(w)


def proxy_metrics(rows, model):
    out = {}
    for method in ["uniform", "artist", "proxy"]:
        losses = []
        hits = []
        reciprocal = []
        for _, day in rows.groupby("target"):
            has = day.matched_rank.gt(0)
            if not has.any():
                continue
            best = day.loc[has, "matched_rank"].min()
            target = np.flatnonzero(day.matched_rank.eq(best))
            if len(target) != 1:
                continue
            p = weights(day, method, model)
            ix = target[0]
            rank = 1 + int((p > p[ix]).sum()) + int(((p == p[ix]) & (np.arange(len(p)) < ix)).sum())
            losses.append(-np.log(max(p[ix], EPS)))
            hits.append(int(rank == 1))
            reciprocal.append(1 / rank)
        out[method] = {
            "days": len(losses),
            "nll": float(np.mean(losses)) if losses else None,
            "top1": sum(hits),
            "mrr": float(np.mean(reciprocal)) if losses else None,
        }
    return out


def fit_catalog(labeled, unknown_days):
    train = labeled[labeled.target.lt("2024-07-01") & ~labeled.ambiguous]
    val = labeled[labeled.target.between("2024-07-01", "2024-12-31") & ~labeled.ambiguous]
    if train.top20.nunique() != 2 or val.empty:
        raise ValueError("Insufficient chronological proxy data")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(C=0.5, max_iter=1000, random_state=42)
    )
    model.fit(train[FEATURES], train.top20)
    vm = proxy_metrics(val, model)
    chosen = min(vm, key=lambda m: float("inf") if vm[m]["nll"] is None else vm[m]["nll"])
    eligible = unknown_days[unknown_days.target.isin(train.target.unique())]
    unknown = eligible[eligible.unknown.astype(bool)]
    hits = int(unknown.target.isin(train.loc[train.winner.eq(1), "target"]).sum())
    fraction = (hits + 1) / (len(unknown) + 2)
    return (
        model,
        chosen,
        fraction,
        {
            "train_candidates": len(train),
            "train_weeks": train.target.nunique(),
            "train_top20": int(train.top20.sum()),
            "training_unknown_dates": len(unknown),
            "training_covered": hits,
            "validation_candidates": len(val),
            "validation_weeks": val.target.nunique(),
            "validation_proxy": vm,
            "selected": chosen,
            "allocated_other_fraction": fraction,
        },
    )


def expand_distribution(base, catalog, method, model, fraction, raw):
    """Preserve existing probabilities and reserve residual OTHER; label new winners separately."""
    parts = []
    audit = []
    # Forecast candidates assembled without outcomes. Only the next stage labels them.
    known_targets = set(catalog.target)
    labeled = attach_outcomes(catalog, raw) if len(catalog) else pd.DataFrame()
    grouped = {k: v for k, v in labeled.groupby("target")} if len(labeled) else {}
    for target, b in base.groupby("target", sort=True):
        b = b.copy()
        b = b.rename(columns={"track_id": "candidate_id"})
        b["is_release"] = 0
        old = b[b.is_other.eq(1)]
        if len(old) != 1:
            raise ValueError("One OTHER required")
        other_ix = old.index[0]
        mass = float(old.probability.iloc[0])
        other_y = int(old.y.iloc[0])
        day = grouped.get(target)
        if day is not None:
            day = day.copy()
            # Keep ambiguous candidates in distribution; do not guess their outcome label.
            # Already-known titles excluded from each historical universe by construction.
            if day.candidate_id.duplicated().any():
                raise ValueError("Duplicate release ID")
            p = weights(day, method, model) * mass * fraction
            w = day.winner.to_numpy(int)
            if w.sum() > 1:
                # Multiple alias candidates could match same actual track. Refuse to assign identity.
                w[:] = 0
            if w.sum() and not other_y:
                w[:] = 0
            b.loc[other_ix, "probability"] = mass * (1 - fraction)
            b.loc[other_ix, "y"] = other_y - int(w.sum())
            new = pd.DataFrame(
                {
                    "origin": day.origin,
                    "target": day.target,
                    "candidate_id": day.candidate_id,
                    "rank": 0,
                    "age": 0,
                    "is_leader": 0,
                    "is_other": 0,
                    "y": w,
                    "probability": p,
                    "is_release": 1,
                    "title": day.title,
                    "artist": day.artist,
                    "known_at": day.known_at,
                    "source_url": day.source_url,
                }
            )
            b = pd.concat([b, new], ignore_index=True)
            rank = 0
            if w.sum():
                ix = int(np.flatnonzero(w)[0])
                rank = (
                    1
                    + int((p > p[ix]).sum())
                    + int(((p == p[ix]) & (np.arange(len(p)) < ix)).sum())
                )
            audit.append(
                {
                    "target": target,
                    "catalog_size": len(day),
                    "old_other_mass": mass,
                    "old_other_won": other_y,
                    "new_winner_covered": int(w.sum()),
                    "new_winner_rank": rank,
                    "new_winner_prob": float(p[w == 1].sum()),
                }
            )
        elif target in known_targets:
            raise ValueError("Catalog target missing outcome")
        if not np.isclose(b.probability.sum(), 1, atol=1e-8) or b.y.sum() != 1:
            raise ValueError("Expanded distribution not normalized")
        parts.append(b)
    return pd.concat(parts, ignore_index=True), pd.DataFrame(audit)


def score_distribution(rows):
    g = rows.groupby("target", sort=True)
    chosen = rows.loc[g.probability.idxmax()]
    winners = rows[rows.y.eq(1)]
    return {
        "days": len(winners),
        "nll": float(-np.log(winners.probability.clip(lower=EPS)).mean()),
        "accuracy": float(chosen.y.mean()),
        "named_release_argmax_hits": int((chosen.y.eq(1) & chosen.is_release.eq(1)).sum()),
        "new_winners_covered": int(winners.is_release.sum()),
        "other_argmax_hits": int((chosen.y.eq(1) & chosen.is_other.eq(1)).sum()),
    }


def run(chart_path, release_path, metadata_path, base_path, output, horizon=1):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    raw = normalize_chart(pd.read_csv(chart_path))
    catalog = strict_catalog(pd.read_csv(release_path), pd.read_csv(metadata_path))
    print("strict weeks", catalog.loc[catalog.strict, "release_date"].nunique(), flush=True)
    c = candidate_features(catalog, raw, horizon)
    labels = attach_outcomes(c, raw)
    if horizon == 1:
        unknown = label_days(raw)
    else:
        # Horizon-two outcome/OTHER from prior 30-day universe via direct track history.
        leaders = raw[raw["rank"].eq(1)].sort_values("date")
        obs = {k: set(v.track_id) for k, v in raw.groupby("date")}
        records = []
        for x in leaders.itertuples():
            origin = x.date - pd.Timedelta(days=horizon)
            if origin not in obs:
                continue
            pool = set().union(*(obs.get(origin - pd.Timedelta(days=i), set()) for i in range(31)))
            records.append({"target": x.date, "unknown": x.track_id not in pool})
        unknown = pd.DataFrame(records)
    model, method, fraction, report = fit_catalog(labels, unknown)
    print("model", report, flush=True)
    base = pd.read_csv(base_path, parse_dates=["origin", "target"])
    test = c[c.target.isin(base.target.unique())]
    report.update(
        {
            "horizon": horizon,
            "strict_catalog_candidates": len(c),
            "test_candidates": len(test),
            "test_weeks": test.target.nunique(),
            "test_proxy": proxy_metrics(labels[labels.target.isin(base.target.unique())], model),
            "forecasts": {},
        }
    )
    for m in list(dict.fromkeys(["uniform", method, "artist", "proxy"])):
        f, a = expand_distribution(base, test, m, model, fraction, raw)
        report["forecasts"][m] = score_distribution(f)
        report["forecasts"][m]["covered_release_top1"] = int(a.new_winner_rank.eq(1).sum())
        report["forecasts"][m]["covered_release_top3"] = int(a.new_winner_rank.between(1, 3).sum())
        if m in {"uniform", method}:
            f.to_csv(out / f"{m}-probabilities.csv.gz", index=False)
        a.to_csv(out / f"{m}-release-days.csv", index=False)
    labels.to_csv(out / "labeled-release-candidates.csv.gz", index=False)
    (out / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=lambda x: x.item())
    )
    print(json.dumps(report, indent=2, default=lambda x: x.item()), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["chart", "releases", "timestamps", "base", "output"]:
        p.add_argument(name)
    p.add_argument("--horizon", type=int, choices=[1, 2], default=1)
    a = p.parse_args()
    run(a.chart, a.releases, a.timestamps, a.base, a.output, a.horizon)


if __name__ == "__main__":
    main()
