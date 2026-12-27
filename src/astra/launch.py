"""Origin-only debut predictors and probability allocation for announced songs."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evolution import logarithmic_hype
from .prerelease import artist_keys, norm, release_id, release_keys, title_key

MODELS = (
    "singles",
    "albums_equal",
    "albums",
    "debut",
    "fixed_raw",
    "fixed_log",
    "dynamic_flat",
    "dynamic_raw",
    "dynamic_log",
    "attention_log",
)
HISTORY = [
    "n_debut",
    "launch_strength",
    "best_launch",
    "strong_rate",
    "catalog",
    "peak",
    "leader",
    "friday",
]
TRAIN_END = pd.Timestamp("2023-12-31")
CAL_END = pd.Timestamp("2024-06-30")


def credits(artist, title=""):
    """Keep primary credit first and remove the synthetic combined credit."""
    keys = artist_keys(artist)
    primary = keys[1] if len(keys) > 1 else (keys[0] if keys else norm(artist))
    result = list(keys[1:] if len(keys) > 1 else keys)
    match = re.search(r"[(\[]\s*(?:feat\.?|ft\.?)\s+([^)\]]+)", str(title), re.I)
    if match:
        guests = artist_keys(match.group(1))
        result.extend(guests[1:] if len(guests) > 1 else guests)
    return tuple(dict.fromkeys([primary] + result))


def chart_for_matching(raw):
    """Use equivalent credit suffixes for matching only. Preserve original track IDs."""
    names = raw.track_name.str.replace(r"(?i)([\(\[])\s*with\s+", r"\1feat. ", regex=True)
    return raw.assign(track_name=names)


def make_album_rows(tracks, shortlist, raw, singles, horizon):
    """Require the entire sourced album to meet the same timestamp gate."""
    sel = shortlist.rename(
        columns={
            "artist": "album_artist",
            "title": "album",
            "target": "release_date",
            "known_at": "preview_at",
            "candidate_id": "album_id",
        }
    )
    sel = sel[["album_artist", "album", "release_date", "preview_at", "album_id"]].copy()
    sel["release_date"] = pd.to_datetime(sel.release_date).dt.strftime("%Y-%m-%d")
    keys = ["album_artist", "album", "release_date"]
    frame = tracks.merge(sel, on=keys, how="left", validate="many_to_one")
    if frame.album_id.isna().any():
        raise ValueError("Unshortlisted album")
    frame["target"] = pd.to_datetime(frame.release_date)
    frame["origin"] = frame.target - pd.Timedelta(days=horizon)
    ok = frame.precision.eq("exact")
    for c in ("published_at", "updated_at", "preview_at"):
        ok &= frame[c].astype(str).str.contains(r"(?:Z|[+-]\d\d:?\d\d)$", regex=True)
        frame[c] = pd.to_datetime(frame[c], format="mixed", errors="coerce", utc=True)
        ok &= frame[c].notna() & frame[c].lt(frame.target.dt.tz_localize("UTC"))
    ok &= frame.updated_at.ge(frame.published_at)
    frame["eligible"] = ok
    frame["known_at"] = frame[["published_at", "updated_at", "preview_at"]].max(axis=1)
    groups = ["target", "album_id"]
    frame["eligible"] = frame.groupby(groups).eligible.transform("all")
    frame["known_at"] = frame.groupby(groups).known_at.transform("max")
    frame["kind"] = "album_track"
    frame["candidate_id"] = [release_id(r.album_artist, r.title) for r in frame.itertuples()]
    for _, g in frame.groupby(groups):
        if sorted(g.position.astype(int)) != list(range(1, len(g) + 1)):
            raise ValueError("Missing or duplicate position in album")
    # Work from the earliest occurrence of each title/artist pair. The origin filter
    # ensures later observations, including the outcome day, cannot exclude a track.
    seen = {}
    for r in chart_for_matching(raw).sort_values("date").drop_duplicates("track_id").itertuples():
        key = title_key(r.track_name)
        for a in artist_keys(r.artist_names):
            seen.setdefault((key, a), r.date)
    listed = set(zip(singles.target, singles.candidate_id))
    obs = set(raw.date)
    reasons = []
    frame = frame.sort_values(["target", "album_id", "position"]).reset_index(drop=True)
    for r in frame.itertuples():
        k = (r.target, r.candidate_id)
        if not r.eligible:
            reason = "timestamp"
        elif r.origin not in obs:
            reason = "missing origin"
        elif k in listed:
            reason = "duplicate"
        elif any(
            seen.get((title_key(r.title), a), pd.Timestamp.max) <= r.origin
            for a in release_keys(r.artist, r.title)
        ):
            reason = "already charted"
        else:
            reason = "included"
            listed.add(k)
        reasons.append(reason)
    frame["reason"] = reasons
    return frame


class LaunchHistory:
    """One record per credited artist per date, even for album releases."""

    def __init__(self, raw, views):
        r = raw.sort_values("date").copy()
        r["share"] = r.streams / r.groupby("date").streams.transform("sum").clip(lower=1)
        r["ratio"] = r.streams / r.groupby("date").streams.transform("max").clip(lower=1)
        mapping = {s: credits(s) for s in r.artist_names.unique()}
        r["keys"] = r.artist_names.map(mapping)
        r["primary"] = r["keys"].str[0]
        self.first = r.drop_duplicates("track_id", keep="first").copy()
        self.dates = pd.DatetimeIndex(r.date.unique()).sort_values()
        self.leader = r[r["rank"].eq(1)].set_index("date").share.to_dict()
        daily = (
            r.explode("keys")
            .groupby(["keys", "date"])
            .agg(share=("share", "sum"), best=("rank", "min"))
        ).reset_index()
        self.daily = {
            k: (v.date.to_numpy(), v.share.to_numpy(), v.best.to_numpy())
            for k, v in daily.groupby("keys")
        }
        launches = self.first[self.first.date.ge(self.dates.min() + pd.Timedelta(days=60))].explode(
            "keys"
        )
        launches = (
            launches.groupby(["keys", "date"])
            .agg(ratio=("ratio", "max"), best=("rank", "min"))
            .reset_index()
        )
        self.launches = {
            k: (v.date.to_numpy(), v.ratio.to_numpy(), v.best.to_numpy())
            for k, v in launches.groupby("keys")
        }
        self.views = {
            k: g.set_index("date").views.sort_index() for k, g in views.groupby("artist_key")
        }
        self.index = self.dates.to_numpy()

    @lru_cache(maxsize=120000)
    def stats(self, key, origin, horizon):
        day = origin.to_datetime64()
        one = np.timedelta64(1, "D")
        n7 = max(
            1,
            np.searchsorted(self.index, day, side="right")
            - np.searchsorted(self.index, day - 6 * one),
        )
        n28 = max(
            1,
            np.searchsorted(self.index, day - 6 * one)
            - np.searchsorted(self.index, day - 34 * one),
        )
        past = peak = recent = 0.0
        top10 = False
        if key in self.daily:
            dates, shares, ranks = self.daily[key]
            mask = (dates <= day) & (dates > day - 365 * one)
            top10 = bool((ranks[mask] <= 10).any())
            peak = shares[mask & (dates > day - 90 * one)].max(initial=0)
            recent = shares[mask & (dates > day - 7 * one)].sum() / n7
            past = shares[mask & (dates <= day - 7 * one) & (dates > day - 35 * one)].sum() / n28
        # A tenth of one percentage point limits growth from tiny bases.
        velocity = 100 * (recent - past) / (past + 0.001)
        strength = best = count = strong = 0.0
        if key in self.launches:
            dt, ratio, ranks = self.launches[key]
            mask = (dt <= day) & (dt > day - 730 * one)
            if mask.any():
                recency = np.exp2(-((day - dt[mask]) / one) / 180)
                count = recency.sum()
                strength = (ratio[mask] @ recency) / (count + 2)
                best = (ratio[mask] * np.sqrt(recency)).max()
                strong = ((ranks[mask] <= 5) @ recency) / (count + 2)
        # Strictly supplemental. Last observed day ends at least 72 hours before
        # the target date; no claim of verified API availability at the time.
        attention = 0.0
        covered = False
        if top10 and key in self.views:
            last = origin + pd.Timedelta(days=horizon - 4)
            s = self.views[key].reindex(pd.date_range(end=last, periods=35))
            if s.notna().all() and s.iloc[:28].mean() >= 10:
                covered = True
                attention = float(np.log((s.iloc[28:].mean() + 50) / (s.iloc[:28].mean() + 50)))
        return dict(
            n_debut=np.log1p(count),
            launch_strength=strength,
            best_launch=best,
            strong_rate=strong,
            catalog=np.log1p(1000 * recent),
            peak=np.log1p(1000 * peak),
            leader=100 * self.leader[origin],
            friday=float((origin.dayofweek + horizon) % 7 == 4),
            raw=velocity,
            log=float(logarithmic_hype(velocity)),
            attention=attention,
            attention_covered=covered,
        )

    def training(self, horizon):
        rows = []
        debut = self.first[
            self.first.date.between(self.dates.min() + pd.Timedelta(days=180), TRAIN_END)
        ]
        for (target, lead), g in debut.groupby(["date", "primary"]):
            origin = target - pd.Timedelta(days=horizon)
            if origin not in self.leader:
                continue
            rows.append(
                dict(
                    self.stats(lead, origin, horizon),
                    target=target,
                    primary=lead,
                    top5=int(g["rank"].min() <= 5),
                )
            )
        return pd.DataFrame(rows)

    def friday_rate(self, horizon):
        # First appearance on the target date itself, also for two-day projections.
        targets = [
            t
            for t in self.dates
            if t <= TRAIN_END
            and t >= self.dates.min() + pd.Timedelta(days=180)
            and t.dayofweek == 4
            and t - pd.Timedelta(days=horizon) in self.leader
        ]
        first = set(self.first.loc[self.first["rank"].eq(1), "date"])
        return (sum(t in first for t in targets) + 1) / (len(targets) + 2)


def fit_models(training):
    if training.target.max() > TRAIN_END:
        raise ValueError("Training extends beyond 2023")
    models = {}
    for mode in ("flat", "raw", "log"):
        features = HISTORY + ([] if mode == "flat" else [mode])
        clf = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, random_state=42, max_iter=1000)
        )
        clf.fit(training[features], training.top5)
        models[mode] = (features, clf)
    return models


def add_launch_features(catalog, history, horizon, models):
    """Guest contribution uses only previously observed artist outcomes."""
    f = catalog.copy().reset_index(drop=True)
    dates = []
    names = []
    for r in f.itertuples():
        ids = credits(r.artist, r.title)
        if r.kind == "album_track":
            lead = credits(r.album_artist)[0]
            ids = (lead,) + tuple(k for k in ids if k != lead)
        dates.append(r.origin)
        names.append(ids)
    pairs = sorted(set((k, d) for d, ks in zip(dates, names) for k in ks))
    table = pd.DataFrame([history.stats(k, d, horizon) for k, d in pairs])
    positions = {kd: i for i, kd in enumerate(pairs)}
    main = np.array([positions[(ks[0], d)] for ks, d in zip(names, dates)])
    guests = [[positions[(k, d)] for k in ks[1:]] for ks, d in zip(names, dates)]
    f["lead"] = [a[0] for a in names]
    f["guest_keys"] = ["|".join(a[1:]) for a in names]
    for k in HISTORY + ["raw", "log", "attention", "attention_covered"]:
        f[k] = table[k].to_numpy()[main]
    group_album = f.kind.eq("album_track")
    f["group_id"] = f.candidate_id.where(~group_album, "album:" + f.album_id.fillna("").astype(str))
    for mode, (cols, model) in models.items():
        logits = model.decision_function(table[cols])
        base = table.copy()
        # Compare the guest to an uncharted act on the SAME day.
        base[[c for c in cols if c not in {"leader", "friday"}]] = 0.0
        bonus = np.maximum(0, logits - model.decision_function(base[cols]))
        f["bonus_" + mode] = [0.35 * max([bonus[i] for i in g], default=0.0) for g in guests]
        f["score_" + mode] = logits[main] + np.where(group_album, 0.0, f["bonus_" + mode])
    # A single album prior uses the weekly preview artist, not the track count.
    f["artist_weight"] = 0.02 + np.expm1(f.artist_share90) + 0.1 * np.expm1(f.artist_share365)
    return f


def group_scores(day, model):
    """One score per group. Tracks can only redistribute their own group's mass."""
    groups, ids = np.unique(day.group_id, return_inverse=True)
    first = ~day.group_id.duplicated()
    ordered = day.loc[first].set_index("group_id").loc[groups]
    variant = model.split("_")[-1]
    mode = variant if variant in {"raw", "log", "flat"} else "flat"
    if model in {"albums", "albums_equal"}:
        score = np.log(ordered.artist_weight.to_numpy())
    else:
        score = ordered["score_" + mode].to_numpy()
    if model == "attention_log":
        score = score + 0.5 * np.clip(ordered.attention.to_numpy(), -np.log(4), np.log(4))
    # Vary the number of tracks without multiplying the album's total weight.
    within = np.ones(len(day))
    if model != "albums_equal":
        within = np.exp(day["bonus_" + mode].to_numpy()) / np.sqrt(day.position.to_numpy(float))
    within /= np.bincount(ids, weights=within)[ids]
    scale = logsumexp(score)
    group_prob = np.exp(score - scale)
    if model in {"albums", "albums_equal"}:
        group_prob = 0.95 * group_prob + 0.05 / len(score)
    return float(scale), group_prob[ids] * within


def fit_offsets(catalog, train_rate):
    """Match mean release mass to a shrunk early-2024 coverage rate."""
    early = catalog[catalog.target.le(CAL_END)]
    groups = list(early.groupby("target"))
    if not groups:
        raise ValueError("Missing catalog calibration weeks")
    hits = sum(int(g.winner.sum() == 1) for _, g in groups)
    prior = train_rate / 3
    rate = (hits + 10 * prior) / (len(groups) + 10)
    offsets = {}
    for model in MODELS:
        if not model.startswith(("dynamic", "attention")):
            continue
        s = np.array([group_scores(g, model)[0] for _, g in groups])
        offsets[model] = float(brentq(lambda x: expit(s + x).mean() - rate, -100, 100))
    return offsets, dict(weeks=len(groups), covered=hits, prior=prior, rate=rate, offsets=offsets)


def allocate(day, base, model, offsets):
    """Return old and new probabilities in input row order, without consulting truth."""
    p = base.probability.to_numpy(float).copy()
    mask = base.is_other.eq(1).to_numpy()
    if mask.sum() != 1 or not np.isclose(p.sum(), 1) or (p < 0).any():
        raise ValueError("Expected one normalized forecast with one OTHER")
    if model not in MODELS:
        raise ValueError("Unknown model")
    if not len(day):
        return p, np.empty(0)
    if day.candidate_id.duplicated().any():
        raise ValueError("Duplicate candidate")
    if (
        day.target.nunique() != 1
        or not day.target.eq(base.target.iloc[0]).all()
        or not day.origin.eq(base.origin.iloc[0]).all()
    ):
        raise ValueError("Forecast origin mismatch")
    if day.known_at.isna().any() or not day.known_at.lt(day.target.dt.tz_localize("UTC")).all():
        raise ValueError("Invalid announcement timestamp")
    old = float(p[mask][0] / 3)
    if model == "singles":
        keep = day.kind.eq("single").to_numpy()
        if not keep.any():
            return p, np.zeros(len(day))
        q = np.zeros(len(day))
        w = day.artist_weight.to_numpy()[keep]
        q[keep] = 0.95 * w / w.sum() + 0.05 / len(w)
        mass = old
    else:
        scale, q = group_scores(day, model)
        if model.startswith(("dynamic_", "attention_")):
            if model not in offsets:
                raise ValueError("Missing dynamic calibration offset")
            mass = float(expit(scale + offsets[model]))
        else:
            mass = old
    p[mask] *= 2 / 3
    p *= (1 - mass) / p.sum()
    q = q * mass
    if not np.isclose(p.sum() + q.sum(), 1) or min(p.min(), q.min()) < 0:
        raise ValueError("Invalid distribution")
    return p, q
