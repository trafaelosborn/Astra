"""Joint Monte Carlo forecast for chart contenders and announced singles and albums."""

import numpy as np
import pandas as pd

DRAWS = 32768
SEED = 41029
GRID = (0.0, 0.25, 0.50, 0.75, 1.0)


def album_draws(peak, position, guest, noise):
    """The strongest song receives the sampled album peak. The others share its shock."""
    if np.any(position < 1) or not np.isfinite(position).all():
        raise ValueError("Expected valid track positions")
    quality = (-0.27 * np.log(position) + 0.45 * guest)[:, None] + noise
    best = quality.argmax(axis=0)
    return peak + (quality - quality.max(axis=0)), best


def known_draws(songs, rng, n):
    if songs["rank"].iloc[0] != 1 or songs["rank"].duplicated().any():
        raise ValueError("Expected one leader and unique ranks")
    mu, sigma, shared = songs[["mu", "sigma", "shared"]].to_numpy(float).T
    if not np.isfinite([mu, sigma, shared]).all() or (sigma < abs(shared)).any():
        raise ValueError("Invalid common shock")
    z = rng.standard_normal(n)
    log_vol = rng.standard_normal((len(mu), n))
    log_vol *= np.sqrt(sigma**2 - shared**2)[:, None]
    log_vol += mu[:, None] + shared[:, None] * z
    idx = log_vol.argmax(axis=0)
    return idx, log_vol[idx, np.arange(n)], log_vol[0].copy(), z * shared[0]


def intervals(x):
    if not len(x):
        return dict(q10=np.nan, q50=np.nan, q90=np.nan)
    return dict(zip(("q10", "q50", "q90"), np.exp(np.quantile(x, [0.1, 0.5, 0.9]))))


def compete(known, day, groups, errors, spread, mode, rng, offset):
    """Simulate all groups jointly. One gate and peak per group, no target observations."""
    initial, high, leader, shock = known
    winner, high = initial.copy(), high.copy()
    n = len(high)
    tracks, releases = [], []
    if not len(day):
        return np.bincount(winner, minlength=offset), tracks, releases
    g = groups.set_index("group_id", verify_integrity=True)
    if set(day.group_id) != set(g.index) or not day.target.eq(g.target.iloc[0]).all():
        raise ValueError("Mismatched releases")
    for group_id, subset in day.reset_index(drop=True).groupby("group_id"):
        group = g.loc[group_id]
        p = group["entry_" + mode]
        if not 0 <= p <= 1 or len(subset) != group.tracks:
            raise ValueError("Invalid release group")
        entered = rng.random(n) < p
        eps = rng.choice(errors[mode], n)
        floor = np.log(group.scale) + shock
        peak = np.maximum(floor, group["loc_" + mode] + eps + shock)
        indices = subset.index.to_numpy() + offset
        if len(subset) > 1:
            vol, top = album_draws(
                peak,
                subset.position.to_numpy(float),
                subset["bonus_" + mode].to_numpy(float),
                rng.normal(0, spread, (len(subset), n)),
            )
        else:
            vol, top = peak[None, :], np.zeros(n, dtype=int)
        wins = entered & (peak > high)
        winner[wins] = indices[top[wins]]
        high[wins] = peak[wins]
        if mode == "log":
            common = dict(target=group.target, group_id=group_id)
            releases.append(
                dict(
                    **common,
                    entry=p,
                    constant=group.constant,
                    p_beat=p * np.mean(peak > leader),
                    **intervals(peak),
                )
            )
            for cid, v in zip(subset.candidate_id, vol):
                visible = v >= floor
                tracks.append(
                    dict(
                        **common,
                        candidate_id=cid,
                        p_chart=p * visible.mean(),
                        p_beat=p * np.mean(v > leader),
                        **intervals(v[visible]),
                    )
                )
    counts = np.bincount(winner, minlength=offset + len(day))
    if mode == "log":
        # p_race is conditional on the modeled field, before reserving tail mass.
        by_track = dict(zip(day.candidate_id, counts[offset:] / n))
        by_group = {}
        for t in tracks:
            t["p_race"] = by_track[t["candidate_id"]]
            k = t["group_id"]
            by_group[k] = by_group.get(k, 0.0) + t["p_race"]
        for r in releases:
            r["p_race"] = by_group[r["group_id"]]
    return counts, tracks, releases


def redistribute(prior, index, counts):
    """Reserve tail mass and add one pseudo-draw distributed like the old forecast."""
    p = prior.copy()
    total = p[index].sum()
    if total <= 0 or counts.sum() <= 0:
        raise ValueError("Empty race")
    p[index] = (total * counts + p[index]) / (counts.sum() + 1)
    return p


def simulate(base, songs, day, groups, errors, spread, *, seed=SEED, n=DRAWS):
    """Produce probability vectors aligned to base; y and post-release fields are excluded."""
    songs = songs.sort_values("rank")
    target = base.target.iloc[0]
    origin = base.origin.iloc[0]
    horizon = (target - origin).days
    if not (songs.origin.eq(origin) & songs.target.eq(target)).all() or horizon <= 0:
        raise ValueError("Misaligned race")
    if len(day):
        if (
            not (day.origin.eq(origin) & day.target.eq(target)).all()
            or not (day.known_at < target.tz_localize("UTC")).all()
        ):
            raise ValueError("Late or misaligned announcement")
        if not (groups.origin.eq(origin) & groups.target.eq(target)).all():
            raise ValueError("Misaligned release estimates")
    ids = pd.Index(base.candidate_id)
    idx = ids.get_indexer(pd.concat([songs.candidate_id, day.candidate_id]))
    if min(idx) < 0 or len(np.unique(idx)) != len(idx) or base.is_leader.iloc[idx[0]] != 1:
        raise ValueError("Missing or duplicate contender")
    if set(base.loc[base.is_release.eq(1), "candidate_id"]) != set(day.candidate_id):
        raise ValueError("Incomplete catalog")
    prior = base.probability.to_numpy(float)
    k = len(songs)
    known_idx = idx[:k]
    key = [seed, horizon, target.toordinal()]
    known = known_draws(songs, np.random.default_rng([*key, 0]), n)
    known_p = redistribute(prior, known_idx, np.bincount(known[0], minlength=k))
    result = dict(
        dynamic_log=prior, persistence=base.is_leader.to_numpy(float), existing_only=known_p
    )
    for mode in ("log", "raw"):
        counts, tr, gr = compete(
            known, day, groups, errors, spread, mode, np.random.default_rng([*key, 1]), k
        )
        p = redistribute(prior, idx, counts)
        if mode == "log":
            result["volume"] = p
            debut = p.copy()
            debut[known_idx] = prior[known_idx] * (p[known_idx].sum() / prior[known_idx].sum())
            result["debut_only"] = debut
            tracks, releases = tr, gr
        else:
            result["volume_raw"] = p
    for p in result.values():
        if not np.isclose(p.sum(), 1, rtol=0, atol=1e-8) or np.min(p) < 0:
            raise ValueError("Invalid mass")
    return result, tracks, releases


def blend_loss(truth, forecasts):
    return np.array(
        [
            np.sum((truth - ((1 - w) * forecasts["dynamic_log"] + w * forecasts["volume"])) ** 2)
            for w in GRID
        ]
    )
