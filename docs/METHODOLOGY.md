# Methodology

## Prediction question

Given one complete market chart through day t, nominate the top K tracks for
day t+1 from the tracks observed on t. The legacy target for training is
`clip(rank[t+1] - rank[t], -10, 10)` for tracks present on consecutive calendar
days. This conditions the regression on chart survival. The market candidate instead labels all tracks on origins whose next calendar
day is observed, assigning departures the censoring boundary N+1. Its target
is an unclipped rank change. A larger candidate universe is still needed to
nominate newcomers and exact out-of-chart ranks remain unknown.

Legacy features preserve the prototype's eleven inputs: trailing mean rank, observed
peak rank, observed chart appearances, streams, weighted rank velocity, elapsed
days since first observation, phase-dependent stream-change weight, rank-change
ratio, stream delta, dominant non-DC FFT amplitude, and non-DC FFT energy.

The phase weight combines a trailing Hilbert transform of stream differences,
piecewise waveform shaping, and amplitude modulation relative to the same-day
cohort phase. All same-day chart streams are assumed known before issuing the
next-day forecast. This is a daily snapshot model, not an intraday prediction.

FFT/Hilbert windows count **observations**, not calendar days. Gaps are not
interpolated. Features are therefore imperfect for irregular histories; a future
comparison should test contiguous-window eligibility or explicit missingness.
Feature choices are experimental; this release does not establish that the
signal features improve on basic rank/stream features.

The market profile uses current rank, depth, log stream share (with one
pseudocount per track), neighboring/leader log-stream gaps, observed tenure and
peak, contiguous-chart streak, one-day and up-to-three-day mean rank and log-share
changes, trailing seven-day log-share standard deviation, and cyclical weekday.
A gap breaks the contiguous streak. Momentum orders by today's log share plus
a fixed multiple of recent per-day log-share change; it assumes no future
streams. The learned market forecast estimates censored rank change and can
shrink it toward zero before ranking. These are hypotheses, not accuracy claims.

## Temporal protocol

1. Choose training, validation (if any), and later test periods before comparing
   configurations. Freeze those choices in a run record.
2. Restrict raw training data through the cutoff and derive causal features.
3. Form only labels dated on or before that cutoff. Fit feature and target
   scalers on those labeled rows only, then train the requested model.
4. Freeze the model. For each evaluation origin t, use features through t and
   score the next day's complete chart. No rolling retraining is performed.
5. Apply the same candidate universe and metrics to persistence. Persistence is
   already a unique rank ordering; model candidates may use different assignment rules.

The cutoff is the last date whose observations may be known. A model trained
through January 31 can forecast February 1, using January 31 as its first test
origin. If configuration selection used outcomes through February 10, its first
eligible test origin is February 10 (target February 11).

Candidate tuning retrains every configuration rather than perturbing settings
around already-fitted features/models. Its validation objective is mean
`censored_mae_at_k`, with the first candidate winning ties. Candidate count and
validation outcomes must be reported; a subsequent test set must remain separate.

This follows the basic separation principle described in scikit-learn's
[data leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

## Assignment and metrics

Add the predicted delta to today's rank. The Hungarian algorithm minimizes the
sum of absolute differences between those provisional ranks and slots 1…K,
assigning each selected track to exactly one slot. This preserves the prototype's
assignment objective; ties are not evidence of meaningful distinctions between
tracks. The market candidates use direct ascending score ordering, resolving
ties by current rank. The assignment method is part of the saved configuration.

Metrics are computed per date, then averaged with equal weight per evaluated day:

| Field | Meaning |
| --- | --- |
| `top1_hit` | Correct track in the first slot |
| `rank2_hit` | Correct track in the second slot, if defined |
| `exact_at_k` | Exact track/slot matches divided by K |
| `overlap_at_k` | Intersection of predicted and actual top K divided by K |
| `censored_mae_at_k` | Mean absolute assigned-slot error; absent tracks receive rank N+1 |
| `spearman_common` | Rank correlation on surviving tracks only; null when undefined |
| `new_entries_at_k` | Actual top-K tracks unavailable in today's candidate set |
| `predicted_exits_at_k` | Predicted top-K tracks absent from tomorrow's observed chart |
| `effective_k` | Requested K capped by tomorrow's chart depth |

If today's candidate set is smaller than K, missing predictions count as misses
and incur the same boundary error. Never silently improve scores by dropping
tomorrow's new entries or today's departing tracks. Observed chart depths can
vary; use a consistently defined chart for interpretable comparisons.

Historical comparisons are descriptive. Adjacent days and songs are dependent,
so a naive independent-row significance test would overstate certainty. This
release reports no significance claim or calibrated probability. Before claiming
an improvement, use additional predeclared periods, feature ablations, uncertainty
estimates appropriate to dependence, and preferably a prospective forecast log.

## Reproducibility

Saved artifacts include full configuration, library versions, training row count,
training/label cutoffs, training-data SHA-256, feature order, native XGBoost JSON,
JSON scaler parameters, and an optional Keras model. Evaluation includes date-level
metrics, skipped dates, configuration-selection cutoff, and an input fingerprint. New tuned artifacts
also fingerprint the full selection history and reject revised selection data.
Version-2 artifacts support multiple feature schemas and unfitted baselines;
version-1 legacy artifacts remain loadable.
The existing prototype's pickle artifacts are not imported.

Fixed seeds aid reproducibility but do not guarantee bit-identical results across
hardware or framework versions. The public synthetic dataset can reproduce the
workflow. Repeating a private-data run also requires the same underlying chart
snapshot; publishing a hash does not make that dataset independently accessible.
