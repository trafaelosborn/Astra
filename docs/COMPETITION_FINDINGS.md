# Astra competition experiment: vulnerability, challengers and release risk
December 26, 2026. Research branch only; no live trades. [Protocol](COMPETITION_PROTOCOL.md).

Both modules now select independently. Fixed historical target-date splits match the prior transition study: uploaded Top200 2025 holdout (224 days, 38 changes), historical Top100 2021 holdout (365 days, 54 changes). These are reused, previously examined holdouts, not prospective evidence. New code trains actual logistic and XGB models; the previous LSTM remains available, not retrained or selected here.

## Vulnerability
Origin-only competitive pressure: counts of close challengers and forecast crossings, gap acceleration, top-five share, recent turnover and first chart appearances, Friday/Saturday calendar. Compare compact and pressure models to exact v1 retraining. Separate calibration and validation. A separate alert model and threshold maximizes true-change detection subject to <=20% false alerts on unchanged **validation** days. Report 5/10/20% operating points. Changes in alert choice are intentional and independent of ranker. No test budget guarantee.

| Cohort | Alert policy | True changes detected | False alerts | Recall | Precision |
|---|---|---:|---:|---:|---:|
| 2025 | Previous deployed research threshold | 22/38 | 22 | 57.9% | 50.0% |
| 2025 | v1 XGB re-thresholded using new objective | 20/38 | 21 | 52.6% | 48.8% |
| 2025 | Selected 50:50 v1/pressure XGB blend | 25/38 | 26 | 65.8% | 49.0% |
| 2021 | Previous deployed research threshold | 19/54 | 23 | 35.2% | 45.2% |
| 2021 | v1 linear re-thresholded using new objective | 23/54 | 30 | 42.6% | 43.4% |
| 2021 | Selected pressure linear | 25/54 | 19 | 46.3% | 56.8% |

Previous total 41/92 true, 45 false; selected new total 50/92 true, 45 false. Comparing v1 re-thresholded with the same optimization isolates improvements beyond switching alert objective. Alert policy is not calibrated argmax. At validation 10% FPR budget, selected policies detected 16/38 (16 false) in 2025 and 20/54 (14 false) in 2021. At 5% budget, 9/38 (6 false) and 9/54 (8 false). 

Hazard probability model selection by validation NLL: 2025 retains v1 XGB (.34014 test binary NLL; AP .48369). 2021 compact logistic improves selected v1 linear .35574 -> .32777 test NLL, AP .4094 -> .4790, AUROC .7920 -> .8218. Test pressure XGB .2972 NLL in 2021 is exploratory, not the validation-selected probability model. Do not pick it post hoc.

## Challenger
Important new supervision: learn tomorrow's best still-known non-incumbent on **all** training dates, not only named leader changes. 652 vs 60 groups in upload; 1,077 vs 98 in older cohort. Excludes incumbent and unknown; actual next-day ranks are labels only. Rank-prior residual learning and proxy-to-transition fine-tuning are shrunk toward current chart rank. Current rank-2 baseline places stale candidates behind all current tracks. Artist features use exact credited string, not resolved individual artist IDs.

| Cohort, true named changes | Method | Top-1 | Top-3 | Conditional NLL |
|---|---|---:|---:|---:|
| 2025 (28) | rank #2 | 19 | 27 | 1.2344 |
| | projection | 20 | 27 | 1.1804 |
| | proxy | 20 | 27 | 1.2319 |
| | selected v1 XGB | 18 | 26 | 1.2837 |
| 2021 (35) | rank #2 | 19 | 26 | 3.4500 |
| | original selected v1 linear | 16 | 25 | 2.9216 |
| | selected proxy | 19 | 27 | 2.9880 |

These diagnostics condition on known changed winners, not a deployable accuracy metric. Named top-1 does **not** consistently improve over rank #2. In 2025, projection and proxy gained one correct title vs rank2 but validation chose v1 XGB instead; in 2021 proxy ties baseline and improves NLL vs baseline, not vs v1 linear. Same fixed alert dates: 2025 selected ranker forces 11 named hits vs rank2 12 (9 vs 12 when allowing OTHER), 2021 proxy forces 9 vs rank2 9 (6 each when allowing OTHER). Selected alert policies correctly identify 9 and 6 named winners, plus 1 and 8 OTHER categories, respectively. Overall categorical alert accuracy 75.89%, 83.84% vs literal persistence 83.04%, 85.21%. All scores shown in summary JSON; no hidden model substitution.

## Release risk
29/92 changes were not in the 30-day candidate pool. All 29 were the first appearance of their track ID in the source archive; 26 arrived on Friday (8/10 upload; 18/19 older). This is NOT proof that these songs were then released for the first time (versions, inconsistent IDs, missing data). Audit motivated a supplemental calendar model after observing the historical data; report exploratory. Fit smoothed overall and Friday-vs-other conditional priors on training only; compare to v1 conditional logistic on validation. Both cohorts select Friday by conditional NLL. Test NLL:
- 2025: constant .58368, v1 .47343, Friday .47219.
- 2021: constant .64870, v1 .56464, Friday .36263.

Replacing only the unknown conditional probability in the already selected competition model, keeping hazard and relative named distribution fixed, yields:

| Holdout | Model | Overall NLL | Changed-day NLL | Argmax changed categories | Argmax named changes | Accuracy |
|---|---|---:|---:|---:|---:|---:|
| 2025 | previous transition | .58092 | 2.60521 | 0 | 0 | 82.14% |
| | competition | .58092 | 2.60521 | 0 | 0 | 82.14% |
| | competition + Friday risk | .58071 | 2.60396 | 2 | 1 | 83.04% |
| 2021 | previous transition | .71943 | 3.95396 | 3 | 1 | 84.38% |
| | competition | .69783 | 3.86559 | 6 | 2 | 85.48% |
| | competition + Friday risk | .66794 | 3.66357 | 7 | 3 | 85.75% |

Persistence top-1 accuracy 83.04% and 85.21% with zero changed categories. Probability model argmax produces modest actual named wins, not just threshold alerts. 2021 still trails earlier pre-transition evolution model overall NLL .62839, changed NLL 3.54412. No new market replay or evidence of profitability. No named prediction can identify a new track absent from available data. Need timestamped release announcements, scheduled candidates, artist-level history with identity resolution, and real as-of market quotes in fresh prospective evaluation.

## Reproduce
From repo root with datasets and previous transition outputs:
```sh
python -m astra.competition data/user-archive/mongo-us-complete.csv data/competition/music-upload --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12 --previous data/transition/music-upload
python -m astra.competition data/research/us-2017-2021-top100.csv data/competition/music-2017-21 --cutoffs 2019-12-31 2020-06-30 2020-12-31 2021-12-31 --previous data/transition/music-2017-21
python -m astra.release_risk data/user-archive/mongo-us-complete.csv data/competition/music-upload --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12 --previous data/transition/music-upload
python -m astra.release_risk data/research/us-2017-2021-top100.csv data/competition/music-2017-21 --cutoffs 2019-12-31 2020-06-30 2020-12-31 2021-12-31 --previous data/transition/music-2017-21
ASTRA_TEST_NEURAL=1 python -m unittest discover -s tests -t . -q
```
This is a research runner, not a live inference or automated execution service. Prior source and model artifacts remain intact.
