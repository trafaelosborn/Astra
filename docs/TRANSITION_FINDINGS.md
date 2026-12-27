# Astra leadership-transition study and real sequence LSTM
December 26, 2026 — exploratory retrospective paper experiment. No live orders.

## Design
Protocol: [TRANSITION_PROTOCOL.md](TRANSITION_PROTOCOL.md). Unlike the original single-timestep LSTM, the new TensorFlow models consume **14 calendar days** with masks for missing charts and candidate absence. The 30-day candidate history and date splits match the evolutionary ablation. Three events factor probability:
- h: current #1 loses (binary daily hazard);
- u: absent/unseen winner given a change (shared calibrated logistic);
- r: categorical ranking over named challengers given a named change.
Incumbent mass 1-h; OTHER h*u; each challenger h*(1-u)*r_i. Calibrate on a separate time block. Candidate label never used to choose its conditional path at inference. In the music holdouts all 29 OTHER winners were absent from the 30-day pool; OTHER is a category, not a named contract.

Regression and XGBoost stages, actual recurrent hazard (2,849 parameters) and challenger (2,385 parameters) neural networks, and three fixed convex ensemble probabilities were compared. CPU TensorFlow 2.18.1, Keras 3.16.0, NumPy 2.0.2, 16 LSTM and 16 dense units; 20 epochs hazard, 12 challenger. Named-change training counts were 60 (upload) and 98 (historical), despite tens of thousands of candidate rows. This is a small effective sample. Archive and prior results unchanged. No sample rebalancing of test outcomes. Actual .keras files and scale states are in the private deliverable. This is a retrospective runner, not live deployment or a fully serialized three-stage inference service.

## Probability evaluation (validation-selected, not best-in-test)
Same holdouts as before; these are already examined historical data, not genuinely untouched/prospective evaluation.

| Cohort | Model | Log loss | Changed-day log loss | Top-1 accuracy | Changed days correct (argmax) | Named change correct |
|---|---|---:|---:|---:|---:|---:|
| 2025 upload, 224 days / 38 changes | Persistence prior | .73943 | 3.63578 | 83.04% | 0 | 0 |
| | Previous evolution XGB phase | .62560 | 3.11532 | 83.04% | 0 | 0 |
| | New **XGB** transition (selected) | .58092 | 2.60521 | 82.14% | 0 | 0 |
| 2021, 365 days / 54 changes | Persistence prior | .73826 | 4.36462 | 85.21% | 0 | 0 |
| | Previous evolution linear seasonal | .62839 | 3.54412 | 85.21% | 0 | 0 |
| | New **linear** transition (selected) | .71943 | 3.95396 | 84.38% | 3 (incl. 2 OTHER) | 1 |

Upload selected: 21.44% relative lower overall NLL and 28.35% lower changed-day NLL vs persistence; changed-day NLL 16.37% below prior evolution. Exploratory 2,000 resample, 14-observation moving block bootstrap on full dated sequence, retaining change labels in each sampled block: changed-day NLL difference vs persistence +1.03057, 95% [.74471,1.27595]; vs prior evolution +.51011 [.15847,.82262]. Overall vs prior evolution +.04468 interval [-.01525,.12038]. Not adjusted for multiple looks or test reuse.
2021 selected: 2.55% lower NLL vs persistence, but worse than prior evolution, including on changed days. Changed-day advantage vs persistence uncertain (interval [-.07810,.94743]). See paired diagnostics.

## Leadership alerts
Separate decision policy, not the calibrated maximum probability. The threshold selected by validation maximized correctly named replacements subject to <=20% false-alert rate on unchanged validation dates. Each cohort's threshold and model were frozen before test. False alarms and total accuracy must be shown.

| Test cohort | Alert model/threshold | True changes | Alerts | Correct change alerts | False alerts | Correct named replacement | Correct OTHER | Overall categorical alert-policy accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2025 | XGB, .30 | 38 | 44 | 22 | 22 | 9 | 0 | 77.23% |
| 2021 | Linear, .375 | 54 | 42 | 19 | 23 | 3 | 6 | 81.37% |

2025 change recall 57.89%, precision 50%, false-alarm rate 11.83% over the 186 unchanged days, AUROC .8501; 2021 recall 35.19%, precision 45.24%, false-alarm rate 7.40%, AUROC .7920. The max-probability XGB model still defaults to the incumbent on true changes in the 2025 test; these 9 named winners are from the validated alert strategy. It trades overall accuracy for detecting rare outcomes. This is not profitability. A literal persistence strategy can never name a replacement.

**Same-alert rank diagnostic:** on the *identical* fixed alert dates, simply naming the top-ranked available challenger (rank-2, or inverse-rank-prior named argmax) would have caught 12 named replacements in 2025 and 7 in 2021, compared with 9 and 3 from the factored model's actual challenger choice including OTHER. Previous evolution's forced-named argmax would catch 11 and 6. This is an after-the-fact comparator, not a separate selected model; it isolates the bottleneck and illustrates that the current learned challenger stage has not beaten a simple rank heuristic. On all named change days (oracle conditions, not actionable), new selected named argmax gets 18/28 and 16/35, prior rank heuristic 19/28 and 19/35, previous evolution 20/28 and 17/35. Hazard signal is the principal achievement.

## Recurrent experiment
| Cohort | Learner | Overall NLL | Change NLL | Change hazard AUROC |
|---|---|---:|---:|---:|
| 2025 | XGB | .58092 | 2.60521 | .85010 |
| | LSTM | .83090 | 3.1934 | .5364 |
| | 25% LSTM + 75% XGB | .6104 | 2.6349 | .8059 |
| 2021 | XGB (not selected) | .6085 | 3.4645 | .8541 |
| | LSTM | .8206 | 4.5772 | .6496 |
| | 25% LSTM + 75% XGB | .6261 | 3.5386 | .8407 |

LSTM did not win model selection and adding it generally degraded XGB probability scores. On 2021 test XGB and the 25% LSTM ensemble each got 5 unconditional changed-category hits (3 named) and 86.30% overall, but validation preferred linear. Under the fixed threshold, 25% LSTM ensemble had 8 change-category hits with just 2 false alerts and 86.85% overall; not a validated winner, do not select post-hoc. Model complexity and few examples are likely issues, not proof that neural sequence models are intrinsically wrong. Future experiment: multitask stream growth/departure pretraining, much stronger regularization, component-specific comparisons, named challenger baseline, prospectively logged data.

## Kalshi repeated offline replay
Same 146 indicative two-sided historical candle quotes on 24 dates (17 YES) and same fixed paper policy; no new independent market evidence and no live trades. New selected XGB contract Brier .04608 vs previous evolution .05864 and market midpoint .02063. Date-balanced .08062 vs market .03402. 14 hypothetical one-contract fills, 1 win, $2.50 spent including assumed fees, -$1.50 net. Previous evolution -$1.63 on same quote sample; small samples not useful for claiming economic edge. Market still materially better; depth, fee schedule, title/artist/version matches and actual quote availability not independently verified beyond earlier audit. No user funds used.

## Reproduce
Install Astra and TensorFlow (2.18.1 CPU used in this run), reconstruct data from previous research package:
```
python -m astra.transition data/user-archive/mongo-us-complete.csv data/transition/music-upload --cutoffs 2023-12-31 2024-06-30 2024-12-31 2025-08-12 --previous data/evolution/music-upload
python -m astra.transition data/research/us-2017-2021-top100.csv data/transition/music-2017-21 --cutoffs 2019-12-31 2020-06-30 2020-12-31 2021-12-31 --previous data/evolution/music-2017-21
python examples/transition/paired_diagnostics.py
python examples/transition/replay_market.py
ASTRA_TEST_NEURAL=1 python -m unittest discover -s tests -t . -q
```
62 tests passed with neural integration explicitly enabled. Includes simplex, missingness and temporal prefix tests; actual LSTM trained and saved in the observed studies. No original archives altered. Code supports working research backtest, not live execution or forecasting on unlabeled input. Fix CPU-only TensorFlow distribution metadata in original ensemble training to permit enabled legacy round-trip test.
