# Predicting the streams needed to take first place

December 26, 2026 · [Protocol](VOLUME_PROTOCOL.md) · [Scores](results/volume) · [Paper monitor](PAPER_MONITOR.md)

The one-day stream simulation named six more daily winners than persistence. Nine correct switches came from songs already on the chart and two came from announced debuts. The trading test is much weaker. Two established songs generated all the winning entries. Removing either winning date makes the unrestricted replay unprofitable.

## Who won the chart?

The US test covers January 1 through August 12, 2025. One day ahead means the latest chart was dated yesterday. Its publication can be well into the target day. Only the separate quote replay checks whether the chart was actually available at decision time. A correct OTHER category never counts as a named hit.

| Method | One day, correct / 224 | Changes caught / 38 | False switches | Brier ↓ | Two days, correct / 224 | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Persistence | 186 | 0 | 0 | .33929 | 169 | .49107 |
| Previous album model | 185 | 1 | 2 | .25800 | 166 | .37626 |
| New debut probabilities only | 187 | 3 | 2 | .25001 | 168 | .36924 |
| New race among established tracks only | 190 | 9 | 5 | .21943 | 166 | .35110 |
| Full race, raw momentum | 192 | 11 | 5 | .21048 | 168 | .34351 |
| **Full race, log momentum** | **192** | **11** | **5** | **.21057** | **168** | **.34355** |
| Validation-selected blend | 192 | 6 | 0 | .22168 | 170 | .33734 |

Daily multiclass Brier is the sum of squared probability errors over all candidates, averaged over dates. The raw and log versions share the established-song forecasts and differ in the launch inputs. The comparison offers no evidence the log transform itself caused the gain. The blend uses 50% simulation at one day and 75% at two days, selected on late 2024. A one-day embargo keeps the last H2 selection label at the first test origin.

The full model called 21 switches. On 16 of those dates the incumbent did lose, and on 11 it named the successor. Its accuracy gain was 2.68 percentage points. A paired seven-day block bootstrap gave a 95% interval of −0.45 to +6.25 points. Its Brier improvement over the previous model was .04742 (interval .0154 to .0852). The same one-day picks and net results survived three alternative seeds. Excluding April 18 and May 16, the full race got 190/222 against 186. The two additional hits attributed to the launch layer both came from those two Wallen dates. On the ten announcement dates the full model got 5/10 versus 2/10 for the previous model.

In the earlier 2021 replication, the one-day simulation scored 314/365 versus 311 for persistence, 309 for the old control and 313 for the blend. Five correct switches offset two unnecessary ones. There was no preview catalog or economic replay for 2021. Its control is the existing historical competition distribution, stored under the shared evaluator key dynamic_log. All intervals are exploratory. These periods have been studied before.

## What the volume model learned

The incumbent forecast uses XGBoost quantiles for log stream growth, calibrated separately at ranks 1, 2–5 and 6–30. An exit is bounded by the observed bottom-of-chart count during fitting. Exact error metrics exclude exits. Copying the latest incumbent count produced a one-day mean absolute error of 161,623 streams. The calibrated median reduced that to 96,522. At two days the corresponding figures were 223,681 and 140,443. The one-day nominal 80% intervals covered 84.8% of incumbents.

The new-release model estimates whether any song from a release will chart. Conditional on entry it combines a ridge model and boosted trees for peak streams relative to the trailing chart floor. Historical training uses 886 one-day lead-artist first-appearance groups. The one-day entry model had only 14 positives in 602 calibration groups. A first appearance can be a returning catalog track or a different song by the same artist. A joint day shock, sampled Friday residual and one peak per release drive the simulation. Position and guest strength distribute that peak across album tracks. Each target gets 32,768 draws. The previous model retains its total probability for unmodeled tracks and OTHER. Conditional race shares therefore differ from final probabilities.

| Announced 2025 winner | Median streams if charted | Actual | Chance to beat incumbent | Prior #1 | New #1 |
|---|---:|---:|---:|---:|---:|
| I Ain’t Comin’ Back | 1.82M | 1.96M | 67.8% | 14.3% | 43.7% |
| What I Want | 1.49M | 2.74M | 56.2% | 1.6% | 36.2% |
| Manchild | 1.29M | 3.31M | 27.3% | 1.6% | 21.8% |

The race picked the first two. It underestimated Manchild even at the 90th percentile. Of 830 proposed tracks, 48 matched the chart and 29 were on the same Wallen album. The other 782 have unknown streams. Chart entry measures matched appearances, so identity errors can look like nonentries. Among 20 observed release groups over nine dates, the one-day peak error fell from 645,740 streams for a market-scaled historical Friday median to 460,152. With equal weight per date the comparison was 620,764 to 446,189. Excluding both Wallen dates leaves 14 groups on seven dates, with error of 540,253 versus 629,082. Intervals covered 17/20 peaks overall.

## Historical paper replay

Same first eligible candle closes, date and rule checks, fixed YES policy and fee assumptions as the [album study](ALBUM_FINDINGS.md). One-contract assumed depth, $100 starting cash, $1 cost limit per entry, $10 aggregate open cost and 2¢ minimum modeled edge after fees. The historical policy uses cent rounding. These are hypothetical fills. No orders were sent.

| Window | Quotes / dates | Full race Brier | Midpoint Brier | Full race wins / entries | Net | Positive bids only, net |
|---|---:|---:|---:|---:|---:|---:|
| H1 target day | 147 / 24 | .02688 | .02057 | 2 / 11 | +$0.29 | +$0.46 on 9 |
| H2 advance | 10 / 2 | .02302 | .01328 | 0 / 1 | −$0.09 | −$0.09 on 1 |
| H2 later | 22 / 2 | .01046 | .02221 | 0 / 1 | −$0.08 | −$0.08 on 1 |

The two H2 windows overlap. Never add their profits. H1 spend was $1.71. The previous model lost $1.48 and the blend lost $0.81. The established-song simulation alone made $0.26, or the same $0.46 on positive bids as the full race. Only 44 H1 quotes had a positive bid. All 121 H1 contracts offered at 10¢ or less expired NO, including all seven purchased (−$0.54). The one quoted announced H1 winner cost 90¢, above the model estimate. The two wins were luther at 60¢ and NOKIA at 15¢.

Holding trades fixed and recalculating fees for 1¢, 2¢ and 3¢ worse fills leaves +$0.18, +$0.07 and −$0.06. Omitting February 8 leaves −$0.09 and omitting April 26 leaves −$0.39. Even with positive bids only, omitting April 26 leaves −$0.22. These are post hoc diagnostics. Selecting the one-day race for prospective observation used this evidence. Only fresh observations can test that selection.

## Reproduce

Extract the private volume results archive into a clean study checkout. It contains the input and output paths plus file digests. The live model package and ongoing ledger stay separate. The study used Python 3.12, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0, scikit-learn 1.8.0 and XGBoost 3.5.0.

```bash
python -m pip install -e ".[dev]"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m examples.volume.study --cohort h1
python -m examples.volume.study --cohort h2
python -m examples.volume.study --cohort historical
python -m examples.volume.evaluate --horizon 1
python -m examples.volume.evaluate --horizon 2
python -m examples.volume.stress
python -m unittest discover -s tests -t .
```

The evaluator checks the original forecasts, contract universe, captured prices, market times, chart times, prior decisions and fee totals. See data/volume for per-date predictions, launch diagnostics and ledgers. A fresh rebuild reproduced both complete replay summaries. The cached and full conditional error computations differed only in floating-point rounding.
