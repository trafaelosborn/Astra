# Astra album releases and historical market replay

December 26, 2026 · [Study design](ALBUM_PROTOCOL.md) · [Scores, sources and diagnostic tables](results/album-study)

**The model ranked releases more accurately. Its paper trades still lost money.** The new estimates changed neither the overall winner picks nor the simulated orders in either main replay. The reused 2025 sample contains only ten dates with strict announcement evidence. Prior knowledge of historical outcomes makes this exploratory.

## What changed

The comparison keeps the old chart forecasts and the frozen single announcements. A review of 30 shortlisted albums found 19 with complete lists and publisher-reported publication and update timestamps before UTC midnight. Sixteen lists came from 2024 and three came from 2025. We retained 314 exact-timestamp track records before filtering. The 2025 sources include [Djo](https://pitchfork.com/news/stranger-things-joe-keery-announces-new-djo-album-shares-new-song-listen/), [Morgan Wallen](https://bigloud.com/morgan-wallen-confirms-tracklist-to-fourth-studio-album/) and [Miley Cyrus](https://rollingstoneindia.com/miley-cyrus-unveils-something-beautiful-track-list-featuring-brittany-howard-naomi-campbell/). Later tracklists, uncertain digital editions and date-only evidence are recorded separately. The source times cannot prove what an independent archive would have shown. Credits are only as complete as contemporary reports. Existing songs can appear under revised titles.

The shortlist uses the earlier, two-day chart for both main horizons. Availability requires both the weekly preview and the full tracklist. Album songs already present anywhere in the chart archive through the origin are excluded, alongside duplicate singles. Of the 62 source tracks in 2025, ten had already appeared. The test universe now has 778 singles and 52 album tracks on the ten preview dates. Outcome matching treats parenthetical “with” and “feat.” as equivalent while retaining the original IDs. This recovered Alex Warren's Bloodline in the chart and fixed a previously charted Ice Spice song in the 2024 album pool. The old 5/8 ranking statistic used a different denominator. The original singles forecast probabilities replicate within 1e-12.

The classifier uses an artist's historical first chart appearances, stream share, current competition and calendar. It learns from each lead artist's strongest new entry per day. The target is top five conditional on a chart appearance. First chart appearance can follow actual release. After a 180-day warmup, the training set through December 2023 contains 886 artist-days with 46 positives at one day and 892 with 47 positives at two days. Earlier debut evidence decays with a 180-day half-life. The previous 28 days and latest seven days supply uncompressed growth and the scale-50 logarithmic hype transform. An artist's old catalog can reflect events unrelated to the new track.

One score per album keeps total weight independent of track count. The within-album weights use the strongest guest's improvement in log odds over an otherwise uncharted act multiplied by 0.35, exponentiated and divided by the square root of track position. Guest strength can also lift singles. Those are modeling assumptions. Dynamic allocation converts summed release odds to a probability via a fitted offset and rescales the rest of the field, preserving relative probabilities across known songs and residual OTHER. The offset matches an early 2024 rate shrunk toward one third of the historical Friday debut-leader frequency with ten prior weeks. Both horizons had zero covered launch winners in just eight and seven calibration weeks respectively. This estimate leans heavily on its prior.

A supplemental attention variant uses historical daily user views from the English Wikipedia [pageviews API](https://wikitech.wikimedia.org/wiki/Analytics/AQS/Pageviews). Of 61 mapped artists, 59 returned some data. It uses a seven-day to preceding 28-day ratio, a 50-view smoothing term, and a half-weighted log lift bounded by a factor of two. Coverage requires past top-ten evidence and the full window ending four calendar days before target. Missing values have neutral effect. Only 15 test release groups have usable attention estimates. Pageviews are retrospective and can include other publicity. Historical pre-save counts were unavailable for comparable coverage. No contemporary totals were substituted.

## Ranking versus winner probabilities

The question for the release ranking is which song, among all listed candidates, would finish highest. A week counts if at least one listed release charted. Ties do not earn a unique first. July 4 had no matched release. Two weeks had only one listed song chart, though the forecasts ranked the full list including every non-charting candidate. On March 21 and August 1 the highest matched songs reached only #86 and #84.

| Model | 2025 H1 first among releases | H2 first | H1 chart Brier | H2 chart Brier |
|---|---:|---:|---:|---:|
| Frozen singles | 5/9 | 5/9 | 1.00616 | .92267 |
| Add albums, equal shares | 5/9 | 5/9 | 1.00562 | .92135 |
| Add guest and position weights | 6/9 | 6/9 | 1.00459 | .91910 |
| Debut model, fixed mass, no velocity | 8/9 | 7/9 | .99800 | .91686 |
| Fixed mass, logarithmic | 9/9 | 8/9 | .99822 | .91737 |
| Dynamic mass, no velocity | 8/9 | 7/9 | .96178 | .89637 |
| Dynamic mass, raw velocity | 8/9 | 7/9 | .96167 | .89640 |
| Dynamic mass, logarithmic | **9/9** | **8/9** | .96332 | .90013 |
| Add Wikipedia attention | 8/9 | 8/9 | .97588 | .91238 |

Chart Brier is the mean daily sum of squared errors across mutually exclusive outcomes on all ten catalog dates. Lower scores are better. It ranges from zero to two. All models face identical labels including zero baseline probability on newly added album songs. Binary market Brier has a different scale. The old model has undefined finite log loss on this enlarged universe. See the score JSON for all ten variants.

In the July–December 2024 diagnostic, dynamic log got 4/11 at H1 and 3/11 at H2. The raw comparison got 4/11 and 4/11. In 2025 the log transform moved Owa Owa ahead of Cops & Robbers on May 30, gaining one ranking at each horizon. Its probability scores were slightly worse than raw across both main horizons. Dynamic allocation left ranking unchanged versus fixed log, while improving the mean 2025 chart Brier on the preview dates. Each horizon improved on five dates and got worse on five. A post-hoc check dropping both Wallen dates reverses the average change against singles to +.00159 at H1 and +.01319 at H2. The gain depends on very few observations.

| 2025 eventual #1 | H2 singles forecast | H2 dynamic log | Rank among eligible releases |
|---|---:|---:|---:|
| I Ain’t Comin’ Back, April 18 | 3.21% | 13.60% | 1/93 |
| What I Want, May 16 | absent | 1.68% | 1/124 |
| Manchild, June 6 | 6.34% | 1.63% | 1/106 |

The April 18 allocation for all announced releases rose from 11.96% to 23.95% at H2. On May 16 the Wallen album received 12.36% total across 29 eligible songs. With that total fixed, the post-hoc order-only split gave What I Want 0.79% and second place. Guest history alone put it first at 0.94%. Both together gave 1.68%. No new release led the entire field. On all 224 days, counting only correctly named songs, H1 hit 185 versus 186 for persistence and H2 hit 166 versus 169. The H1 category score of 186 includes one correct unnamed OTHER. H1 had 38 changes, of which one was correctly named overall. H2 named zero of 55 changes. No overall winner pick changed from the singles control.

## Kalshi

The [historical candles](https://docs.kalshi.com/api-reference/historical/get-historical-market-candlesticks) were matched by settlement rule, chart date, credit and title. Forecast inputs had to precede the quote. H1 uses release-day chart publication evidence and hourly closing quotes. H2 uses the chart dated two days earlier with verified publication and minute closes before UTC midnight. A later H2 window was scored separately. Prices represent closing quotes, with no order-book depth. The replay uses one indicative contract at most per market, a $1 cost budget, $10 open-cost limit and a two-cent minimum advantage after modeled fees. The simulation assumes 7% × price × (1 − price), rounded up to a cent. No actual orders were sent.

| Window | Quotes / dates | Singles Brier | Dynamic log Brier | Midpoint Brier | Paper net / spend |
|---|---:|---:|---:|---:|---:|
| Release day | 147 / 24 | .05317 | .05156 | .02057 | −$1.48 / $2.48 |
| Release day, positive bid | 44 / 18 | .17665 | .17142 | .06637 | −$1.41 / $2.41 |
| Before midnight UTC | 10 / 2 | .13056 | .10398 | .01328 | −$0.32 / $0.32 |
| Before midnight, positive bid | 5 / 2 | .25178 | .19999 | .02604 | −$0.24 / $0.24 |
| Later 00–04 UTC | 22 / 2 | .05937 | .04726 | .02221 | −$0.32 / $0.32 |
| Later, positive bid | 8 / 2 | .15835 | .12574 | .04948 | −$0.28 / $0.28 |

The prior replay accepted zero bids in 103 of 147 release-day rows and 5 of 10 advance rows. The positive-bid sensitivity keeps the same first quote times and discards zero bids. The main 147 and 10 quote sets were independently reproduced from archived candles. The only new-release contract with a usable ask in either main set was I Ain’t Comin’ Back, already offered at 91 cents before UTC midnight. Each variant made the same paper entries. After omitting April 18 the release-day advantage over singles disappears when weighting dates equally. The horizons overlap and cannot be added as independent bets.

The What I Want contract opened May 16 at 00:19:33 UTC. All six recorded minute closes in the later window had $1 YES asks. The first observed closing ask below $1 occurred at 04:53 UTC at 96 cents with a 36-cent bid. It is excluded from every window. The May 15 chart became verifiable too late for a release-day replay on May 16.

A further post-hoc check refit the launch models and reran the album shortlist using the chart four days prior. It used only announced titles, without extending incumbent forecasts. Five of ten dates had timely chart evidence and two produced seven quote matches. Six Miley Cyrus contracts had zero bids and 55-cent asks. Manchild had a 35-cent bid and a 95-cent ask against a 2.34% model probability. No orders qualified. This diagnostic is separate from the main replays.

## Reproduction

Extract the private data archive in a clean checkout of this commit. It contains the frozen chart, announcement and pageview tables, previous model probabilities, market data, per-date diagnostics and ledgers, with a SHA-256 manifest. Run from the repository root in a Python 3.11+ environment. None of the following study commands fetches new external data.

```sh
python -m pip install -e ".[dev]"
python examples/album_study/shortlist.py
python examples/album_study/study.py --horizon 1
python examples/album_study/study.py --horizon 2
python examples/album_study/replay.py --horizon 1
python examples/album_study/replay.py --horizon 2
python examples/album_study/diagnostics.py
python examples/album_study/older_chart.py
python -m unittest discover -s tests -t . -q
```

Optional data refreshes change provenance. The attention script requests public Wikipedia views. Market scripts use explicit --fetch to fill missing candle files. The manual press source review is preserved in the audit tables. This is a research runner with no live execution. A future assessment needs prospectively timestamped releases, examples from more artists and executable price and depth observations.
