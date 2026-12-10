# NBA Betting Prediction Model

Predicts NBA win probability, point spreads, game totals and player props, compares them to sportsbook lines, and flags positive expected value (+EV) bets.

> Built as a portfolio project. Model outputs are estimates, not betting advice.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Data pipeline: clean game-level dataset, 10 seasons | ✅ Done |
| 2 | Win probability: Elo, then logistic regression, walk-forward backtest on log loss | ✅ Done |
| 3 | Spread and totals: XGBoost, calibrated against closing lines | ✅ Done |
| 3b | Injuries: player values, missing value per game, official injury reports | ✅ Done |
| 4 | Odds comparison: implied probability vs. model, daily +EV table | ✅ Done |
| 5 | Player props: minutes model + XGBoost for pts/reb/ast | ✅ Done |
| 6 | Tracking: bet log, ROI, calibration charts | ✅ Done |

Later: line movement (the saved odds snapshots), public betting %, social sentiment, breaking injury alerts.

## Results at a glance

| Question | Answer |
|---|---|
| Can it predict games? | Yes. 67% of winners on the 2023-26 holdout, log loss 0.599 (Elo alone 0.611). |
| Do injuries help? | Yes, and the official 5 PM report captures the whole gain (log loss 0.620 → 0.613). |
| Does it beat the closing line? | No. Market log loss 0.619 vs. model 0.634; the model adds nothing measurable on top. |
| Player props? | Minutes error 12% below recent averages, calibrated over/under probabilities; not yet tested against prop prices. |
| So where's the +EV? | Line shopping: one book's price beating the consensus of all books. The model's view is shown for context. |

The honest result is the portfolio point: the pipeline is leak-free and walk-forward throughout, and it measures that the closing line is very hard to beat.

## Daily workflow

```bash
python scripts/daily_ev.py               # refresh data, game odds (3 credits), +EV table, log
python scripts/daily_props.py --games 2  # player props for the next 2 games (4 credits a game), log
python scripts/slip.py                   # best slip: +EV bets ranked, with quarter-Kelly stakes
python scripts/slip.py --check "ORL -8.5" "DAL ML" --price +260   # is this parlay worth it?
python scripts/slip.py --legs 2 3 6      # best 2-, 3- and 6-leg slips and their chance of hitting
python scripts/log_bet.py --date 2026-12-10 --matchup "NYK @ CHA" --market spreads --side NYK --line -4.5 --price -110
python scripts/track.py                  # next day: grade bets and logged lines, ROI, CLV, charts
```

Running `daily_ev.py` again near tip-off gives every logged bet a closing price to measure closing-line value against. The free Odds API plan has 500 credits a month.

## Quick start

```bash
pip install -r requirements.txt
python scripts/build_dataset.py        # game + player logs, ~10 seasons, about 1 minute
python scripts/backtest_win_prob.py    # Phase 2: tune Elo, walk-forward backtest
python scripts/backtest_spread_total.py  # Phase 3: margin/total models vs. closing lines
python scripts/validate_injury_reports.py --every 1  # official injury reports (~1,100 PDFs, first run ~20 min)
python scripts/backtest_injury_report.py # injury features using only the 5 PM report
python scripts/backtest_moneyline.py     # Phase 4: model vs. closing moneylines, anchor weights
python scripts/daily_ev.py               # today's +EV table (needs ODDS_API_KEY in .env; 3 credits)
python scripts/backtest_props.py         # Phase 5: minutes and stat models, over/under calibration
python scripts/daily_props.py --games 2  # player-prop table for the next 2 games (4 credits a game)
python -m pytest                       # unit tests
jupyter notebook notebooks/
```

`build_dataset.py` caches each season in `data/raw/games/`; later runs only re-download the season in progress.

## Data (Phase 1)

`data/processed/games.parquet` has one row per game: regular season, play-in and playoffs, 2017-18 to today (about 11,900 games).

| Column group | Examples |
|---|---|
| Identity | `game_id`, `game_date`, `season`, `season_type`, `home_team`, `away_team` |
| Targets | `home_win`, `margin` (home minus away), `total` |
| Box score (per side) | `home_pts`, `home_fga`, `home_fg3a`, `home_tov`, `home_off_rtg`, ... |
| Game context | `possessions`, `pace` (per 48 min), `num_ot` |
| Pre-game schedule facts | `home_rest_days`, `home_is_b2b`, `rest_diff`, `home_team_game_num` |
| Flags | `is_neutral`, `is_playoffs`, `no_crowd_season` |

`data/processed/team_games.parquet` has the same games in long form (one row per team per game, with opponent stats). Rolling team features are built from this table.

### Data decisions

- **Leakage:** this table holds only facts known before tip-off (date, teams, rest) and final results. Features that summarize past games are built in later phases with a strict shift, so a game never sees its own result.
- **Neutral-site games** (international games, NBA Cup semis and final in Las Vegas) list both teams as away. They're kept with `is_neutral = 1`, with the lower team id put in the home slot. Models use no home-court advantage for these games.
- **No-crowd seasons** (2019-20 bubble, 2020-21) had much weaker home-court advantage and are flagged so models can account for it.
- **Rest days** are `NaN` for a team's season opener and not capped in the raw table (the 2020 bubble restart is a 146-day gap). Cap them when building features.

### Why not nba_api's HTTP client?

stats.nba.com stalls requests it treats as bots: no error, just a read timeout. From the development network, nba_api's `requests`-based client hangs even with browser headers, while `httpx` with the same headers works. `src/nba_model/data/nba_stats_client.py` is a small `httpx` client for the stats endpoints.

## Findings so far (regular season, excluding neutral sites)

- Home teams win about 55% of games and by about 2 points on average. The edge shrank in the no-crowd seasons.
- Average game total rose from about 212 (2017-18) to about 230 (2025-26), so totals models need recent data or a time trend.
- Rest matters. When only the away team is on a back-to-back, the average home margin rises from +1.8 to +4.1. When only the home team is, home teams win 49.7% of games.
- Home margin has a standard deviation of about 15 points. That spread sets how a predicted margin turns into a cover probability.

## Win probability (Phase 2)

Each test season is predicted by models fit only on earlier seasons.

| Seasons | Role |
|---|---|
| 2017-18 | Elo warm-up only |
| 2018-19, 2019-20 | Elo tuning; first training data |
| 2020-21 to 2022-23 | Test, and used to pick the regression strength |
| 2023-24 onward | Holdout, never used for any choice |

**Models**
- **Elo:** home-court advantage (none at neutral sites), margin-of-victory multiplier damped for favorites, and 70% of each rating carried between seasons. Tuned values: K = 17, home advantage = 50 Elo points.
- **Logistic regression:** Elo's implied log-odds plus recent form (exponentially weighted net rating), season-to-date net rating (shrunk early in the season), rest and back-to-backs.
- **Logistic regression + injuries:** the same plus player availability (see [Injuries](#injuries-and-player-availability)).

**Out-of-sample results** (log loss: lower is better; a coin flip scores 0.693)

| | All test seasons (8,115 games) | Holdout 2023-24 onward (4,301 games) | Holdout accuracy |
|---|---|---|---|
| Home win rate baseline | 0.688 | 0.689 | 54.6% |
| Elo | 0.626 | 0.611 | 66.1% |
| Logistic regression | 0.623 | 0.607 | 66.5% |
| **+ injuries** | **0.615** | **0.599** | **67.2%** |

The logistic regression beats Elo in every holdout season, and injury information improves it in every season. Calibration is close; see `reports/phase2_calibration.png`.

![Calibration](reports/phase2_calibration.png)

**Known limits**
- Predictions overrate home teams by about 1-2 points of probability because home-court advantage has shrunk since the training seasons. Weighting recent seasons more reduced the bias but made log loss worse, so it's off.
- NBA closing moneylines typically score around 0.60 log loss. With injuries the model reaches about that level on the holdout seasons; Phase 4 compares against actual market prices.

Leakage is tested directly: changing a game's result must not change that game's own Elo or rolling features (`tests/test_phase2.py`).

## Spreads and totals vs. the closing line (Phase 3)

Ridge regression and XGBoost predict home margin and total points, walk-forward by season. Free closing lines from the [Sportsbook Review odds archive](https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba/nbaoddsarchives.htm) (2017-18 to January 2023, 6,920 games matched) are the benchmark.

**Model vs. closing line on the same 4,300 games** (mean absolute error, points)

| | Margin | Total |
|---|---|---|
| Closing line | **10.36** | **14.36** |
| Ridge, box-score features only | 10.79 | 15.13 |
| Ridge + injuries (primary) | 10.62 | 15.12 |

Injury features close about 40% of the margin gap but don't help totals. Regressing outcomes on both the line and the model still gives the model a weight near zero: the closing line already has everything the model knows.

**Line calibration and ATS backtest.** A logistic regression fit on earlier seasons maps "model minus line" to P(cover) and P(over); a bet is placed when that probability beats the 52.38% break-even at -110. The fitted slopes are near zero, so the calibrator recommends almost no bets, which is correct for a model with no edge over the line. Most bets it does place are 2020-21 totals, which lost: early that season the model carried bubble-era scoring levels forward and the line was right.

![Edge vs outcome](reports/phase3_edge_vs_outcome.png)

**Takeaways**
- The closing line is efficient against public box-score information. A real edge has to come from information that isn't fully priced in yet, such as injury and lineup news.
- XGBoost doesn't help at this data size (about 1,300 games a season); ridge matches or beats it.
- The value of this phase is the evaluation framework: it correctly says "no bet" when there is no edge.

**Choices made after seeing test results:** ridge as the model compared against the line and shallower XGBoost trees (based on 2019-20 and 2020-21 only); no intercept in the line calibrator, which had learned "overs hit" from the bubble season. All are noted in the code.

**Data gap:** the free archive ends in January 2023. Lines from 2023 onward need The Odds API's paid historical endpoint, or collecting them going forward on the free tier (Phase 4).

## Injuries and player availability

**Player value.** Each player gets a value per game: expected minutes × (per-minute [Game Score](https://www.basketball-reference.com/about/glossary.html) − replacement level), using only earlier games. Ratings are shrunk toward replacement for players with few games. The current top five are Wembanyama, Dončić, Antetokounmpo, Jokić and Gilgeous-Alexander.

**Missing value.** A team's roster for a game is its recent rotation (players whose last game was for this team, within its last 15 games). Roster players not in tonight's box score were out; their summed value is `missing_value`. A second feature, `missing_vs_recent`, compares tonight's absences with the stretch the team's form was measured over, so a star returning from injury counts as a boost.

**Official injury reports.** `data/injury_report.py` downloads and parses the league's PDF reports (both the pre-2025 and the newer format) for every game day since 2021-22: 1,104 days, 69,077 rows, 92% matched to players. What happened to listed players:

| Status at 5 PM ET | Listed | Missed the game |
|---|---|---|
| Out | 46,668 | 99.8% |
| Doubtful | 1,141 | 98.1% |
| Questionable | 8,409 | 49.9% |
| Probable | 2,858 | 8.9% |

**Is the box-score feature hindsight?** Partly: 24% of box-score missing value wasn't on the 5 PM report. That includes coach's decisions, late scratches and fringe players. The honest test trains on box-score features, then scores each game using only the 5 PM report (each player's value × P(miss | status)):

| Win probability, 6,940 games since 2021-22 | Log loss |
|---|---|
| No injury information | 0.620 |
| **5 PM injury report only** | **0.613** |
| Box-score absences (hindsight) | 0.612 |

The whole gain holds up with pre-game information alone. (Roster players not on the report get a 7% miss chance, the value-weighted rate measured for unlisted players.) Against the closing line (1,984 games with free lines), the report-based model improves margin error from 10.82 to 10.70, but the line (10.40) still wins: it also sees the final inactive list, lineups and late money. An edge is most plausible **before** the market fully adjusts to injury news, which needs line-movement data (Phase 4).

**Note:** the status miss rates were estimated on the same 2021-26 reports used in this test. They are stable status-level averages, but strictly they're in-sample.

## Model vs. market and the daily +EV table (Phase 4)

**Backtest against closing moneylines** (free SBR archive, 3,156 games, December 2020 to January 2023, bookmaker margin removed):

| | Log loss |
|---|---|
| **Market (no-vig closing moneyline)** | **0.619** |
| Model with injuries | 0.634 |

Fitting `logit(p) = w_market·logit(market) + w_model·logit(model)` gives a model weight of −0.05, with a 95% bootstrap interval of −0.25 to 0.18. The model adds nothing measurable beyond the market. Betting the raw model at closing prices whenever it saw 2%+ EV lost 0.6% over 2,333 bets.

**So the daily table follows the market.** `scripts/daily_ev.py`:
1. refreshes this season's game and player logs,
2. fetches current odds from 7 US sportsbooks (The Odds API; 3 credits a run, 500 free a month) and saves a snapshot,
3. predicts each game with the latest official injury report,
4. removes the vig and takes the median fair probability across books,
5. flags a bet only when the best available price has at least 2% EV against the market-anchored probability.

Anchor weights whose interval includes the neutral value (market 1, model 0) are set to it, and the model is never faded. Right now that means flags come from **line shopping**: one book's price beating the consensus of the others. The table also shows the model's own probability, its disagreement with the spread and total, and who is out, for context. On the first run (December 10, 2026 slate) there were no flags; the best line-shopping value was about +1%.

**Known issue:** the totals model runs 4-8 points above market totals this season (scoring is down and the model adjusts slowly). Raw totals predictions are shown but don't drive flags.

**Why save snapshots?** Line movement is the next test. If the model has an edge anywhere, it's most likely on early lines, before the market prices in injury news. The free plan has no historical odds, so the snapshots build that history.

## Player props (Phase 5)

Every player-game gets pre-game features: recent averages and per-minute rates, minutes trend and volatility, rest, games missed since the last appearance, plus team context (pace, opponent defense, Elo edge for blowout risk, teammates' missing value). XGBoost models for minutes, points, rebounds, assists and threes are trained walk-forward (fit on 2018-19 up to the prior season) and tested on 172,865 player-games from 2020-21 to 2026-27. Predictions assume the player plays, as props are voided otherwise.

| Mean absolute error | Recent average | XGBoost | Change |
|---|---|---|---|
| Minutes | 5.31 | **4.66** | −12% |
| Points | 4.63 | **4.45** | −4% |
| Rebounds | 1.92 | **1.86** | −3% |
| Assists | 1.32 | **1.29** | −2% |
| Threes | 0.87 | **0.86** | −1% |

**Over/under probabilities** come from the actual errors of past predictions with a similar projection, which captures the heavy low tail from early exits better than a negative binomial (points log loss 0.658 vs. 0.661). With no free archive of prop lines, calibration was checked at half-point lines near each projection: predicted and actual over rates agree within about 1 point in every well-populated bin.

**Live:** `scripts/daily_props.py` pulls points/rebounds/assists/threes props for the next few games (4 API credits a game), projects every roster player with under a 50% chance of missing per the latest injury report, and compares the model's P(over) with the consensus fair price. As with game markets, **flags come only from line shopping**: the props model has no market backtest yet, so its disagreements with the market are shown but don't trigger bets. Every props fetch is saved so that test can run once results accumulate.

## Slip builder

`scripts/slip.py` turns the latest daily tables into a betting slip:
- **Best slip:** every line with 2%+ value at the best price (3+ books) on games not yet started, best first, one side per market, with a quarter-Kelly stake capped at 2% of bankroll. On most days the honest answer is one bet or none.
- **Slip checker** (`--check`): legs in plain text (`"ORL ML"`, `"bitadze u7.5 pts"`, `"CHI@ORL over 221.5"`). It shows each leg's fair chance and value, the chance all legs hit, the fair parlay odds, and the value at the odds the book offers (`--price`). Same-game legs are flagged: their outcomes are linked, so the independent-legs math doesn't hold and no stake is suggested.
- **N-leg slips** (`--legs 2 3 6`): the best parlay of each size from different games, by highest value and by highest chance of hitting. Each shows the chance all legs hit, fair odds, the estimated payout at one book (legs with their own edge at their real price, the rest at typical margins of 4.5% for games and 7% for props) and how many legs have an edge of their own. On a typical slate every size loses value once legs without an edge are added: a 6-leg "safe" slip of favorites hits about 10% of the time and gives up about 23% of the stake on average.
- `--list TEXT` finds lines; `--refresh` reruns both daily scripts first.

## Tracking (Phase 6)

Every daily run logs to `data/tracking/` (personal, gitignored):
- `predictions.csv`: every priced line, game and prop, with the market's no-vig probability, the model's probability and the best price. A rerun on the same odds snapshot isn't logged twice.
- `bets.csv`: paper bets the tables flagged (1 unit, logged the first time a line is flagged), plus bets placed by hand with `scripts/log_bet.py`.

`scripts/track.py` refreshes box scores and grades everything: moneylines, spreads, totals and player props (a prop on a player who doesn't play is void, as at sportsbooks). It reports:
- **ROI** by source (paper vs. placed) and market.
- **Closing-line value:** the EV of each bet's price at the last fair price logged before tip-off. ROI is very noisy (after 2,333 backtest bets, the 95% range is still about ±6 points), while beating the close is the standard faster sign of a real edge.
- **Model vs. market log loss on logged lines,** with calibration charts (`reports/tracking/`). For props, this is the market test Phase 5 couldn't run on historical data.

Notebook 07 runs the same tools on the Phase 4 backtest. One finding: the raw model's flagged bets averaged 19-27% *believed* EV, so its disagreements with the market were mostly overconfidence.

## Project layout

```
src/nba_model/
  config.py                    paths, season helpers
  data/nba_stats_client.py     stats.nba.com client (httpx + browser headers)
  data/fetch_games.py          cached per-season game and player log downloads
  data/build_games.py          cleaning, neutral sites, rest, wide game table
  data/odds_sbr.py             free historical closing lines (SBR archive) + matching
  data/injury_report.py        official NBA injury report PDFs: download, parse, match players
  features/team_features.py    pre-game rolling form (shifted, leak-free)
  features/availability.py     player values, team missing value, report-based missing value
  features/player_features.py  leak-free player-game features for props
  models/elo.py                Elo ratings and tuning
  models/win_prob.py           logistic regression, walk-forward backtest, calibration
  models/spread_total.py       margin/total models, line calibration, ATS backtest
  models/market.py             model vs. market backtest, anchor weights with bootstrap intervals
  models/props.py              minutes and stat models, error distributions, calibration
  odds/pricing.py              American odds, no-vig probabilities, EV, Kelly, market anchoring
  odds/odds_api.py             The Odds API client (game odds and props); saves every snapshot
  odds/ev_table.py             daily table: consensus fair price, best price, EV, flags
  odds/slip.py                 slip builder: bet board, staking, parlay checker
  predict/upcoming.py          features and predictions for unplayed games
  predict/props_upcoming.py    live player projections and the props table
  tracking/log.py              prediction and bet logs, grading, CLV, summaries
scripts/
  build_dataset.py             Phase 1: download and clean
  backtest_win_prob.py         Phase 2: tune, backtest, write reports/
  backtest_spread_total.py     Phase 3: models vs. closing lines
  validate_injury_reports.py   injury reports vs. who actually played
  backtest_injury_report.py    injury features using only the 5 PM report
  backtest_moneyline.py        Phase 4: model vs. closing moneylines
  daily_ev.py                  daily +EV table (game markets)
  backtest_props.py            Phase 5: player-prop models
  daily_props.py               daily player-props table
  slip.py                      best slip and parlay checker
  log_bet.py                   record a bet you placed
  track.py                     Phase 6: grade, ROI, CLV, calibration charts
notebooks/                     01_data_pipeline ... 07_tracking
reports/                       backtest metrics, parameters and charts
tests/                         56 unit tests
```
