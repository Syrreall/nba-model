"""Daily player-props table: model projections vs. prop prices.

    python scripts/daily_props.py --games 2        # props for the next 2 games (8 API credits)
    python scripts/daily_props.py --no-fetch       # reuse the latest props snapshot (0 credits)

Prop odds cost 4 credits per game (points, rebounds, assists, threes), so the default
is a small number of games. Uses the latest game-odds snapshot to find upcoming games;
run scripts/daily_ev.py first. Run scripts/backtest_props.py once beforehand.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import DATA_DIR, PROCESSED_DIR  # noqa: E402
from nba_model.models.elo import EloParams  # noqa: E402
from nba_model.odds.odds_api import (  # noqa: E402
    SNAPSHOT_DIR, fetch_event_props, latest_snapshot, odds_to_frame, props_to_frame,
)
from nba_model.predict.props_upcoming import predict_player_props, props_ev_table  # noqa: E402
from nba_model.predict.upcoming import latest_injury_report, predict_upcoming  # noqa: E402
from nba_model.tracking.log import log_run, rows_from_props_table, snapshot_time  # noqa: E402

REPORTS = ROOT / "reports"
DAILY_DIR = DATA_DIR / "odds" / "daily"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--games", type=int, default=2, help="number of upcoming games to fetch props for")
    ap.add_argument("--no-fetch", action="store_true", help="reuse the latest props snapshot")
    args = ap.parse_args()

    snap = latest_snapshot()
    if snap is None:
        sys.exit("No game-odds snapshot yet: run scripts/daily_ev.py first")
    odds = odds_to_frame(snap[0])
    events = (odds[["event_id", "commence_time", "game_date", "home_team", "away_team"]]
              .drop_duplicates("event_id").sort_values("commence_time"))

    if args.no_fetch:
        files = sorted(SNAPSHOT_DIR.glob("nba_props_*.json"))
        if not files:
            sys.exit("No props snapshot yet; run without --no-fetch")
        prop_events = json.loads(files[-1].read_text(encoding="utf-8"))
        props_path = files[-1]
        print(f"Using saved props: {files[-1].name}")
    else:
        chosen = events.head(args.games)
        prop_events, usage = fetch_event_props(list(chosen["event_id"]))
        props_path = sorted(SNAPSHOT_DIR.glob("nba_props_*.json"))[-1]
        print(f"Fetched props for {len(chosen)} games (API credits remaining: {usage.get('remaining')})")
    props = props_to_frame(prop_events)
    if props.empty:
        sys.exit("No prop odds posted yet for these games (books usually post them the day of the game).")
    events = events[events["event_id"].isin(props["event_id"].unique())]

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    pre = pd.read_parquet(PROCESSED_DIR / "player_pregame.parquet")
    team_av = pd.read_parquet(PROCESSED_DIR / "team_availability.parquet")
    params = EloParams(**json.loads((REPORTS / "phase2_elo_params.json").read_text()))
    rates = pd.read_csv(REPORTS / "injury_status_outcomes.csv", index_col="status")["miss_rate"].to_dict()
    report, url = latest_injury_report()
    print(f"Injury report: {url.rsplit('/', 1)[1] if url else 'none found'}")

    _, ctx = predict_upcoming(events[["game_date", "home_team", "away_team"]], games, team_games, players,
                              team_av, params, report, rates, return_context=True)
    preds = predict_player_props(players, pre, team_games, ctx)
    backtest = pd.read_parquet(PROCESSED_DIR / "props_backtest.parquet")
    table = props_ev_table(props, preds, backtest)

    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    out = DAILY_DIR / f"props_{datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d_%H%M')}.csv"
    table.to_csv(out, index=False)
    n_new = log_run(rows_from_props_table(table, events, logged_at=snapshot_time(props_path)))

    pd.set_option("display.width", 220)
    unmatched = table["pred"].isna().sum()
    print(f"\n{len(table)} player props; {unmatched} without a model projection (name not matched or player "
          f"listed out)")
    show = table.dropna(subset=["pred"]).copy()
    show["gap"] = show["model_minus_market"].abs()
    cols = ["matchup", "player", "stat", "line", "pred", "pred_min", "fair_over", "model_over",
            "best_over", "book_over", "best_under", "book_under", "n_books", "flag"]
    print("\nLargest model-vs-market gaps (for context; the props model has no market backtest):")
    print(show.sort_values("gap", ascending=False)[cols].head(15).round(3).to_string(index=False))
    flags = table[table["flag"] != ""]
    print(f"\n+EV flags from line shopping (>= 2% vs. consensus, 3+ books): {len(flags)}")
    if len(flags):
        print(flags[["matchup", "player", "stat", "line", "best_over", "book_over", "best_under", "book_under",
                     "ev_shop_over", "ev_shop_under", "flag"]].round(3).to_string(index=False))
    print(f"\nSaved {out}")
    print(f"Logged to data/tracking/ ({n_new} new paper bets). Grade with: python scripts/track.py")


if __name__ == "__main__":
    main()
