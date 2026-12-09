"""Daily +EV table: current sportsbook odds vs. the model.

    python scripts/daily_ev.py                # update data, fetch odds (3 API credits), build table
    python scripts/daily_ev.py --no-fetch     # reuse the latest odds snapshot (0 credits)
    python scripts/daily_ev.py --skip-update  # don't re-download this season's games first

Writes data/odds/daily/ev_<timestamp>.csv and prints the table. Every odds fetch is
saved in data/odds/snapshots/, which builds a line-movement history over time.

Flags ("+EV") use the market-anchored probability: the market's no-vig price,
adjusted by the model only as much as history says the model adds. Backtests against
2020-23 closing lines found the model adds ~nothing beyond the market (see README),
so expect few flags. Most come from line shopping: one book's price beating the
consensus of the others. Not betting advice.
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import DATA_DIR, PROCESSED_DIR  # noqa: E402
from nba_model.models.elo import EloParams  # noqa: E402
from nba_model.odds.ev_table import build_ev_table  # noqa: E402
from nba_model.odds.odds_api import fetch_odds, latest_snapshot, odds_to_frame  # noqa: E402
from nba_model.predict.upcoming import latest_injury_report, predict_upcoming  # noqa: E402
from nba_model.tracking.log import log_run, rows_from_ev_table, snapshot_time  # noqa: E402

REPORTS = ROOT / "reports"
DAILY_DIR = DATA_DIR / "odds" / "daily"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-fetch", action="store_true", help="use the latest saved odds snapshot")
    ap.add_argument("--skip-update", action="store_true", help="don't refresh this season's game data")
    ap.add_argument("--all", action="store_true", help="print every row, not just the summary")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    if not args.skip_update:
        print("Updating game data for the current season...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py")], check=True,
                       stdout=subprocess.DEVNULL)

    if args.no_fetch:
        snap = latest_snapshot()
        if snap is None:
            sys.exit("No saved odds snapshot; run without --no-fetch")
        events, path = snap
        print(f"Using saved odds: {path.name}")
    else:
        events, usage = fetch_odds()
        path = latest_snapshot()[1]
        print(f"Fetched odds for {len(events)} games (API credits remaining: {usage['remaining']})")
    odds = odds_to_frame(events)
    if odds.empty:
        sys.exit("No games with odds right now.")

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    team_av = pd.read_parquet(PROCESSED_DIR / "team_availability.parquet")
    params = EloParams(**json.loads((REPORTS / "phase2_elo_params.json").read_text()))
    rates = pd.read_csv(REPORTS / "injury_status_outcomes.csv", index_col="status")["miss_rate"].to_dict()
    anchors = json.loads((REPORTS / "phase4_anchor_weights.json").read_text())

    report, url = latest_injury_report()
    print(f"Injury report: {url.rsplit('/', 1)[1] if url else 'none found'}")

    upcoming = odds[["game_date", "home_team", "away_team"]].drop_duplicates()
    preds = predict_upcoming(upcoming, games, team_games, players, team_av, params, report, rates)
    table = build_ev_table(odds, preds, anchors)

    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d_%H%M")
    out = DAILY_DIR / f"ev_{stamp}.csv"
    table.to_csv(out, index=False)
    n_new = log_run(rows_from_ev_table(table, logged_at=snapshot_time(path)))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 60)
    show = table if args.all else table[table["market"] == "h2h"]
    cols = ["tip_et", "matchup", "market", "side", "line", "best_price", "best_book", "fair_consensus",
            "model_p", "anchored_p", "ev_shop", "ev_anchored", "flag"]
    fmt = show[cols].copy()
    fmt["tip_et"] = fmt["tip_et"].dt.strftime("%a %I:%M%p")
    for c in ("fair_consensus", "model_p", "anchored_p"):
        fmt[c] = (fmt[c] * 100).round(1)
    for c in ("ev_shop", "ev_anchored"):
        fmt[c] = (fmt[c] * 100).round(1)
    print(f"\n{'All markets' if args.all else 'Moneylines'} (probabilities and EV in %):")
    print(fmt.to_string(index=False))

    flags = table[table["flag"] == "+EV"]
    print(f"\n+EV flags (anchored EV >= 2%, 3+ books): {len(flags)}")
    if len(flags):
        print(flags[["matchup", "market", "side", "line", "best_price", "best_book", "ev_anchored", "kelly_quarter",
                     "injury_report"]].round(3).to_string(index=False))
    print("\nModel vs. market lines (model spread is home perspective; totals model runs high this season):")
    lines = table[table["market"].isin(["spreads", "totals"]) & table["side"].ne("Under")]
    lines = lines[(lines["market"] == "totals") | (lines["side"] == lines["matchup"].str.split(" @ ").str[1])]
    summary = lines.pivot_table(index="matchup", columns="market", values=["line", "model_edge_pts"], aggfunc="first")
    print(summary.round(1).to_string())
    notes = table.drop_duplicates("matchup")[["matchup", "injury_report"]]
    print("\nInjury report (players expected out):")
    print(notes.to_string(index=False))
    print(f"\nSaved {out}")
    print(f"Logged to data/tracking/ ({n_new} new paper bets). Grade with: python scripts/track.py")


if __name__ == "__main__":
    main()
