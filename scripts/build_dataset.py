"""Download game and player logs; write the clean game, player and availability tables.

    python scripts/build_dataset.py                 # last 10 seasons (default)
    python scripts/build_dataset.py --seasons 6     # last 6 seasons
    python scripts/build_dataset.py --no-refresh    # use cache even for the current season
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nba_model.config import PROCESSED_DIR, default_seasons  # noqa: E402
from nba_model.data.build_games import build, validate_games  # noqa: E402
from nba_model.data.fetch_games import fetch_seasons  # noqa: E402
from nba_model.features.availability import (  # noqa: E402
    add_availability_trend, clean_player_logs, compute_availability, replacement_rate,
)

REPLACEMENT_SEASON = "2017-18"  # replacement level is measured on the first season only


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seasons", type=int, default=10, help="number of seasons, ending with the current one")
    parser.add_argument("--no-refresh", action="store_true", help="don't re-download the season in progress")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise
    seasons = default_seasons(args.seasons)
    logging.info("Seasons: %s to %s", seasons[0], seasons[-1])

    raw = fetch_seasons(seasons, refresh_current=not args.no_refresh)
    team_games, games = build(raw)
    report = validate_games(games)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    team_games.to_parquet(PROCESSED_DIR / "team_games.parquet", index=False)
    games.to_parquet(PROCESSED_DIR / "games.parquet", index=False)

    # Player logs -> player values -> each team's missing value per game.
    players = clean_player_logs(fetch_seasons(seasons, refresh_current=not args.no_refresh, level="P"))
    players = players[players["game_id"].isin(games["game_id"])]
    repl = replacement_rate(players, REPLACEMENT_SEASON if REPLACEMENT_SEASON in seasons else seasons[0])
    team_av, player_pre = compute_availability(players, team_games, repl)
    team_av = add_availability_trend(team_av, team_games)
    players.to_parquet(PROCESSED_DIR / "player_games.parquet", index=False)
    player_pre.to_parquet(PROCESSED_DIR / "player_pregame.parquet", index=False)
    team_av.to_parquet(PROCESSED_DIR / "team_availability.parquet", index=False)

    print(f"\n{report['n_games']:,} games, {report['date_range'][0]} to {report['date_range'][1]}")
    print(f"Home win rate: {report['home_win_rate']:.1%}")
    print(report["games_by_season"].to_string())
    print(f"{len(players):,} player-games; replacement level {repl:.3f} Game Score per minute")
    print(f"\nWrote games, team_games, player_games, player_pregame and team_availability to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
