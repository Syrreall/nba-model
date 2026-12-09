"""Download team and player box-score game logs (LeagueGameLog endpoint) from stats.nba.com.

Each season / season-type pull is cached as its own parquet file in data/raw/games/,
so re-runs only hit the API for seasons that are missing, plus the season in
progress, which keeps changing until it ends.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from nba_model.config import RAW_DIR, SEASON_TYPES, current_season_start_year, season_string
from nba_model.data.nba_stats_client import get_result_set

log = logging.getLogger(__name__)

GAMES_RAW_DIR = RAW_DIR / "games"


LEVELS = {"T": "team", "P": "player"}


def _raw_path(season: str, season_type: str, level: str = "T") -> Path:
    return GAMES_RAW_DIR / f"{LEVELS[level]}_gamelog_{season}_{SEASON_TYPES[season_type]}.parquet"


def fetch_team_gamelog(season: str, season_type: str = "Regular Season") -> pd.DataFrame:
    """One row per team per game for a season (two rows per game)."""
    return fetch_gamelog(season, season_type, level="T")


def fetch_gamelog(season: str, season_type: str = "Regular Season", level: str = "T") -> pd.DataFrame:
    """level "T": one row per team per game. level "P": one row per player who played."""
    df = get_result_set(
        "leaguegamelog",
        {
            "Counter": 0,
            "DateFrom": "",
            "DateTo": "",
            "Direction": "ASC",
            "LeagueID": "00",
            "PlayerOrTeam": level,
            "Season": season,
            "SeasonType": season_type,
            "Sorter": "DATE",
        },
    )
    df["SEASON"] = season
    df["SEASON_TYPE"] = SEASON_TYPES[season_type]
    return df


def fetch_seasons(
    seasons: list[str],
    season_types: list[str] | None = None,
    refresh_current: bool = True,
    pause: float = 0.8,
    level: str = "T",
) -> pd.DataFrame:
    """Fetch (or load from cache) every season/season-type and return them stacked."""
    season_types = season_types or list(SEASON_TYPES)
    current = season_string(current_season_start_year())
    GAMES_RAW_DIR.mkdir(parents=True, exist_ok=True)

    frames = []
    for season in seasons:
        for st in season_types:
            path = _raw_path(season, st, level)
            if path.exists() and not (refresh_current and season == current):
                frames.append(pd.read_parquet(path))
                continue
            log.info("Fetching %s %s %s logs", season, st, LEVELS[level])
            df = fetch_gamelog(season, st, level)
            df.to_parquet(path, index=False)
            frames.append(df)
            time.sleep(pause)  # be polite to stats.nba.com

    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
