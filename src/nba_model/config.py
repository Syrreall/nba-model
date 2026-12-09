"""Project-wide paths and constants."""
from __future__ import annotations

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Season types pulled from stats.nba.com, mapped to the label stored in our data.
SEASON_TYPES = {
    "Regular Season": "regular",
    "PlayIn": "playin",
    "Playoffs": "playoffs",
}

# Seasons played without normal crowds; home-court advantage was much weaker.
NO_CROWD_SEASONS = {"2019-20", "2020-21"}


def season_string(start_year: int) -> str:
    """2024 -> '2024-25'."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def current_season_start_year(today: date | None = None) -> int:
    """NBA seasons start in October; before that we are still in last year's season."""
    today = today or date.today()
    return today.year if today.month >= 10 else today.year - 1


def default_seasons(n: int = 10, today: date | None = None) -> list[str]:
    """The last `n` seasons, oldest first, including the one in progress."""
    end = current_season_start_year(today)
    return [season_string(y) for y in range(end - n + 1, end + 1)]
