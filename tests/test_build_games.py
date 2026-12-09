import pandas as pd
import pytest

from nba_model.config import current_season_start_year, default_seasons, season_string
from nba_model.data.build_games import build, validate_games
from datetime import date


def _row(game_id, date_, team_id, team, matchup, pts, minutes=240, season="2024-25"):
    return {
        "SEASON_ID": "22024", "TEAM_ID": team_id, "TEAM_ABBREVIATION": team, "TEAM_NAME": team,
        "GAME_ID": game_id, "GAME_DATE": date_, "MATCHUP": matchup, "WL": None, "MIN": minutes,
        "FGM": 40, "FGA": 88, "FG_PCT": 0.45, "FG3M": 12, "FG3A": 35, "FG3_PCT": 0.34,
        "FTM": 15, "FTA": 20, "FT_PCT": 0.75, "OREB": 10, "DREB": 33, "REB": 43, "AST": 25,
        "STL": 7, "BLK": 5, "TOV": 13, "PF": 19, "PTS": pts, "PLUS_MINUS": 0,
        "VIDEO_AVAILABLE": 1, "SEASON": season, "SEASON_TYPE": "regular",
    }


@pytest.fixture
def raw():
    return pd.DataFrame([
        # Game 1: BOS hosts NYK, regulation
        _row("001", "2024-10-22", 2, "BOS", "BOS vs. NYK", 120),
        _row("001", "2024-10-22", 1, "NYK", "NYK @ BOS", 110),
        # Game 2: NYK hosts BOS next day, one overtime (265 team minutes)
        _row("002", "2024-10-23", 1, "NYK", "NYK vs. BOS", 115, minutes=265),
        _row("002", "2024-10-23", 2, "BOS", "BOS @ NYK", 112, minutes=265),
        # Game 3: neutral site, both listed as away
        _row("003", "2024-10-26", 2, "BOS", "BOS @ NYK", 101),
        _row("003", "2024-10-26", 1, "NYK", "NYK @ BOS", 99),
        # Game 4: broken, only one team row
        _row("004", "2024-10-28", 2, "BOS", "BOS vs. NYK", 100),
    ])


def test_one_row_per_valid_game(raw):
    team_games, games = build(raw)
    assert list(games["game_id"]) == ["001", "002", "003"]  # broken game 004 dropped
    assert len(team_games) == 6


def test_targets(raw):
    _, games = build(raw)
    g1 = games.set_index("game_id").loc["001"]
    assert g1["home_team"] == "BOS" and g1["away_team"] == "NYK"
    assert g1["home_win"] == 1 and g1["margin"] == 10 and g1["total"] == 230


def test_overtime_and_pace_normalization(raw):
    _, games = build(raw)
    g2 = games.set_index("game_id").loc["002"]
    assert g2["num_ot"] == 1
    assert g2["pace"] < g2["possessions"]  # pace is per 48 minutes, game lasted 53


def test_neutral_site_flagged_with_lower_team_id_home(raw):
    _, games = build(raw)
    g3 = games.set_index("game_id").loc["003"]
    assert g3["is_neutral"] == 1
    assert g3["home_team_id"] == 1  # NYK has the lower id
    assert g3["margin"] == -2


def test_rest_days_and_back_to_back(raw):
    team_games, _ = build(raw)
    bos = team_games[team_games["team"] == "BOS"].set_index("game_id")
    assert pd.isna(bos.loc["001", "rest_days"])  # season opener
    assert bos.loc["002", "rest_days"] == 1 and bos.loc["002", "is_b2b"] == 1
    assert bos.loc["003", "rest_days"] == 3 and bos.loc["003", "is_b2b"] == 0


def test_validate_rejects_ties(raw):
    _, games = build(raw)
    games.loc[0, "margin"] = 0
    with pytest.raises(AssertionError):
        validate_games(games)


def test_season_helpers():
    assert season_string(2024) == "2024-25"
    assert season_string(1999) == "1999-00"
    assert current_season_start_year(date(2026, 12, 9)) == 2026
    assert current_season_start_year(date(2027, 3, 1)) == 2026
    assert default_seasons(3, date(2026, 12, 9)) == ["2024-25", "2025-26", "2026-27"]
