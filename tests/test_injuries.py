import numpy as np
import pandas as pd
import pytest

from nba_model.data.injury_report import box_score_name_keys, candidate_urls, report_name_key
from nba_model.features.availability import compute_availability, game_score, report_missing_value
from datetime import date


def test_name_keys_match_between_report_and_box_score():
    assert report_name_key("Porter Jr., Michael") == "porterjrmichael"
    assert report_name_key("PorterJr.,Michael") == "porterjrmichael"   # newer PDF format
    assert "porterjrmichael" in box_score_name_keys("Michael Porter Jr.")
    assert "hunterdeandre" in box_score_name_keys("De'Andre Hunter")
    assert report_name_key("Council IV, Ricky") in box_score_name_keys("Ricky Council IV")


def test_candidate_urls_cover_both_filename_styles():
    urls = candidate_urls(date(2025, 1, 15), 17)
    assert any(u.endswith("Injury-Report_2025-01-15_05PM.pdf") for u in urls)
    assert any(u.endswith("Injury-Report_2025-01-15_05_00PM.pdf") for u in urls)


def test_game_score_formula():
    row = pd.DataFrame([{"pts": 20, "fgm": 8, "fga": 15, "fta": 4, "ftm": 3, "oreb": 1, "dreb": 5,
                         "stl": 1, "ast": 5, "blk": 1, "pf": 2, "tov": 3}])
    expected = 20 + 3.2 - 10.5 - 0.4 + 0.7 + 1.5 + 1 + 3.5 + 0.7 - 0.8 - 3
    assert game_score(row).iloc[0] == pytest.approx(expected)


def _schedule(n_games, absent_game=None):
    """Team 1 plays n games; star (player 10) plays 36 min, role player (11) plays 20."""
    dates = pd.date_range("2024-10-22", periods=n_games, freq="2D")
    team_games = pd.DataFrame({"game_id": [f"g{i}" for i in range(n_games)], "game_date": dates,
                               "season": "2024-25", "team_id": 1})
    rows = []
    for i, d in enumerate(dates):
        for pid, mins, gs in ((10, 36, 25.0), (11, 20, 6.0)):
            if pid == 10 and i == absent_game:
                continue
            rows.append({"game_id": f"g{i}", "game_date": d, "season": "2024-25", "player_id": pid,
                         "team_id": 1, "min": mins, "gs": gs})
    return pd.DataFrame(rows), team_games


def test_star_absence_shows_up_as_missing_value():
    players, tg = _schedule(6, absent_game=4)
    av, _ = compute_availability(players, tg, repl=0.25)
    av = av.set_index("game_id")
    assert av.loc["g3", "missing_value"] == 0
    # Star out. After 4 games his rating is shrunk toward replacement:
    # raw 25/36 per min, (0.694*4 + 0.25*5) / 9 = 0.448 -> 36 * (0.448 - 0.25) = 7.1
    assert av.loc["g4", "missing_value"] == pytest.approx(36 * ((25 / 36 * 4 + 0.25 * 5) / 9 - 0.25))
    assert av.loc["g4", "n_missing_starters"] == 1
    assert av.loc["g5", "missing_value"] == 0           # back


def test_availability_uses_no_same_day_information():
    a_players, tg = _schedule(5)
    b_players = a_players.copy()
    b_players.loc[(b_players["game_id"] == "g4") & (b_players["player_id"] == 10), "gs"] = -50.0
    _, pre_a = compute_availability(a_players, tg, repl=0.25)
    _, pre_b = compute_availability(b_players, tg, repl=0.25)
    # Player 10's pre-game value for g4 can't depend on his g4 performance.
    pick = lambda pre: pre[(pre.game_id == "g4") & (pre.player_id == 10)]["value_pre"].iloc[0]
    assert pick(pre_a) == pick(pre_b)


def test_report_missing_value_weights_by_status():
    roster = pd.DataFrame({"game_id": "g1", "team_id": 1, "game_date": pd.Timestamp("2024-01-01"),
                           "team": "BOS", "player_id": [1, 2, 3], "value": [10.0, 4.0, -1.0],
                           "exp_min": [34, 20, 8], "played": [True, True, True]})
    report = pd.DataFrame({"game_date": pd.Timestamp("2024-01-01"), "team": "BOS",
                           "player_id": [1, 3], "status": ["Questionable", "Out"]})
    out = report_missing_value(roster, report, {"Out": 1.0, "Questionable": 0.5})
    # Star questionable -> 5; player 2 not listed -> 0; below-replacement player out -> 0.
    # `played` is ignored: only report-time information is used.
    assert out["report_missing_value"].iloc[0] == pytest.approx(5.0)
