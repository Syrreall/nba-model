import numpy as np
import pandas as pd
import pytest

from nba_model.data.odds_sbr import match_to_games, parse_season
from nba_model.features.team_features import add_league_environment
from nba_model.models.spread_total import add_line_edges, ats_backtest

HEADER = ["Date", "Rot", "VH", "Team", "1st", "2nd", "3rd", "4th", "Final", "Open", "Close", "ML", "2H"]


def _html(rows):
    cells = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in [HEADER, *rows])
    return f"<table>{cells}</table>"


@pytest.fixture
def sbr():
    rows = [
        # Dec 30: Boston (home) favored by 3, total 216
        [1230, 501, "V", "Philadelphia", 0, 0, 0, 0, 117, 229, 216, 135, 107],
        [1230, 502, "H", "Boston", 0, 0, 0, 0, 126, 7, 3, -155, 2],
        # Jan 2 (next calendar year): Lakers (visitor) favored by 2.5, total 229
        [102, 503, "V", "LALakers", 0, 0, 0, 0, 109, 2, 2.5, -135, 111],
        [102, 504, "H", "GoldenState", 0, 0, 0, 0, 123, 227, 229, 115, 1],
        # Jan 3: pick'em
        [103, 505, "V", "NewYork", 0, 0, 0, 0, 100, 220, 221, -110, 100],
        [103, 506, "H", "Miami", 0, 0, 0, 0, 101, "pk", "pk", -110, 1],
    ]
    return parse_season(_html(rows), "2022-23")


def test_parse_dates_roll_into_next_year(sbr):
    assert list(sbr["game_date"].dt.strftime("%Y-%m-%d")) == ["2022-12-30", "2023-01-02", "2023-01-03"]


def test_parse_splits_spread_and_total(sbr):
    g = sbr.set_index("team_b")
    assert g.loc["BOS", "close_total"] == 216 and g.loc["BOS", "close_fav"] == "BOS"
    assert g.loc["GSW", "close_total"] == 229 and g.loc["GSW", "close_fav"] == "LAL"
    assert g.loc["MIA", "close_fav_points"] == 0


def test_match_orients_spread_to_home_team(sbr):
    games = pd.DataFrame({
        "game_id": ["g1", "g2", "g3"],
        "game_date": pd.to_datetime(["2022-12-30", "2023-01-02", "2023-01-03"]),
        "home_team": ["BOS", "GSW", "MIA"],
        "away_team": ["PHI", "LAL", "NYK"],
    })
    m = match_to_games(sbr, games).set_index("game_id")
    assert m.loc["g1", "close_spread"] == -3     # home favored
    assert m.loc["g2", "close_spread"] == 2.5    # home is the underdog
    assert m.loc["g3", "close_spread"] == 0
    assert m.loc["g1", "ml_home"] == -155 and m.loc["g1", "ml_away"] == 135


def test_match_handles_reversed_home_away(sbr):
    # Neutral-site game: our data puts PHI in the home slot, SBR has BOS as home.
    games = pd.DataFrame({"game_id": ["g1"], "game_date": pd.to_datetime(["2022-12-30"]),
                          "home_team": ["PHI"], "away_team": ["BOS"]})
    m = match_to_games(sbr, games).set_index("game_id")
    assert m.loc["g1", "close_spread"] == 3      # PHI is the 3-point underdog
    assert m.loc["g1", "ml_home"] == 135


def test_edges_and_pushes():
    preds = pd.DataFrame({
        "pred_margin_ridge": [6.0, 1.0], "close_spread": [-3.0, -4.0], "margin": [10, 4],
        "pred_total_ridge": [220.0, 210.0], "close_total": [215.0, 212.0], "total": [215, 230],
    })
    e = add_line_edges(preds, model="ridge")
    assert list(e["spread_edge"]) == [3.0, -3.0]
    assert e.loc[0, "home_covered"] == 1 and np.isnan(e.loc[1, "home_covered"])  # 4 - 4 = push
    assert np.isnan(e.loc[0, "went_over"]) and e.loc[1, "went_over"] == 1


def test_ats_profit_at_minus_110():
    p = pd.DataFrame({
        "game_id": ["a", "b", "c"], "season": ["s"] * 3,
        "p_cover": [0.60, 0.40, 0.50], "home_covered": [1.0, 1.0, 0.0],
        "p_over": [np.nan] * 3, "went_over": [np.nan] * 3,
    })
    bets = ats_backtest(p).set_index("game_id")
    assert bets.loc["a", "side"] == "home" and bets.loc["a", "profit"] == pytest.approx(100 / 110)
    assert bets.loc["b", "side"] == "away" and bets.loc["b", "profit"] == -1.0
    assert "c" not in bets.index  # 50% is below break-even: no bet


def test_league_environment_excludes_same_day_games():
    df = pd.DataFrame({
        "game_id": ["1", "2", "3", "4"],
        "game_date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02"]),
        "total": [200.0, 220.0, 999.0, 999.0], "pace": [100.0] * 4,
        **{c: [100.0] * 4 for c in ["home_pace_ewm", "away_pace_ewm", "home_off_rtg_ewm",
                                    "away_off_rtg_ewm", "home_def_rtg_ewm", "away_def_rtg_ewm"]},
    })
    out = add_league_environment(df, window=10).set_index("game_id")
    assert np.isnan(out.loc["1", "league_total_trailing"]) and np.isnan(out.loc["2", "league_total_trailing"])
    assert out.loc["3", "league_total_trailing"] == 210 == out.loc["4", "league_total_trailing"]
