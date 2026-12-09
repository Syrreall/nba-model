import numpy as np
import pandas as pd
import pytest

from nba_model.features.team_features import add_team_form
from nba_model.models.elo import MEAN_RATING, EloParams, current_ratings, run_elo, win_prob
from nba_model.models.win_prob import FEATURES, walk_forward


def _games(margins, seasons=None, neutral=None):
    """Teams 1 (home) and 2 (away) play repeatedly."""
    n = len(margins)
    return pd.DataFrame({
        "game_id": [f"{i:03d}" for i in range(n)],
        "game_date": pd.date_range("2024-10-22", periods=n, freq="2D"),
        "season": seasons or ["2024-25"] * n,
        "home_team_id": [1] * n,
        "away_team_id": [2] * n,
        "margin": margins,
        "is_neutral": neutral or [0] * n,
    })


def test_win_prob_symmetry():
    assert win_prob(0) == pytest.approx(0.5)
    assert win_prob(100) + win_prob(-100) == pytest.approx(1.0)


def test_first_game_uses_starting_ratings_and_home_advantage():
    rated = run_elo(_games([10]), EloParams(home_adv=100))
    row = rated.iloc[0]
    assert row.home_elo_pre == row.away_elo_pre == MEAN_RATING
    assert row.elo_prob == pytest.approx(win_prob(100))


def test_neutral_site_has_no_home_advantage():
    rated = run_elo(_games([10], neutral=[1]), EloParams(home_adv=100))
    assert rated.iloc[0].elo_prob == pytest.approx(0.5)


def test_pregame_rating_ignores_that_games_result():
    a = run_elo(_games([5, 5, 20]))
    b = run_elo(_games([5, 5, -20]))  # only the last result differs
    assert a.iloc[2].home_elo_pre == b.iloc[2].home_elo_pre
    assert a.iloc[2].elo_prob == b.iloc[2].elo_prob


def test_ratings_are_zero_sum_and_move_toward_winner():
    rated = run_elo(_games([15, 15, 15]))
    assert rated.iloc[1].home_elo_pre > MEAN_RATING > rated.iloc[1].away_elo_pre
    assert rated.iloc[1].home_elo_pre + rated.iloc[1].away_elo_pre == pytest.approx(2 * MEAN_RATING)
    final = current_ratings(_games([15, 15, 15]))
    assert final.sum() == pytest.approx(2 * MEAN_RATING)


def test_season_carryover_regresses_toward_mean():
    p = EloParams(season_carryover=0.5)
    rated = run_elo(_games([20, 20, 20, 20], seasons=["2023-24"] * 3 + ["2024-25"]), p)
    end_of_season = current_ratings(_games([20, 20, 20], seasons=["2023-24"] * 3), p)[1]
    expected = MEAN_RATING + 0.5 * (end_of_season - MEAN_RATING)
    assert rated.iloc[3].home_elo_pre == pytest.approx(expected)


def _team_games(net_ratings):
    n = len(net_ratings)
    return pd.DataFrame({
        "game_id": [f"{i:03d}" for i in range(n)],
        "game_date": pd.date_range("2024-10-22", periods=n, freq="2D"),
        "season": ["2024-25"] * n,
        "team_id": [1] * n,
        "off_rtg": [110 + x for x in net_ratings],
        "def_rtg": [110.0] * n,
        "pace": [100.0] * n,
        "rest_days": [np.nan] + [2.0] * (n - 1),
    })


def test_rolling_features_exclude_current_game():
    a = add_team_form(_team_games([5, -3, 8, 40])).set_index("game_id")
    b = add_team_form(_team_games([5, -3, 8, -40])).set_index("game_id")
    cols = ["net_rtg_ewm", "net_rtg_season", "off_rtg_ewm"]
    # Game 3's own features are identical whatever its result...
    pd.testing.assert_series_equal(a.loc["003", cols], b.loc["003", cols])
    # ...and the first game has no history at all.
    assert pd.isna(a.loc["000", "net_rtg_ewm"])
    assert a.loc["000", "net_rtg_season"] == 0 and a.loc["000", "games_played"] == 0


def test_season_to_date_is_shrunk():
    tg = add_team_form(_team_games([10, 10, 10])).set_index("game_id")
    assert tg.loc["001", "net_rtg_season"] == pytest.approx(10 / 11)  # 1 game + 10 pseudo-games


def test_walk_forward_trains_only_on_past_seasons():
    rng = np.random.default_rng(0)
    rows = []
    for season in ["2018-19", "2019-20", "2020-21"]:
        for _ in range(200):
            rows.append({"season": season, "home_win": int(rng.random() < 0.6),
                         "elo_prob": 0.6, **{f: rng.normal() for f in FEATURES}})
    df = pd.DataFrame(rows)
    df["home_court"] = 1
    preds = walk_forward(df, ["2019-20", "2020-21"], train_start="2018-19")
    assert preds.groupby("season")["n_train"].first().to_dict() == {"2019-20": 200, "2020-21": 400}
