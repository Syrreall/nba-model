import numpy as np
import pandas as pd
import pytest

from nba_model.features.player_features import player_history_features
from nba_model.models.props import EmpiricalResidualDist, fit_variance, prob_over
from nba_model.predict.props_upcoming import _norm, props_ev_table


def _player_log():
    n = 6
    return pd.DataFrame({
        "game_id": [f"g{i}" for i in range(n)], "game_date": pd.date_range("2025-01-01", periods=n, freq="2D"),
        "season": "2024-25", "player_id": 1, "team_id": 10, "team_game_num": [1, 2, 3, 7, 8, 9],
        "min": [30.0, 32, 34, 20, 30, np.nan], "pts": [20.0, 10, 30, 8, 22, np.nan],
        "reb": 5.0, "ast": 3.0, "fg3m": 2.0, "fga": 15.0, "fta": 4.0, "tov": 2.0,
    })


def test_history_features_use_only_earlier_games():
    p = player_history_features(_player_log()).reset_index(drop=True)
    assert np.isnan(p.loc[0, "pts_ewm"])                       # first game: no history
    assert p.loc[1, "pts_ewm"] == pytest.approx(20)            # only game 0 seen
    assert p.loc[3, "pts_season"] == pytest.approx(20)         # mean of 20, 10, 30
    # Changing a game's result must not change that game's own features.
    log = _player_log()
    log.loc[2, "pts"] = 99
    q = player_history_features(log).reset_index(drop=True)
    assert q.loc[2, "pts_ewm"] == pytest.approx(p.loc[2, "pts_ewm"])
    # The upcoming row (NaN stats) gets features from all played games.
    assert np.isfinite(p.loc[5, "pts_ewm"]) and p.loc[5, "games_before"] == 5


def test_games_missed_and_returning_flag():
    p = player_history_features(_player_log()).reset_index(drop=True)
    assert p.loc[3, "games_missed"] == 3 and p.loc[3, "returning"] == 1
    assert p.loc[4, "games_missed"] == 0 and p.loc[4, "returning"] == 0


def test_prob_over_poisson_and_nb():
    from scipy.stats import poisson
    # var == mean -> Poisson
    assert prob_over(5.0, 4.5, 1.0, 0.0) == pytest.approx(1 - poisson.cdf(4, 5.0))
    # more variance -> fatter tails
    assert prob_over(5.0, 9.5, 3.0, 0.0) > prob_over(5.0, 9.5, 1.0, 0.0)
    # skewed right: median a bit below the mean, so P(over the mean) is just under 50%
    assert 0.4 < prob_over(20.0, 20.5, 3.0, 0.0) < prob_over(20.0, 19.5, 3.0, 0.0) < 0.55


def test_fit_variance_recovers_scale():
    rng = np.random.default_rng(0)
    mu = rng.uniform(2, 20, 20000)
    y = rng.poisson(mu)
    a, b = fit_variance(mu, y)
    assert a == pytest.approx(1.0, abs=0.1) and b < 0.01


def test_empirical_dist_matches_simulated_outcomes():
    rng = np.random.default_rng(1)
    mu = rng.uniform(5, 30, 50000)
    y = mu + rng.normal(0, 5, len(mu))
    d = EmpiricalResidualDist().fit(mu, y)
    assert d.prob_over([20.0], [20.0])[0] == pytest.approx(0.5, abs=0.03)
    assert d.prob_over([20.0], [25.0])[0] == pytest.approx(0.159, abs=0.03)   # one sd above


def test_name_normalisation():
    assert _norm("Jaren Jackson Jr.") == _norm("Jaren Jackson")
    assert _norm("Nikola Jokić") != ""


def test_props_ev_table_consensus_and_flags():
    rows = []
    prices = {"a": (-110, -110), "b": (-105, -115), "c": (-110, -110), "d": (110, -140)}  # d: best over
    for book, (o, u) in prices.items():
        for side, pr in (("over", o), ("under", u)):
            rows.append({"event_id": "e1", "home_team": "CHA", "away_team": "NYK", "book": book, "stat": "pts",
                         "player": "Jalen Brunson", "side": side, "line": 25.5, "price": pr})
    # a book with a different line is ignored for the consensus comparison
    rows += [{"event_id": "e1", "home_team": "CHA", "away_team": "NYK", "book": "e", "stat": "pts",
              "player": "Jalen Brunson", "side": s, "line": 27.5, "price": 200} for s in ("over", "under")]
    odds = pd.DataFrame(rows)
    preds = pd.DataFrame([{"player_name": "Jalen Brunson", "team": "NYK", "status": None, "pred_min": 35.0,
                           "pred_pts": 27.0, "pred_reb": 3.0, "pred_ast": 7.0, "pred_fg3m": 2.5}])
    rng = np.random.default_rng(0)
    bt = pd.DataFrame({f"pred_{s}_xgb": rng.uniform(1, 30, 5000) for s in ("pts", "reb", "ast", "fg3m")})
    for s in ("pts", "reb", "ast", "fg3m"):
        bt[s] = bt[f"pred_{s}_xgb"] + rng.normal(0, 3, len(bt))
    t = props_ev_table(odds, preds, bt)
    assert len(t) == 1
    r = t.iloc[0]
    assert r["line"] == 25.5 and r["n_books"] == 4
    assert r["best_over"] == 110 and r["book_over"] == "d"
    assert r["model_over"] > 0.5                              # projection 27 vs line 25.5
    assert r["flag"] == "+EV over"                            # +110 vs ~49% fair price
