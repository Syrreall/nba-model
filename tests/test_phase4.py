import numpy as np
import pandas as pd
import pytest

from nba_model.models.market import weights_to_use
from nba_model.odds.ev_table import build_ev_table
from nba_model.odds.pricing import (
    american_to_decimal, expected_value, implied_prob, kelly_fraction, market_anchored_prob, no_vig_two_way,
)


def test_american_decimal_and_implied():
    assert american_to_decimal(150) == pytest.approx(2.5)
    assert american_to_decimal(-200) == pytest.approx(1.5)
    assert implied_prob(-110) == pytest.approx(110 / 210)


def test_no_vig_removes_margin():
    a, b = no_vig_two_way(-110, -110)
    assert a == pytest.approx(0.5) and b == pytest.approx(0.5)
    a, b = no_vig_two_way(-200, 170)
    assert a + b == pytest.approx(1.0) and a > 0.64


def test_expected_value_and_kelly():
    assert expected_value(0.5, 100) == pytest.approx(0.0)
    assert expected_value(0.55, -110) == pytest.approx(0.55 * (1 + 100 / 110) - 1)
    assert kelly_fraction(0.5, -110) == 0                      # negative EV -> no bet
    full = (1.0 * 0.6 - 0.4) / 1.0                             # +100, p=.6 -> 20% full Kelly
    assert kelly_fraction(0.6, 100) == pytest.approx(full / 4)


def test_anchor_with_neutral_weights_returns_market():
    assert market_anchored_prob(0.62, 0.80, 1.0, 0.0) == pytest.approx(0.62)


def test_weights_to_use_defaults_to_market_when_uncertain():
    ci = {"w_market_ci": [0.8, 1.1], "w_model_ci": [-0.2, 0.2]}
    assert weights_to_use(0.95, 0.05, ci) == (1.0, 0.0)
    ci = {"w_market_ci": [0.6, 0.8], "w_model_ci": [0.1, 0.4]}
    assert weights_to_use(0.7, 0.25, ci) == (0.7, 0.25)
    ci = {"w_market_ci": [0.8, 1.1], "w_model_ci": [-0.4, -0.1]}
    assert weights_to_use(0.95, -0.2, ci)[1] == 0.0            # never fade the model


def _odds():
    rows = []
    day = pd.Timestamp("2026-12-10")
    tip = pd.Timestamp("2026-12-11T00:10:00Z")
    books = {"a": (-150, 130), "b": (-145, 125), "c": (-155, 140)}  # book c has the best away price
    for book, (h, a) in books.items():
        for outcome, price in (("home", h), ("away", a)):
            rows.append({"event_id": "e1", "commence_time": tip, "game_date": day, "home_team": "BOS",
                         "away_team": "NYK", "book": book, "book_title": book, "market": "h2h",
                         "outcome": outcome, "price": price, "point": None})
        for outcome, price, point in (("home", -110, -3.5), ("away", -110, 3.5)):
            rows.append({"event_id": "e1", "commence_time": tip, "game_date": day, "home_team": "BOS",
                         "away_team": "NYK", "book": book, "book_title": book, "market": "spreads",
                         "outcome": outcome, "price": price, "point": point})
    return pd.DataFrame(rows)


def _preds():
    return pd.DataFrame([{"game_date": pd.Timestamp("2026-12-10"), "home_team": "BOS", "away_team": "NYK",
                          "p_home_win": 0.70, "pred_margin": 5.0, "sigma_margin": 13.0,
                          "pred_total": 220.0, "sigma_total": 18.0, "home_out": "", "away_out": "",
                          "home_report_rows": 3, "away_report_rows": 2}])


ANCHORS = {"moneyline": {"w_market": 0.9, "w_model": 0.1, "w_market_used": 1.0, "w_model_used": 0.0},
           "spread": {"slope_per_point": -0.01}, "total": {"slope_per_point": 0.0}}


def test_ev_table_best_price_and_consensus():
    t = build_ev_table(_odds(), _preds(), ANCHORS)
    ml = t[t["market"] == "h2h"].set_index("side")
    assert ml.loc["NYK", "best_price"] == 140 and ml.loc["NYK", "best_book"] == "c"
    fair = np.median([no_vig_two_way(h, a)[1] for h, a in [(-150, 130), (-145, 125), (-155, 140)]])
    assert ml.loc["NYK", "fair_consensus"] == pytest.approx(fair)
    # Neutral weights: anchored probability is the market's fair price.
    assert ml.loc["NYK", "anchored_p"] == pytest.approx(fair)
    assert ml.loc["BOS", "model_p"] == pytest.approx(0.70)


def test_ev_table_spread_orientation():
    t = build_ev_table(_odds(), _preds(), ANCHORS)
    sp = t[t["market"] == "spreads"].set_index("side")
    assert sp.loc["BOS", "line"] == -3.5 and sp.loc["NYK", "line"] == 3.5
    assert sp.loc["BOS", "model_edge_pts"] == pytest.approx(1.5)  # model 5 vs line 3.5
    assert sp.loc["BOS", "model_p"] > 0.5 > sp.loc["NYK", "model_p"]
    # Negative history slope is clipped to 0: anchored stays at the 50/50 fair price.
    assert sp.loc["BOS", "anchored_p"] == pytest.approx(0.5)
