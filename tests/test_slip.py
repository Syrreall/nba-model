import numpy as np
import pandas as pd
import pytest

from nba_model.odds.slip import MAX_STAKE, best_bets, board, check_parlay, find_leg

TIP = pd.Timestamp("2026-12-11T00:10:00Z")
NOW = pd.Timestamp("2026-12-10T15:00:00Z")


def _ev():
    rows = []
    for ev_id, matchup, h, a, ph, flag_h in (("e1", "CHI @ ORL", "ORL", "CHI", 0.74, ""),
                                              ("e2", "POR @ DAL", "DAL", "POR", 0.53, "+EV")):
        for side, p, price, flag in ((h, ph, -300 if ph > .7 else 120, flag_h), (a, 1 - ph, 250, "")):
            rows.append({"event_id": ev_id, "tip_et": TIP, "matchup": matchup, "market": "h2h", "side": side,
                         "line": np.nan, "best_price": price, "best_book": "x", "n_books": 5,
                         "fair_consensus": p, "model_p": p, "anchored_p": p, "flag": flag})
        rows.append({"event_id": ev_id, "tip_et": TIP, "matchup": matchup, "market": "spreads", "side": h,
                     "line": -8.5, "best_price": -110, "best_book": "y", "n_books": 5, "fair_consensus": 0.5,
                     "model_p": 0.45, "anchored_p": 0.5, "flag": ""})
    return pd.DataFrame(rows)


def _props():
    return pd.DataFrame([{"event_id": "e1", "matchup": "CHI @ ORL", "stat": "pts", "player": "Goga Bitadze",
                          "line": 7.5, "n_books": 3, "fair_over": 0.49, "best_over": -104, "best_under": 105,
                          "book_over": "fanduel", "book_under": "bovada", "model_over": 0.31,
                          "flag": "+EV under"}])


def test_board_labels_and_ev():
    b = board(_ev(), _props())
    assert {"ORL ML", "CHI ML", "ORL -8.5", "Goga Bitadze Under 7.5 pts"} <= set(b["label"])
    u = b[b.label == "Goga Bitadze Under 7.5 pts"].iloc[0]
    assert u["p_bet"] == pytest.approx(0.51) and u["ev"] == pytest.approx(0.51 * 2.05 - 1)
    assert u["tip"] == TIP                                  # props get tip-off from the game table


def test_find_leg_prefers_own_label():
    b = board(_ev(), _props())
    assert find_leg(b, "ORL ML")["label"] == "ORL ML"       # not CHI ML from "CHI @ ORL"
    assert find_leg(b, "bitadze u7.5 points")["side"] == "under"
    with pytest.raises(LookupError):
        find_leg(b, "ML")                                   # ambiguous
    with pytest.raises(LookupError):
        find_leg(b, "banchero over")                        # no such line


def test_best_bets_filters_and_caps_stake():
    b = board(_ev(), _props())
    bets = best_bets(b, bankroll=1000, now=NOW)
    # DAL ML and POR ML both clear 2% in this toy data; only the better side of a market is kept.
    assert set(bets["label"]) == {"Goga Bitadze Under 7.5 pts", "POR ML"}
    assert bets["ev"].is_monotonic_decreasing
    assert (bets["ev"] >= 0.02).all() and (bets["stake"] <= MAX_STAKE * 1000 + 1e-9).all()
    assert best_bets(b, 1000, now=TIP + pd.Timedelta("1h")).empty   # games started -> nothing


def test_parlay_math_and_same_game_warning():
    b = board(_ev(), _props())
    pc = check_parlay(b, ["DAL ML", "ORL ML"], bankroll=100, price=200)
    assert pc.p_true == pytest.approx(0.53 * 0.74)
    assert pc.ev == pytest.approx(0.53 * 0.74 * 3 - 1)
    assert pc.same_game == []
    sg = check_parlay(b, ["ORL ML", "bitadze under"], bankroll=100)
    assert sg.same_game == ["CHI @ ORL"] and sg.stake == 0  # never size a same-game parlay
    # no price entered -> product of best prices
    pc2 = check_parlay(b, ["DAL ML", "ORL ML"], bankroll=100)
    assert pc2.price == pytest.approx((2.2 * (1 + 100 / 300) - 1) * 100)


def test_build_parlay_one_leg_per_game():
    from nba_model.odds.slip import build_parlay
    b = board(_ev(), _props())
    v = build_parlay(b, 2, bankroll=100, goal="value", now=NOW)
    assert v.legs["matchup"].nunique() == 2 and v.same_game == []
    assert set(v.legs["label"]) == {"POR ML", "Goga Bitadze Under 7.5 pts"}   # best value in each game
    s = build_parlay(b, 2, bankroll=100, goal="safe", now=NOW)
    assert set(s.legs["label"]) == {"ORL ML", "DAL ML"}                       # most likely line per game
    assert s.p_true == pytest.approx(0.74 * 0.53)
    assert build_parlay(b, 3, bankroll=100, now=NOW) is None                   # only 2 games


def test_typical_price_keeps_edge_legs_at_real_price():
    from nba_model.odds.slip import TYPICAL_MARGIN, build_parlay
    b = board(_ev(), _props())
    s = build_parlay(b, 2, bankroll=100, goal="safe", now=NOW)
    # ORL ML (-300, 74%) has no edge -> typical margin; DAL ML (+120, 53%) has one -> real price 2.2
    m = TYPICAL_MARGIN["game"]
    expected_dec = 1 / (0.74 * (1 + m)) * 2.2
    assert s.n_edge == 1
    assert 1 + s.typical_price / 100 == pytest.approx(expected_dec)
    assert s.ev_typical == pytest.approx(0.74 * 0.53 * expected_dec - 1)
    # Same legs with no edge anywhere: both at typical margins -> negative value, no stake
    no_edge = s.legs.assign(ev=0.0)
    from nba_model.odds.slip import parlay_from_rows
    ne = parlay_from_rows(no_edge, bankroll=100)
    assert 1 + ne.typical_price / 100 == pytest.approx(1 / (0.74 * (1 + m)) / (0.53 * (1 + m)))
    assert ne.n_edge == 0 and ne.ev_typical < 0 and ne.stake == 0
    v = build_parlay(b, 2, bankroll=100, goal="value", now=NOW)
    assert v.n_edge == 2                                                       # both legs clear 2% here
    assert v.typical_price == pytest.approx(v.price)                           # so both keep real prices
