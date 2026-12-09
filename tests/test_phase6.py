import numpy as np
import pandas as pd
import pytest

from nba_model.tracking.log import (
    PRED_COLS, add_clv, closing_rows, grade, log_run, model_vs_market, profit, snapshot_time, summarize,
)

GAMES = pd.DataFrame([{"game_id": "g1", "game_date": pd.Timestamp("2026-12-08"), "home_team": "ATL",
                       "away_team": "BOS", "home_pts": 97, "away_pts": 111, "total": 208}])
PLAYERS = pd.DataFrame([
    {"game_id": "g1", "player_name": "Jayson Tatum", "min": 36, "pts": 33, "reb": 8, "ast": 5, "fg3m": 4},
    {"game_id": "g1", "player_name": "Benchwarmer Jr.", "min": 0, "pts": 0, "reb": 0, "ast": 0, "fg3m": 0},
])


def _bet(**kw):
    base = {"game_date": "2026-12-08", "matchup": "BOS @ ATL", "line": np.nan, "player": "", "price": -110}
    return {**base, **kw}


def test_grade_all_markets():
    rows = pd.DataFrame([
        _bet(market="h2h", side="BOS"), _bet(market="h2h", side="ATL"),
        _bet(market="spreads", side="ATL", line=14.5), _bet(market="spreads", side="BOS", line=-14.0),
        _bet(market="totals", side="Over", line=207.5), _bet(market="totals", side="Under", line=207.5),
        _bet(market="pts", side="under", line=32.5, player="Jayson Tatum"),
        _bet(market="reb", side="over", line=0.5, player="Benchwarmer"),       # 0 minutes -> void
        _bet(market="pts", side="over", line=0.5, player="Not On Roster"),     # didn't play -> void
        _bet(market="h2h", side="BOS", game_date="2026-12-20"),                # not played yet
    ])
    assert grade(rows, GAMES, PLAYERS)["result"].tolist() == [
        "win", "loss", "win", "push", "win", "loss", "loss", "void", "void", "pending"]


def test_profit():
    r = pd.Series(["win", "loss", "push", "void", "win"])
    p = profit(r, pd.Series([-110, -110, -110, -110, 150]), pd.Series([1.0, 2.0, 1.0, 1.0, 0.5]))
    assert p.tolist() == pytest.approx([100 / 110, -2.0, 0.0, 0.0, 0.75])


def _rows(logged_at, price, fair, flag):
    return pd.DataFrame([{
        "logged_at": logged_at, "kind": "game", "event_id": "e1", "game_date": "2026-12-08",
        "tip": "2026-12-09T00:30:00Z", "matchup": "BOS @ ATL", "market": "h2h", "side": "BOS", "player": "",
        "line": np.nan, "best_price": price, "best_book": "x", "n_books": 4, "fair_p": fair, "model_p": 0.7,
        "ev": 0.03, "flag": flag}])


def test_log_run_dedupes_snapshots_and_bets(tmp_path):
    pred, bets = tmp_path / "p.csv", tmp_path / "b.csv"
    assert log_run(_rows("2026-12-08T15:00:00Z", -120, 0.58, "+EV"), pred, bets) == 1
    assert log_run(_rows("2026-12-08T15:00:00Z", -120, 0.58, "+EV"), pred, bets) == 0   # same snapshot again
    assert log_run(_rows("2026-12-08T20:00:00Z", -130, 0.60, "+EV"), pred, bets) == 0   # same line already bet
    p = pd.read_csv(pred)
    assert len(p) == 2 and list(p.columns) == PRED_COLS
    b = pd.read_csv(bets)
    assert len(b) == 1 and b.loc[0, "price"] == -120 and b.loc[0, "source"] == "auto"


def test_closing_rows_and_clv():
    log = pd.concat([_rows("2026-12-08T15:00:00Z", -120, 0.58, "+EV"),
                     _rows("2026-12-08T23:00:00Z", -140, 0.62, ""),
                     _rows("2026-12-09T01:00:00Z", -500, 0.90, "")])   # after tip: ignored
    close = closing_rows(log)
    assert len(close) == 1 and close.loc[0, "fair_p"] == 0.62
    bets = pd.DataFrame([{"logged_at": "2026-12-08T15:00:00Z", "event_id": "e1", "market": "h2h", "side": "BOS",
                          "player": "", "line": np.nan, "price": -120}])
    out = add_clv(bets, log)
    assert out.loc[0, "close_fair_p"] == 0.62
    assert out.loc[0, "clv_ev"] == pytest.approx(0.62 * (1 + 100 / 120) - 1)          # beat the close


def test_summarize_and_model_vs_market():
    b = pd.DataFrame({"result": ["win", "loss", "push", "void", "pending"], "stake": 1.0,
                      "profit": [1.0, -1.0, 0.0, 0.0, 0.0], "ev": 0.03, "clv_ev": [0.01, -0.01, np.nan, np.nan, np.nan],
                      "market": "h2h"})
    s = summarize(b).iloc[0]
    assert s["bets"] == 3 and s["wins"] == 1 and s["units"] == 0 and s["roi"] == 0
    preds = pd.DataFrame({"kind": "prop", "market": "pts", "result": ["win", "loss"] * 50,
                          "fair_p": 0.5, "model_p": [0.6, 0.4] * 50})
    m = model_vs_market(preds).iloc[0]
    assert m["model_log_loss"] < m["market_log_loss"]


def test_snapshot_time():
    assert snapshot_time("data/odds/snapshots/nba_props_20261209T232631Z.json") == "2026-12-09T23:26:31Z"


def test_manual_bet_is_graded(tmp_path):
    from nba_model.tracking.log import _read, BET_COLS, add_manual_bet
    path = tmp_path / "b.csv"
    add_manual_bet({"game_date": "2026-12-08", "matchup": "BOS @ ATL", "market": "pts", "side": "over",
                    "line": 30.5, "player": "Jayson Tatum", "price": -115, "stake": 2.0}, path)
    b = _read(path, BET_COLS)
    assert b.loc[0, "kind"] == "prop" and b.loc[0, "source"] == "manual"
    g = grade(b, GAMES, PLAYERS)
    assert g.loc[0, "result"] == "win"
    assert profit(g["result"], g["price"], g["stake"]).iloc[0] == pytest.approx(2 * 100 / 115)
