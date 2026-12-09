"""Build the daily +EV table from current odds and model predictions.

For each game, market (moneyline / spread / total) and side:
  fair_consensus  median no-vig probability across books (the market's fair price)
  model_p         the model's own probability
  anchored_p      market and model combined with weights fit on history
                  (phase4_anchor_weights.json). Weights whose 95% interval includes the
                  neutral value (market 1, model 0) are set to it; negative model
                  weights are clipped to 0. Today both are neutral, so anchored_p is
                  the market's fair price and flags come from line shopping.
  best_price      best price across books, and which book
  ev_shop         EV of the best price at the consensus fair probability ("line shopping")
  ev_anchored     EV of the best price at the anchored probability; this drives the flag

Spreads and totals are compared at the consensus line only (the most common number
across books), so prices are comparable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_model.odds.pricing import (
    expected_value, kelly_fraction, logit, market_anchored_prob, no_vig_two_way, sigmoid,
)

MIN_EV = 0.02     # flag threshold: 2% expected return per unit
MIN_BOOKS = 3     # need at least this many books at the consensus line


def _pairs(odds: pd.DataFrame, market: str, a: str, b: str) -> pd.DataFrame:
    """One row per (event, book) with both sides' prices (and the line)."""
    m = odds[odds["market"] == market]
    pa = m[m["outcome"] == a].set_index(["event_id", "book"])
    pb = m[m["outcome"] == b].set_index(["event_id", "book"])
    j = pa[["price", "point"]].join(pb[["price", "point"]], lsuffix="_a", rsuffix="_b", how="inner")
    return j.reset_index()


def build_ev_table(odds: pd.DataFrame, preds: pd.DataFrame, anchors: dict) -> pd.DataFrame:
    games = odds[["event_id", "game_date", "commence_time", "home_team", "away_team"]].drop_duplicates("event_id")
    p = games.merge(preds, on=["game_date", "home_team", "away_team"], how="left")
    ml = anchors["moneyline"]
    w_mkt = ml.get("w_market_used", ml["w_market"])
    w_mod = max(ml.get("w_model_used", ml["w_model"]), 0.0)    # never fade the model
    s_spread = max(anchors["spread"]["slope_per_point"], 0.0)
    s_total = max(anchors["total"]["slope_per_point"], 0.0)

    rows = []
    specs = (("h2h", "home", "away"), ("spreads", "home", "away"), ("totals", "over", "under"))
    for market, a, b in specs:
        pr = _pairs(odds, market, a, b)
        if pr.empty:
            continue
        if market != "h2h":
            # Consensus line = most common line for side a; keep only books offering it.
            cons = pr.groupby("event_id")["point_a"].agg(lambda s: s.mode().iloc[0]).rename("line")
            pr = pr.merge(cons, on="event_id")
            pr = pr[pr["point_a"] == pr["line"]]
        else:
            pr["line"] = np.nan
        pr["fair_a"], pr["fair_b"] = no_vig_two_way(pr["price_a"], pr["price_b"])
        g = pr.groupby("event_id").agg(
            line=("line", "first"), n_books=("book", "nunique"),
            fair_a=("fair_a", "median"),
            best_a=("price_a", "max"), best_b=("price_b", "max"))
        book_a = pr.loc[pr.groupby("event_id")["price_a"].idxmax(), ["event_id", "book"]].set_index("event_id")["book"]
        book_b = pr.loc[pr.groupby("event_id")["price_b"].idxmax(), ["event_id", "book"]].set_index("event_id")["book"]
        g["book_a"], g["book_b"] = book_a, book_b
        g = g.join(p.set_index("event_id"))

        # Model probability for side a.
        if market == "h2h":
            model_a = g["p_home_win"]
            anch_a = market_anchored_prob(g["fair_a"], model_a.fillna(g["fair_a"]), w_mkt, w_mod)
            edge = pd.Series(np.nan, index=g.index)
        elif market == "spreads":
            # Home covers if margin + home_line > 0.
            model_a = pd.Series(norm.cdf((g["pred_margin"] + g["line"]) / g["sigma_margin"]), index=g.index)
            edge = g["pred_margin"] + g["line"]
            anch_a = sigmoid(logit(g["fair_a"]) + s_spread * edge.fillna(0))
        else:
            model_a = pd.Series(1 - norm.cdf((g["line"] - g["pred_total"]) / g["sigma_total"]), index=g.index)
            edge = g["pred_total"] - g["line"]
            anch_a = sigmoid(logit(g["fair_a"]) + s_total * edge.fillna(0))

        for side, fair, model, anch, best, book, sign in (
                (a, g["fair_a"], model_a, anch_a, g["best_a"], g["book_a"], 1),
                (b, 1 - g["fair_a"], 1 - model_a, 1 - anch_a, g["best_b"], g["book_b"], -1)):
            line = g["line"] if market == "spreads" and side == "home" else \
                -g["line"] if market == "spreads" else g["line"]
            rows.append(pd.DataFrame({
                "event_id": g.index, "game_date": g["game_date"], "tip_et": g["commence_time"].dt.tz_convert("US/Eastern"),
                "matchup": g["away_team"] + " @ " + g["home_team"], "market": market,
                "side": [_side_label(market, side, h, aw) for h, aw in zip(g["home_team"], g["away_team"])],
                "line": line, "n_books": g["n_books"], "best_price": best, "best_book": book,
                "fair_consensus": fair, "model_p": model, "anchored_p": anch,
                "model_edge_pts": sign * edge,
                "ev_shop": expected_value(fair, best), "ev_model_raw": expected_value(model, best),
                "ev_anchored": expected_value(anch, best),
                "kelly_quarter": kelly_fraction(anch, best),
                "injury_report": g.apply(lambda r: _report_note(r), axis=1),
            }))
    t = pd.concat(rows, ignore_index=True)
    t["flag"] = np.where((t["ev_anchored"] >= MIN_EV) & (t["n_books"] >= MIN_BOOKS), "+EV", "")
    return t.sort_values(["tip_et", "matchup", "market", "side"]).reset_index(drop=True)


def _side_label(market: str, side: str, home: str, away: str) -> str:
    if market == "totals":
        return side.title()
    return home if side == "home" else away


def _report_note(r) -> str:
    if pd.isna(r.get("home_report_rows")):
        return "no prediction"
    if r["home_report_rows"] == 0 and r["away_report_rows"] == 0:
        return "no injury report yet"
    outs = [f"{t}: {o}" for t, o in ((r["home_team"], r["home_out"]), (r["away_team"], r["away_out"])) if o]
    return "; ".join(outs) if outs else "none out"
