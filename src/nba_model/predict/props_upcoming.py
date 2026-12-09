"""Player-prop predictions for upcoming games.

Roster players with less than a 50% chance of missing (per the latest injury report)
get an upcoming row appended to their history; player features are rebuilt so the
row carries pre-game values. Final XGBoost models (one per stat, fit on every
completed game since 2018-19) predict each stat, and the empirical error distribution
from the walk-forward backtest turns predictions into P(over line).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from nba_model.features.player_features import FEATURES, TARGETS, build_player_table
from nba_model.models.props import STAT_TARGETS, EmpiricalResidualDist, xgb_props
from nba_model.odds.pricing import expected_value, no_vig_two_way

TRAIN_START = "2018-19"


def _norm(name: str) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name).lower())
    return re.sub(r"[^a-z]", "", s)


def predict_player_props(players: pd.DataFrame, player_pre: pd.DataFrame, team_games: pd.DataFrame,
                         context: dict) -> pd.DataFrame:
    """Predicted minutes and stats for every likely-active roster player in upcoming games."""
    roster = context["roster"]
    tg_up = context["team_games_up"]
    active = roster[roster["p_miss"] < 0.5]
    names = players.drop_duplicates("player_id", keep="last").set_index("player_id")
    up = active.merge(tg_up[["game_id", "team_id", "team_game_num"]], on=["game_id", "team_id"])
    fut = pd.DataFrame({
        "game_id": up["game_id"], "game_date": up["game_date"], "season": context["season"],
        "season_type": "regular", "player_id": up["player_id"],
        "player_name": up["player_id"].map(names["player_name"]), "team_id": up["team_id"],
        "team": up["player_id"].map(names["team"]),
    })
    pre_fut = pd.DataFrame({"game_id": up["game_id"], "player_id": up["player_id"],
                            "exp_min_pre": up["exp_min"], "rating_pre": up["rating"]})

    all_players = pd.concat([players, fut], ignore_index=True)
    all_pre = pd.concat([player_pre, pre_fut], ignore_index=True)
    all_tg = pd.concat([team_games, tg_up], ignore_index=True)
    pt = build_player_table(all_players, all_pre, all_tg, context["table"])

    hist = pt[~pt["game_id"].astype(str).str.startswith("UP") & (pt["season"] >= TRAIN_START)
              & (pt["games_before"] >= 1)]
    new = pt[pt["game_id"].astype(str).str.startswith("UP")].copy()
    for tgt in TARGETS:
        new[f"pred_{tgt}"] = np.clip(xgb_props().fit(hist[FEATURES], hist[tgt]).predict(new[FEATURES]), 0, None)
    new = new.merge(active[["game_id", "player_id", "status", "p_miss"]], on=["game_id", "player_id"], how="left")
    keep = ["game_id", "game_date", "player_id", "player_name", "team", "status", "p_miss",
            "exp_min_pre", "pred_min"] + [f"pred_{t}" for t in STAT_TARGETS]
    return new[keep].reset_index(drop=True)


def props_ev_table(prop_odds: pd.DataFrame, player_preds: pd.DataFrame, backtest: pd.DataFrame,
                   min_books: int = 3, min_ev: float = 0.02) -> pd.DataFrame:
    """Compare prop prices with the model.

    Consensus line = most common line across books for a player/stat; only books
    offering it are compared. fair_over = median no-vig over probability across them.
    model_over from the empirical error distribution. Flag (+EV) from line shopping
    only, as for game markets: the props model has no market backtest (no free
    historical prop lines), so its probabilities are shown but don't drive flags.
    """
    o = prop_odds.dropna(subset=["player", "line"])
    over = o[o["side"] == "over"].set_index(["event_id", "book", "stat", "player"])
    under = o[o["side"] == "under"].set_index(["event_id", "book", "stat", "player"])
    pr = over[["line", "price", "home_team", "away_team"]].join(
        under[["line", "price"]], rsuffix="_u", how="inner").reset_index()
    pr = pr[pr["line"] == pr["line_u"]]
    cons = pr.groupby(["event_id", "stat", "player"])["line"].agg(lambda s: s.mode().iloc[0]).rename("cons_line")
    pr = pr.merge(cons, on=["event_id", "stat", "player"])
    pr = pr[pr["line"] == pr["cons_line"]]
    pr["fair_over"], _ = no_vig_two_way(pr["price"], pr["price_u"])

    g = pr.groupby(["event_id", "stat", "player"]).agg(
        matchup=("away_team", "first"), home=("home_team", "first"), line=("line", "first"),
        n_books=("book", "nunique"), fair_over=("fair_over", "median"),
        best_over=("price", "max"), best_under=("price_u", "max")).reset_index()
    g["matchup"] = g["matchup"] + " @ " + g["home"]
    best_o = pr.loc[pr.groupby(["event_id", "stat", "player"])["price"].idxmax()]
    best_u = pr.loc[pr.groupby(["event_id", "stat", "player"])["price_u"].idxmax()]
    g = g.merge(best_o[["event_id", "stat", "player", "book"]].rename(columns={"book": "book_over"}),
                on=["event_id", "stat", "player"])
    g = g.merge(best_u[["event_id", "stat", "player", "book"]].rename(columns={"book": "book_under"}),
                on=["event_id", "stat", "player"])

    pp = player_preds.copy()
    pp["key"] = pp["player_name"].map(_norm)
    g["key"] = g["player"].map(_norm)
    rows = []
    for stat in STAT_TARGETS:
        dist = EmpiricalResidualDist().fit(backtest[f"pred_{stat}_xgb"], backtest[stat])
        s = g[g["stat"] == stat].merge(
            pp[["key", "team", "status", "pred_min", f"pred_{stat}"]].rename(columns={f"pred_{stat}": "pred"}),
            on="key", how="left")
        has = s["pred"].notna()
        s["model_over"] = np.nan
        s.loc[has, "model_over"] = dist.prob_over(s.loc[has, "pred"], s.loc[has, "line"])
        rows.append(s)
    t = pd.concat(rows, ignore_index=True)
    t["ev_shop_over"] = expected_value(t["fair_over"], t["best_over"])
    t["ev_shop_under"] = expected_value(1 - t["fair_over"], t["best_under"])
    t["model_minus_market"] = t["model_over"] - t["fair_over"]
    t["flag"] = np.select(
        [(t["ev_shop_over"] >= min_ev) & (t["n_books"] >= min_books),
         (t["ev_shop_under"] >= min_ev) & (t["n_books"] >= min_books)], ["+EV over", "+EV under"], "")
    return t.drop(columns=["key", "home"]).sort_values(["matchup", "player", "stat"]).reset_index(drop=True)
