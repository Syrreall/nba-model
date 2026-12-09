"""Predictions for games that haven't been played yet.

Pre-game features are built by the same code used in the backtests. Upcoming games
are appended to the history as rows with no result; every rolling feature is already
shifted to use only earlier games, so those rows get exactly the values a historical
game would have had the morning it was played.

Player availability comes from the latest official injury report: each roster
player's value times P(miss | status), the miss rates measured in
validate_injury_reports.py.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_model.config import current_season_start_year, season_string
from nba_model.data.injury_report import fetch_report, match_report_to_players, parse_report
from nba_model.features.availability import (
    compute_availability, current_roster, replacement_rate,
)
from nba_model.features.team_features import build_model_table
from nba_model.models.elo import EloParams, current_ratings, win_prob
from nba_model.models.spread_total import features_for, ridge_model
from nba_model.models.win_prob import FEATURE_SETS, make_model

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
TRAIN_START = "2018-19"
LOGREG_C = 0.01


def latest_injury_report(now: datetime | None = None) -> tuple[pd.DataFrame, str | None]:
    """Most recent report published today (or yesterday), parsed."""
    now = now or datetime.now(ET)
    for day, hours in ((now.date(), range(now.hour, -1, -1)), ((now - timedelta(days=1)).date(), range(23, -1, -1))):
        res = fetch_report(day, hours=tuple(hours))
        if res:
            return parse_report(res[0]), res[1]
    return pd.DataFrame(), None


def _future_rows(upcoming: pd.DataFrame, games: pd.DataFrame, team_games: pd.DataFrame, season: str
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Placeholder games / team_games rows (no results) for upcoming matchups."""
    ids = dict(zip(games["home_team"], games["home_team_id"])) | dict(zip(games["away_team"], games["away_team_id"]))
    up = upcoming.copy().reset_index(drop=True)
    up["game_id"] = [f"UP{i:04d}" for i in range(len(up))]
    up["home_team_id"] = up["home_team"].map(ids)
    up["away_team_id"] = up["away_team"].map(ids)
    up["season"], up["season_type"], up["is_neutral"] = season, "regular", 0
    up["no_crowd_season"], up["is_playoffs"] = 0, 0

    last = team_games[team_games["season"] == season].groupby("team_id").agg(
        last_date=("game_date", "max"), n=("game_id", "size"))
    tg_rows = []
    for r in up.itertuples(index=False):
        for side, tid in (("home", r.home_team_id), ("away", r.away_team_id)):
            prev = last["last_date"].get(tid)
            rest = (r.game_date - prev).days if prev is not None else np.nan
            tg_rows.append({"game_id": r.game_id, "game_date": r.game_date, "season": season, "season_type": "regular",
                            "team_id": tid, "is_home": side == "home", "is_neutral": False,
                            "rest_days": rest, "is_b2b": int(rest == 1), "team_game_num": last["n"].get(tid, 0) + 1})
    tg_up = pd.DataFrame(tg_rows)

    g_up = up.copy()
    for side in ("home", "away"):
        t = tg_up[tg_up["is_home"] == (side == "home")].set_index("game_id")
        for c in ("rest_days", "is_b2b", "team_game_num"):
            g_up[f"{side}_{c}"] = g_up["game_id"].map(t[c])
    g_up["rest_diff"] = g_up["home_rest_days"] - g_up["away_rest_days"]
    return g_up, tg_up


def upcoming_availability(up_tg: pd.DataFrame, players: pd.DataFrame, team_games: pd.DataFrame,
                          team_av: pd.DataFrame, report: pd.DataFrame, miss_rate: dict, season: str) -> pd.DataFrame:
    """Report-based availability features for each upcoming team-game."""
    repl = replacement_rate(players, "2017-18")
    _, _, state = compute_availability(players, team_games, repl, return_state=True)
    roster = current_roster(state, season)
    abbr = dict(zip(team_games["team_id"], team_games["team"]))
    roster["team"] = roster["team_id"].map(abbr)

    if not report.empty:
        rep = match_report_to_players(report, players.assign(team=players["team"]))
    else:
        rep = pd.DataFrame(columns=["game_date", "team", "player_id", "status"])

    # Recent absence level (EWM including the latest game), as in add_availability_trend.
    tav = team_av.merge(team_games[["game_id", "team_id", "game_date"]], on=["game_id", "team_id"])
    recent = (tav.sort_values("game_date").groupby("team_id")["missing_value"]
              .apply(lambda s: s.ewm(halflife=12, min_periods=1).mean().iloc[-1]))

    rows, roster_rows = [], []
    for r in up_tg.itertuples(index=False):
        ros = roster[roster["team_id"] == r.team_id]
        st = rep[(rep["team"] == abbr.get(r.team_id)) & (rep["game_date"] == r.game_date)]
        status = ros["player_id"].map(st.drop_duplicates("player_id").set_index("player_id")["status"]) \
            if len(st) else pd.Series(index=ros.index, dtype=object)
        p_miss = status.map(miss_rate).fillna(miss_rate.get("Not listed", 0.0))
        miss = float((ros["value"].clip(lower=0) * p_miss).sum())
        roster_rows.append(ros.assign(game_id=r.game_id, game_date=r.game_date, p_miss=p_miss.values,
                                      status=status.values if len(status) else None))
        rows.append({"game_id": r.game_id, "team_id": r.team_id,
                     "missing_value": miss,
                     "missing_minutes": float((ros["exp_min"] * p_miss).sum()),
                     "available_value": float((ros["value"] * (1 - p_miss)).sum()),
                     "n_missing_starters": float(((ros["exp_min"] >= 28) * p_miss).sum()),
                     "top_missing_value": float((ros["value"] * (p_miss >= 0.5)).max() if len(ros) else 0.0),
                     "missing_value_recent": float(recent.get(r.team_id, 0.0)),
                     "report_rows": len(st),
                     "players_out": ", ".join(sorted(
                         players.drop_duplicates("player_id").set_index("player_id")["player_name"]
                         .reindex(ros.loc[p_miss >= 0.5, "player_id"]).dropna()))})
    out = pd.DataFrame(rows)
    out["missing_vs_recent"] = out["missing_value"] - out["missing_value_recent"]
    roster_up = pd.concat(roster_rows, ignore_index=True) if roster_rows else pd.DataFrame()
    return out, roster_up


def predict_upcoming(upcoming: pd.DataFrame, games: pd.DataFrame, team_games: pd.DataFrame,
                     players: pd.DataFrame, team_av: pd.DataFrame, elo_params: EloParams,
                     report: pd.DataFrame, miss_rate: dict, return_context: bool = False):
    """Win probability, margin and total for each upcoming game (home perspective).

    upcoming: game_date, home_team, away_team (NBA abbreviations).
    return_context: also return a dict with the full feature table (history + upcoming
    rows), the upcoming team_games rows and each roster player's P(miss), for props.
    """
    season = season_string(current_season_start_year(pd.Timestamp(upcoming["game_date"].min()).date()))
    g_up, tg_up = _future_rows(upcoming, games, team_games, season)

    # Elo: current ratings (after the latest game) for upcoming rows.
    from nba_model.models.elo import run_elo
    rated = run_elo(games, elo_params)
    ratings = current_ratings(games, elo_params)
    elo_up = pd.DataFrame({"game_id": g_up["game_id"],
                           "home_elo_pre": g_up["home_team_id"].map(ratings),
                           "away_elo_pre": g_up["away_team_id"].map(ratings)})
    elo_up["elo_prob"] = win_prob(elo_up["home_elo_pre"] + elo_params.home_adv - elo_up["away_elo_pre"])

    av_up, roster_up = upcoming_availability(tg_up, players, team_games, team_av, report, miss_rate, season)
    all_games = pd.concat([games, g_up], ignore_index=True)
    all_tg = pd.concat([team_games, tg_up], ignore_index=True)
    all_av = pd.concat([team_av, av_up.drop(columns=["report_rows", "players_out"])], ignore_index=True)
    all_elo = pd.concat([rated[["game_id", "home_elo_pre", "away_elo_pre", "elo_prob"]], elo_up], ignore_index=True)
    table = build_model_table(all_games, all_tg, all_elo, elo_params.home_adv, all_av)

    hist = table[~table["game_id"].str.startswith("UP") & (table["season"] >= TRAIN_START)]
    fut = table[table["game_id"].str.startswith("UP")].copy()

    feats = FEATURE_SETS["logreg_inj"]
    tr = hist.dropna(subset=feats)
    fut["p_home_win"] = make_model(LOGREG_C).fit(tr[feats], tr["home_win"]).predict_proba(fut[feats])[:, 1]
    for task in ("margin", "total"):
        f = features_for(task, "ridge_inj")
        tr = hist.dropna(subset=f + [task])
        m = ridge_model().fit(tr[f], tr[task])
        fut[f"pred_{task}"] = m.predict(fut[f])
        fut[f"sigma_{task}"] = float(np.std(tr[task] - m.predict(tr[f])))

    info = av_up.set_index(["game_id", "team_id"])
    for side in ("home", "away"):
        key = list(zip(fut["game_id"], fut[f"{side}_team_id"]))
        fut[f"{side}_out"] = [info["players_out"].get(k, "") for k in key]
        fut[f"{side}_report_rows"] = [info["report_rows"].get(k, 0) for k in key]
    cols = ["game_id", "game_date", "home_team", "away_team", "p_home_win", "elo_prob", "pred_margin", "sigma_margin",
            "pred_total", "sigma_total", "home_missing_value", "away_missing_value", "home_out", "away_out",
            "home_report_rows", "away_report_rows", "home_rest_days", "away_rest_days"]
    out = fut[cols].reset_index(drop=True)
    if return_context:
        return out, {"table": table, "team_games_up": tg_up, "roster": roster_up, "season": season}
    return out
