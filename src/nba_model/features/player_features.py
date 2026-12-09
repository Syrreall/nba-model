"""Pre-game features for each player-game (for minutes and player-prop models).

Player history: exponentially weighted per-game averages and per-minute rates,
season-to-date averages, recent minutes, rest, and games missed since the player's
last appearance (players returning from injury often play reduced minutes).

Team context: home/away, rest, team and opponent pace and ratings, Elo margin
(blowouts cut starters' minutes), and teammates' missing value (more shots and
minutes to go around).

Every rolling stat is shifted one game, so a row sees only earlier games. Upcoming
games can be appended as rows with NaN stats; they then get the same values a
historical game would have had that morning.

Only games a player actually played are in the data, so these models predict a
player's stats *given that he plays*. That matches props: bets on a player who
doesn't play are voided.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STATS = ["min", "pts", "reb", "ast", "fg3m", "fga", "fta", "tov"]
TARGETS = ["min", "pts", "reb", "ast", "fg3m"]
GAME_HALFLIFE = 10
RATE_HALFLIFE = 20


def _ewm_shift(s: pd.Series, hl: float) -> pd.Series:
    return s.ewm(halflife=hl, min_periods=1).mean().shift(1)


def player_history_features(players: pd.DataFrame) -> pd.DataFrame:
    """players: one row per player-game (stats may be NaN for upcoming games); needs
    game_id, game_date, season, player_id, team_id, team_game_num and STATS columns."""
    p = players.sort_values(["player_id", "game_date", "game_id"]).copy()
    g = p.groupby("player_id", group_keys=False)

    for s in STATS:
        p[f"{s}_ewm"] = g[s].transform(lambda x: _ewm_shift(x, GAME_HALFLIFE))
    min_rate = g["min"].transform(lambda x: _ewm_shift(x, RATE_HALFLIFE))
    for s in STATS[1:]:
        num = g[s].transform(lambda x: _ewm_shift(x, RATE_HALFLIFE))
        p[f"{s}_per_min"] = num / min_rate.replace(0, np.nan)

    gs = p.groupby(["player_id", "season"], group_keys=False)
    n_prev = gs.cumcount()
    for s in ("min", "pts", "reb", "ast", "fg3m"):
        prior = gs[s].transform(lambda x: x.fillna(0).cumsum().shift(1))
        p[f"{s}_season"] = np.where(n_prev > 0, prior / n_prev.replace(0, np.nan), np.nan)
    p["min_last3"] = g["min"].transform(lambda x: x.rolling(3, min_periods=1).mean().shift(1))
    p["min_sd10"] = g["min"].transform(lambda x: x.rolling(10, min_periods=3).std().shift(1))

    p["games_before"] = g.cumcount()
    p["games_this_season"] = n_prev
    prev_date = g["game_date"].shift(1)
    p["player_rest_days"] = (p["game_date"] - prev_date).dt.days.clip(upper=10)
    # Team games missed since the player's last appearance (same team and season only).
    prev_num = g["team_game_num"].shift(1)
    same = (g["team_id"].shift(1) == p["team_id"]) & (g["season"].shift(1) == p["season"])
    p["games_missed"] = np.where(same, (p["team_game_num"] - prev_num - 1).clip(lower=0), np.nan)
    p["returning"] = (p["games_missed"] >= 3).astype(int)
    p["new_team"] = ((g["team_id"].shift(1) != p["team_id"]) & p["games_before"].gt(0)).astype(int)
    return p


def team_side_table(table: pd.DataFrame) -> pd.DataFrame:
    """One row per (game_id, team_id) with own and opponent pre-game team features."""
    own = ["rest_capped", "is_b2b", "pace_ewm", "off_rtg_ewm", "def_rtg_ewm", "net_rtg_ewm",
           "missing_value", "missing_vs_recent", "missing_minutes"]
    shared = ["game_id", "league_total_trailing", "league_pace_trailing", "is_playoffs"]
    rows = []
    for side, opp, sign in (("home", "away", 1), ("away", "home", -1)):
        d = table[shared].copy()
        d["team_id"] = table[f"{side}_team_id"]
        d["is_home"] = int(side == "home") * (1 - table["is_neutral"])
        d["team_elo_edge"] = sign * table["elo_diff"]
        for c in own:
            d[f"team_{c}"] = table.get(f"{side}_{c}")
            d[f"opp_{c}"] = table.get(f"{opp}_{c}")
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


PLAYER_FEATURES = (
    [f"{s}_ewm" for s in STATS] + [f"{s}_per_min" for s in STATS[1:]]
    + ["min_season", "pts_season", "reb_season", "ast_season", "fg3m_season", "min_last3", "min_sd10",
       "games_before", "games_this_season", "player_rest_days", "games_missed", "returning", "new_team",
       "exp_min_pre", "rating_pre"]
)
TEAM_FEATURES = [
    "is_home", "team_elo_edge", "team_rest_capped", "team_is_b2b", "team_pace_ewm", "team_off_rtg_ewm",
    "team_missing_value", "team_missing_vs_recent", "team_missing_minutes",
    "opp_def_rtg_ewm", "opp_pace_ewm", "opp_net_rtg_ewm", "opp_missing_value", "opp_is_b2b",
    "league_total_trailing", "league_pace_trailing", "is_playoffs",
]
FEATURES = PLAYER_FEATURES + TEAM_FEATURES


def build_player_table(players: pd.DataFrame, player_pre: pd.DataFrame, team_games: pd.DataFrame,
                       table: pd.DataFrame) -> pd.DataFrame:
    """All features + targets, one row per player-game."""
    p = players.merge(team_games[["game_id", "team_id", "team_game_num"]], on=["game_id", "team_id"], how="left")
    p = player_history_features(p)
    p = p.merge(player_pre[["game_id", "player_id", "exp_min_pre", "rating_pre"]], on=["game_id", "player_id"],
                how="left")
    p = p.merge(team_side_table(table), on=["game_id", "team_id"], how="left")
    return p.sort_values(["game_date", "game_id", "player_id"]).reset_index(drop=True)
