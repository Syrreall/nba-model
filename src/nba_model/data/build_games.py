"""Turn raw team game logs into the two clean tables every later phase builds on.

team_games.parquet  one row per team per game (long), with opponent stats and
                    schedule context (rest days, back-to-backs). Rolling team
                    features in later phases are computed from this table.
games.parquet       one row per game (wide), home_* / away_* columns, plus the
                    targets: home_win, margin (home minus away) and total.

Every column here is either a pre-game fact (date, teams, rest) or a final result
(box score, targets). Nothing is a pre-game *feature* that summarizes past games;
those are built later with a strict shift so a game never sees its own result.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from nba_model.config import NO_CROWD_SEASONS

log = logging.getLogger(__name__)

BOX_COLS = [
    "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf",
]
REGULATION_TEAM_MINUTES = 240  # 5 players x 48 minutes
OT_TEAM_MINUTES = 25           # 5 players x 5 minutes


def clean_team_games(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw LeagueGameLog rows and drop games that fail integrity checks."""
    df = raw.rename(columns=str.lower).copy()
    df = df.rename(columns={"team_abbreviation": "team", "min": "team_min"})
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["is_home"] = df["matchup"].str.contains(" vs. ", regex=False)
    df = df.drop_duplicates(subset=["game_id", "team_id"])

    # Neutral-site games (international games, NBA Cup semis/final in Las Vegas) list
    # both teams as away ("A @ B" and "B @ A"). Keep them, flag them, and put the lower
    # team_id in the home slot so the wide table still has one home and one away team.
    # Models should drop home-court advantage when is_neutral == 1.
    n_home = df.groupby("game_id")["is_home"].transform("sum")
    n_rows = df.groupby("game_id")["team_id"].transform("size")
    df["is_neutral"] = (n_home == 0) & (n_rows == 2)
    min_team = df.groupby("game_id")["team_id"].transform("min")
    df.loc[df["is_neutral"], "is_home"] = df["team_id"] == min_team
    if df["is_neutral"].any():
        log.info("Flagged %d neutral-site games", df.loc[df["is_neutral"], "game_id"].nunique())

    # A valid game has exactly two rows: one home team, one away team, both with scores.
    g = df.groupby("game_id").agg(
        n=("team_id", "size"), n_home=("is_home", "sum"), pts_null=("pts", lambda s: s.isna().any())
    )
    bad = g[(g["n"] != 2) | (g["n_home"] != 1) | g["pts_null"]].index
    if len(bad):
        log.warning("Dropping %d games that fail integrity checks: %s", len(bad), list(bad[:10]))
        df = df[~df["game_id"].isin(bad)]

    df["num_ot"] = ((df["team_min"] - REGULATION_TEAM_MINUTES) / OT_TEAM_MINUTES).round().clip(lower=0).astype(int)
    # Standard possessions estimate (Oliver); averaged across both teams below.
    df["poss_est"] = df["fga"] + 0.44 * df["fta"] - df["oreb"] + df["tov"]

    keep = ["game_id", "game_date", "season", "season_type", "team_id", "team", "is_home", "is_neutral",
            "wl", "num_ot", "poss_est", *BOX_COLS]
    return df[keep].sort_values(["game_date", "game_id", "is_home"]).reset_index(drop=True)


def add_opponent_and_context(tg: pd.DataFrame) -> pd.DataFrame:
    """Attach opponent box score and schedule context to each team-game row."""
    opp = tg[["game_id", "team_id", "team", *BOX_COLS, "poss_est"]].rename(
        columns={c: f"opp_{c}" for c in ["team_id", "team", *BOX_COLS, "poss_est"]}
    )
    out = tg.merge(opp, on="game_id")
    out = out[out["team_id"] != out["opp_team_id"]].copy()

    out["win"] = (out["pts"] > out["opp_pts"]).astype(int)
    out["margin"] = out["pts"] - out["opp_pts"]
    out["possessions"] = (out["poss_est"] + out["opp_poss_est"]) / 2
    minutes_factor = 48 / (48 + 5 * out["num_ot"])  # pace per 48 regulation minutes
    out["pace"] = out["possessions"] * minutes_factor
    out["off_rtg"] = 100 * out["pts"] / out["possessions"]
    out["def_rtg"] = 100 * out["opp_pts"] / out["possessions"]
    out = out.drop(columns=["poss_est", "opp_poss_est"])

    # Schedule context, known before tip-off.
    out = out.sort_values(["team_id", "game_date", "game_id"])
    prev_date = out.groupby(["team_id", "season"])["game_date"].shift(1)
    out["rest_days"] = (out["game_date"] - prev_date).dt.days  # NaN for a team's season opener
    out["is_b2b"] = (out["rest_days"] == 1).astype(int)
    out["team_game_num"] = out.groupby(["team_id", "season"]).cumcount() + 1
    return out.sort_values(["game_date", "game_id", "is_home"]).reset_index(drop=True)


def to_wide_games(team_games: pd.DataFrame) -> pd.DataFrame:
    """One row per game: home_* and away_* columns plus targets."""
    per_team = ["team_id", "team", *BOX_COLS, "off_rtg", "rest_days", "is_b2b", "team_game_num"]
    shared = ["game_id", "game_date", "season", "season_type", "is_neutral", "num_ot", "possessions", "pace"]

    home = team_games[team_games["is_home"]][shared + per_team]
    away = team_games[~team_games["is_home"]][["game_id", *per_team]]
    games = home.rename(columns={c: f"home_{c}" for c in per_team}).merge(
        away.rename(columns={c: f"away_{c}" for c in per_team}), on="game_id", validate="one_to_one"
    )

    games["home_win"] = (games["home_pts"] > games["away_pts"]).astype(int)
    games["margin"] = games["home_pts"] - games["away_pts"]
    games["total"] = games["home_pts"] + games["away_pts"]
    games["rest_diff"] = games["home_rest_days"] - games["away_rest_days"]
    games["is_neutral"] = games["is_neutral"].astype(int)
    games["is_playoffs"] = (games["season_type"] == "playoffs").astype(int)
    games["no_crowd_season"] = games["season"].isin(NO_CROWD_SEASONS).astype(int)
    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def validate_games(games: pd.DataFrame) -> dict:
    """Sanity checks; raises on anything that would silently corrupt modeling."""
    assert games["game_id"].is_unique, "duplicate game_id"
    assert (games["home_team_id"] != games["away_team_id"]).all(), "team plays itself"
    assert (games["margin"] != 0).all(), "NBA games cannot end tied"
    assert games["total"].between(120, 400).all(), "implausible game total"
    assert games["pace"].between(75, 130).all(), "implausible pace"

    by_season = games.groupby(["season", "season_type"]).size().unstack(fill_value=0)
    return {
        "n_games": len(games),
        "date_range": (games["game_date"].min().date(), games["game_date"].max().date()),
        "home_win_rate": round(games["home_win"].mean(), 4),
        "games_by_season": by_season,
    }


def build(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    team_games = add_opponent_and_context(clean_team_games(raw))
    games = to_wide_games(team_games)
    return team_games, games
