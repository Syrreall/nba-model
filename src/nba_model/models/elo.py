"""Elo ratings for NBA teams.

Standard Elo with three NBA-specific pieces (the same structure FiveThirtyEight used):
  * home-court advantage added to the home team's rating (none at neutral sites);
  * a margin-of-victory multiplier, damped for favorites so blowouts by strong teams
    don't inflate ratings (autocorrelation correction);
  * regression toward the mean between seasons, since rosters change.

`run_elo` walks games in date order and records each team's rating *before* the
game, so the pre-game columns never contain that game's result.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MEAN_RATING = 1505.0


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0               # update size
    home_adv: float = 100.0       # Elo points added to the home team
    season_carryover: float = 0.75  # share of (rating - mean) kept between seasons
    mov_exponent: float = 0.8     # margin-of-victory curve


def win_prob(rating_diff: float | np.ndarray) -> float | np.ndarray:
    """P(team A wins) given rating_A - rating_B (home advantage already included)."""
    return 1.0 / (1.0 + 10 ** (-np.asarray(rating_diff) / 400.0))


def mov_multiplier(margin: float, winner_diff: float, exponent: float) -> float:
    """Bigger wins move ratings more; damped when the favorite wins (winner_diff > 0)."""
    return ((abs(margin) + 3) ** exponent) / (7.5 + 0.006 * winner_diff)


def run_elo(games: pd.DataFrame, params: EloParams = EloParams()) -> pd.DataFrame:
    """Return games with pre-game Elo columns and the Elo home win probability.

    Expects columns: game_id, game_date, season, home_team_id, away_team_id,
    margin (home minus away), is_neutral.
    """
    g = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    ratings: dict[int, float] = {}
    last_season: dict[int, str] = {}

    n = len(g)
    home_pre = np.empty(n)
    away_pre = np.empty(n)
    probs = np.empty(n)

    home_ids = g["home_team_id"].to_numpy()
    away_ids = g["away_team_id"].to_numpy()
    seasons = g["season"].to_numpy()
    margins = g["margin"].to_numpy()
    neutral = g["is_neutral"].to_numpy().astype(bool)

    for i in range(n):
        h, a, season = home_ids[i], away_ids[i], seasons[i]
        for t in (h, a):
            if t not in ratings:
                ratings[t] = MEAN_RATING
            elif last_season[t] != season:  # first game of a new season: regress to mean
                ratings[t] = MEAN_RATING + params.season_carryover * (ratings[t] - MEAN_RATING)
            last_season[t] = season

        rh, ra = ratings[h], ratings[a]
        hca = 0.0 if neutral[i] else params.home_adv
        diff = rh + hca - ra
        p_home = win_prob(diff)
        home_pre[i], away_pre[i], probs[i] = rh, ra, p_home

        home_won = margins[i] > 0
        winner_diff = diff if home_won else -diff
        mult = mov_multiplier(margins[i], winner_diff, params.mov_exponent)
        shift = params.k * mult * ((1.0 if home_won else 0.0) - p_home)
        ratings[h] = rh + shift
        ratings[a] = ra - shift

    out = g.copy()
    out["home_elo_pre"] = home_pre
    out["away_elo_pre"] = away_pre
    out["elo_prob"] = probs
    return out


def current_ratings(games: pd.DataFrame, params: EloParams = EloParams()) -> pd.Series:
    """Ratings after the last game in `games`, indexed by team_id (for predicting tonight)."""
    return _final_ratings(run_elo(games, params), params)


def _final_ratings(rated: pd.DataFrame, params: EloParams) -> pd.Series:
    """Apply each game's update to its pre-game ratings; the last write per team wins."""
    ratings: dict[int, float] = {}
    for row in rated.itertuples(index=False):
        hca = 0.0 if row.is_neutral else params.home_adv
        diff = row.home_elo_pre + hca - row.away_elo_pre
        home_won = row.margin > 0
        mult = mov_multiplier(row.margin, diff if home_won else -diff, params.mov_exponent)
        shift = params.k * mult * ((1.0 if home_won else 0.0) - row.elo_prob)
        ratings[row.home_team_id] = row.home_elo_pre + shift
        ratings[row.away_team_id] = row.away_elo_pre - shift
    return pd.Series(ratings, name="elo").sort_values(ascending=False)


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def tune_elo(
    games: pd.DataFrame,
    eval_seasons: list[str],
    grid: dict[str, list[float]] | None = None,
) -> tuple[EloParams, pd.DataFrame]:
    """Grid-search Elo parameters by log loss on `eval_seasons` only.

    Use early seasons here and keep later seasons for the out-of-sample backtest.
    """
    grid = grid or {
        "k": [8, 11, 14, 17, 20, 25],
        "home_adv": [20, 35, 50, 65, 80, 100],
        "season_carryover": [0.5, 0.6, 0.7, 0.8],
    }
    rows = []
    for k in grid["k"]:
        for hca in grid["home_adv"]:
            for carry in grid["season_carryover"]:
                p = EloParams(k=k, home_adv=hca, season_carryover=carry)
                rated = run_elo(games, p)
                m = rated["season"].isin(eval_seasons)
                y = (rated.loc[m, "margin"] > 0).to_numpy().astype(float)
                rows.append({"k": k, "home_adv": hca, "season_carryover": carry,
                             "log_loss": log_loss(y, rated.loc[m, "elo_prob"].to_numpy())})
    results = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    best = results.iloc[0]
    params = EloParams(k=float(best.k), home_adv=float(best.home_adv),
                       season_carryover=float(best.season_carryover))
    return params, results
