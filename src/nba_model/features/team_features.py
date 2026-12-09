"""Pre-game team features built from past games only.

Every rolling stat is computed on a team's history and then shifted by one game,
so the value attached to a game summarizes games strictly before it. The
`test_no_leakage` test checks this by changing one game's result and confirming
that game's own features don't move.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REST_CAP = 4           # 4+ days of rest behaves like full rest
EWM_HALFLIFE = 12      # games; recent form, carried across seasons
SEASON_SHRINK = 10     # pseudo-games of league-average (0) net rating mixed in early season

ROLLING_STATS = ["net_rtg", "off_rtg", "def_rtg", "pace"]


def add_team_form(team_games: pd.DataFrame) -> pd.DataFrame:
    """Per team-game: exponentially weighted and season-to-date form, all pre-game."""
    tg = team_games.sort_values(["team_id", "game_date", "game_id"]).copy()
    tg["net_rtg"] = tg["off_rtg"] - tg["def_rtg"]
    by_team = tg.groupby("team_id", group_keys=False)

    # Recent form: EWM over the team's whole history, shifted so game N sees games < N.
    for col in ROLLING_STATS:
        tg[f"{col}_ewm"] = by_team[col].transform(
            lambda s: s.ewm(halflife=EWM_HALFLIFE, min_periods=1).mean().shift(1)
        )

    # Season-to-date net rating, shrunk toward 0 so 3 games don't look like a dynasty.
    by_team_season = tg.groupby(["team_id", "season"], group_keys=False)
    prior_sum = by_team_season["net_rtg"].transform(lambda s: s.cumsum().shift(1).fillna(0))
    prior_n = by_team_season.cumcount()  # games already played this season
    tg["net_rtg_season"] = prior_sum / (prior_n + SEASON_SHRINK)
    tg["games_played"] = prior_n

    tg["rest_capped"] = tg["rest_days"].clip(upper=REST_CAP).fillna(REST_CAP)
    return tg


FORM_COLS = [f"{c}_ewm" for c in ROLLING_STATS] + ["net_rtg_season", "games_played", "rest_capped"]


def attach_to_games(games: pd.DataFrame, team_form: pd.DataFrame) -> pd.DataFrame:
    """Join each side's pre-game form onto the wide games table."""
    cols = ["game_id", "team_id", *FORM_COLS]
    out = games.copy()
    for side in ("home", "away"):
        f = team_form[cols].rename(columns={c: f"{side}_{c}" for c in FORM_COLS})
        out = out.merge(f, left_on=["game_id", f"{side}_team_id"], right_on=["game_id", "team_id"],
                        how="left", validate="one_to_one").drop(columns="team_id")
    return out


def build_model_table(games: pd.DataFrame, team_games: pd.DataFrame, elo_rated: pd.DataFrame,
                      home_adv: float, team_availability: pd.DataFrame | None = None) -> pd.DataFrame:
    """Games + Elo + team form (+ player availability) + model-ready differences."""
    df = attach_to_games(games, add_team_form(team_games))
    if team_availability is not None:
        from nba_model.features.availability import attach_availability
        df = attach_availability(df, team_availability)
    df = df.merge(elo_rated[["game_id", "home_elo_pre", "away_elo_pre", "elo_prob"]],
                  on="game_id", validate="one_to_one")

    hca = np.where(df["is_neutral"] == 1, 0.0, home_adv)
    df["elo_diff"] = df["home_elo_pre"] + hca - df["away_elo_pre"]
    df["elo_logit"] = df["elo_diff"] * np.log(10) / 400  # Elo's implied log-odds
    df["net_rtg_ewm_diff"] = df["home_net_rtg_ewm"] - df["away_net_rtg_ewm"]
    df["net_rtg_season_diff"] = df["home_net_rtg_season"] - df["away_net_rtg_season"]
    df["rest_diff_capped"] = df["home_rest_capped"] - df["away_rest_capped"]
    df["home_court"] = 1 - df["is_neutral"]
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return add_league_environment(df)


LEAGUE_WINDOW = 300  # games, about 3-4 weeks of the regular season


def add_league_environment(df: pd.DataFrame, window: int = LEAGUE_WINDOW) -> pd.DataFrame:
    """League-wide scoring level from the last `window` games played on earlier dates.

    Scoring drifts up season to season (about 212 to 230 points a game since 2017), so
    the totals model needs the current level, not a fixed average. Games on the same
    date never see each other.
    """
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    # Unplayed games (upcoming rows, NaN totals) are skipped in sums and counts.
    played = df["total"].notna().to_numpy()
    csum_total = np.concatenate([[0.0], df["total"].fillna(0).cumsum().to_numpy()])
    csum_pace = np.concatenate([[0.0], df["pace"].fillna(0).cumsum().to_numpy()])
    csum_n = np.concatenate([[0], np.cumsum(played)])
    first_idx_of_date = df.groupby("game_date").cumcount().to_numpy()
    end = np.arange(len(df)) - first_idx_of_date  # index of the date's first game
    # Start `window` played games back from `end`.
    start = np.searchsorted(csum_n, np.maximum(csum_n[end] - window, 0), side="left")
    n = csum_n[end] - csum_n[start]
    with np.errstate(invalid="ignore", divide="ignore"):
        df["league_total_trailing"] = np.where(n > 0, (csum_total[end] - csum_total[start]) / n, np.nan)
        df["league_pace_trailing"] = np.where(n > 0, (csum_pace[end] - csum_pace[start]) / n, np.nan)
    df["pace_ewm_sum"] = df["home_pace_ewm"] + df["away_pace_ewm"]
    # Expected points per 100 for each side: own offense vs. opponent's defense.
    df["home_exp_eff"] = (df["home_off_rtg_ewm"] + df["away_def_rtg_ewm"]) / 2
    df["away_exp_eff"] = (df["away_off_rtg_ewm"] + df["home_def_rtg_ewm"]) / 2
    return df
