"""Player availability: how much value is each team missing tonight?

Player value
  Each player-game gets a Hollinger Game Score (a box-score summary scaled like points).
  A player's rating is his exponentially weighted Game Score per minute, shrunk
  toward replacement level when he has few games. His expected minutes are an EWM of
  minutes in games he played. Value over replacement per game:

      value = expected_minutes * (rating - replacement_rate)

Team missing value
  A team's roster for a game is every player whose most recent game (before that
  date) was for this team, this season, within its last ROSTER_WINDOW games. Roster
  players who don't appear in the box score were out (injury, rest, suspension).
  missing_value sums their value.

Timing: absences come from the box score, i.e. the final inactive list, which is
public before tip-off. So these features carry the same information the closing line
had. They can't be used in the same way for opening lines or early bets; for those,
use the official injury report (data/injury_report.py), which also has "Questionable".

The computation walks dates in order and updates player state only after all of a
date's games are processed, so no game sees its own or any same-day result.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

MIN_HALFLIFE = 8        # games, expected minutes react fast (role changes)
RATING_HALFLIFE = 25    # games, per-minute quality is more stable
RATING_SHRINK = 5       # pseudo-games at replacement level
ROSTER_WINDOW = 15      # team games since a player's last appearance to still count him
STARTER_MINUTES = 28    # expected minutes that mark a starter-level player


def game_score(df: pd.DataFrame) -> pd.Series:
    """Hollinger Game Score from a box-score row (column names lowercase)."""
    return (df["pts"] + 0.4 * df["fgm"] - 0.7 * df["fga"] - 0.4 * (df["fta"] - df["ftm"])
            + 0.7 * df["oreb"] + 0.3 * df["dreb"] + df["stl"] + 0.7 * df["ast"]
            + 0.7 * df["blk"] - 0.4 * df["pf"] - df["tov"])


def clean_player_logs(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=str.lower).rename(columns={"team_abbreviation": "team"}).copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.drop_duplicates(["game_id", "player_id"])
    df["gs"] = game_score(df)
    keep = ["game_id", "game_date", "season", "season_type", "player_id", "player_name", "team_id",
            "team", "min", "pts", "reb", "ast", "fg3m", "stl", "blk", "tov", "fga", "fta",
            "plus_minus", "gs"]
    return df[keep].sort_values(["game_date", "game_id", "team_id"]).reset_index(drop=True)


def replacement_rate(players: pd.DataFrame, season: str) -> float:
    """Game Score per minute of a fringe rotation player (20th percentile by minutes),
    measured on one early season so later seasons don't leak into the constant."""
    s = players[(players["season"] == season)]
    per = s.groupby("player_id").agg(gs=("gs", "sum"), mins=("min", "sum"))
    per = per[per["mins"] >= 300]
    rate = (per["gs"] / per["mins"]).sort_values()
    w = per.loc[rate.index, "mins"].cumsum() / per["mins"].sum()
    return float(rate[w >= 0.20].iloc[0])


@dataclass
class _PlayerState:
    team_id: int
    season: str
    last_team_seq: int
    exp_min: float
    gs_ewm: float
    min_ewm: float
    n_games: int


def _alpha(halflife: float) -> float:
    return 1 - 0.5 ** (1 / halflife)


def compute_availability(players: pd.DataFrame, team_games: pd.DataFrame, repl: float,
                         return_roster: bool = False, return_state: bool = False):
    """Returns (team_availability, player_pregame), plus roster if return_roster and the
    final player state (each player's value after his last game) if return_state.

    team_availability: one row per team-game with missing/available value features.
    player_pregame:    one row per player-game with the player's pre-game expected
                       minutes and rating (the starting point for the props model).
    roster:            one row per (team-game, roster player) with his pre-game value
                       and whether he played. Used to apply injury-report statuses.
    """
    a_min, a_rat = _alpha(MIN_HALFLIFE), _alpha(RATING_HALFLIFE)

    tg = team_games[["game_id", "game_date", "season", "team_id"]].sort_values(["game_date", "game_id"])
    tg = tg.assign(team_seq=tg.groupby(["team_id", "season"]).cumcount())
    played_by = players.groupby(["game_id", "team_id"])["player_id"].apply(set).to_dict()
    pl_by_date = {d: g for d, g in players.groupby("game_date")}

    state: dict[int, _PlayerState] = {}

    def value(st: _PlayerState) -> float:
        raw = st.gs_ewm / st.min_ewm if st.min_ewm > 0 else repl
        n = min(st.n_games, 40)
        rating = (raw * n + repl * RATING_SHRINK) / (n + RATING_SHRINK)
        return st.exp_min * (rating - repl), rating

    team_rows, player_rows, roster_rows = [], [], []
    for date, day in tg.groupby("game_date", sort=True):
        # 1) Features for every game on this date, from state as of the day before.
        roster_by_team: dict[int, list[int]] = {}
        for pid, st in state.items():
            roster_by_team.setdefault(st.team_id, []).append(pid)
        for r in day.itertuples(index=False):
            played = played_by.get((r.game_id, r.team_id), set())
            miss_val = miss_min = avail_val = 0.0
            n_miss_starters = 0
            top_missing = 0.0
            for pid in roster_by_team.get(r.team_id, []):
                st = state[pid]
                if st.season != r.season or r.team_seq - st.last_team_seq > ROSTER_WINDOW:
                    continue
                v, _ = value(st)
                if return_roster:
                    roster_rows.append((r.game_id, r.team_id, pid, v, st.exp_min, pid in played))
                if pid in played:
                    avail_val += v
                else:
                    miss_val += max(v, 0.0)
                    miss_min += st.exp_min
                    n_miss_starters += st.exp_min >= STARTER_MINUTES
                    top_missing = max(top_missing, v)
            team_rows.append((r.game_id, r.team_id, miss_val, miss_min, avail_val, n_miss_starters, top_missing))

        # 2) Pre-game player rows, then update state with today's box scores.
        seq = dict(zip(zip(day["game_id"], day["team_id"]), day["team_seq"]))
        for p in pl_by_date.get(date, pd.DataFrame()).itertuples(index=False):
            st = state.get(p.player_id)
            fresh_season = st is None or st.season != p.season
            if st is not None:
                v, rating = value(st)
                player_rows.append((p.game_id, p.player_id, st.exp_min, rating, v, st.n_games, fresh_season))
            else:
                player_rows.append((p.game_id, p.player_id, np.nan, np.nan, np.nan, 0, True))
            mins = float(p.min)
            if st is None:
                state[p.player_id] = _PlayerState(p.team_id, p.season, seq.get((p.game_id, p.team_id), 0),
                                                  mins, p.gs, mins, 1)
                continue
            st.exp_min = a_min * mins + (1 - a_min) * st.exp_min
            st.gs_ewm = a_rat * p.gs + (1 - a_rat) * st.gs_ewm
            st.min_ewm = a_rat * mins + (1 - a_rat) * st.min_ewm
            st.n_games += 1
            st.team_id, st.season = p.team_id, p.season
            st.last_team_seq = seq.get((p.game_id, p.team_id), st.last_team_seq)

    team_av = pd.DataFrame(team_rows, columns=["game_id", "team_id", "missing_value", "missing_minutes",
                                               "available_value", "n_missing_starters", "top_missing_value"])
    player_pre = pd.DataFrame(player_rows, columns=["game_id", "player_id", "exp_min_pre", "rating_pre",
                                                    "value_pre", "games_before", "first_game_of_season"])
    extra = []
    if return_roster:
        extra.append(pd.DataFrame(roster_rows, columns=["game_id", "team_id", "player_id", "value", "exp_min", "played"]))
    if return_state:
        team_counts = tg.groupby(["team_id", "season"]).size().rename("team_games_played").reset_index()
        st_rows = [(pid, st.team_id, st.season, st.last_team_seq, st.exp_min, *value(st)) for pid, st in state.items()]
        st_df = pd.DataFrame(st_rows, columns=["player_id", "team_id", "season", "last_team_seq", "exp_min",
                                               "value", "rating"])
        extra.append(st_df.merge(team_counts, on=["team_id", "season"], how="left"))
    return (team_av, player_pre, *extra)


def current_roster(state: pd.DataFrame, season: str) -> pd.DataFrame:
    """Each team's roster for its next game, from compute_availability(..., return_state=True).
    Same rule as for past games: last game for this team, this season, within ROSTER_WINDOW."""
    s = state[state["season"] == season]
    return s[s["team_games_played"] - s["last_team_seq"] <= ROSTER_WINDOW].copy()


def add_availability_trend(team_av: pd.DataFrame, team_games: pd.DataFrame, halflife: float = 12) -> pd.DataFrame:
    """How unusual is tonight's absence load compared with the stretch the team's form was
    measured over? A star returning after 10 missed games shows as negative missing_vs_recent:
    the team should play better than its recent form says."""
    t = team_av.merge(team_games[["game_id", "team_id", "game_date"]], on=["game_id", "team_id"])
    t = t.sort_values(["team_id", "game_date", "game_id"])
    t["missing_value_recent"] = t.groupby("team_id")["missing_value"].transform(
        lambda s: s.ewm(halflife=halflife, min_periods=1).mean().shift(1))
    t["missing_vs_recent"] = t["missing_value"] - t["missing_value_recent"].fillna(0)
    return t.drop(columns="game_date")


def attach_availability(df: pd.DataFrame, team_av: pd.DataFrame) -> pd.DataFrame:
    cols = ["missing_value", "missing_minutes", "available_value", "n_missing_starters",
            "top_missing_value", "missing_value_recent", "missing_vs_recent"]
    out = df.copy()
    for side in ("home", "away"):
        f = team_av[["game_id", "team_id", *cols]].rename(columns={c: f"{side}_{c}" for c in cols})
        out = out.merge(f, left_on=["game_id", f"{side}_team_id"], right_on=["game_id", "team_id"],
                        how="left", validate="one_to_one").drop(columns="team_id")
    out["missing_value_diff"] = out["home_missing_value"] - out["away_missing_value"]
    out["missing_vs_recent_diff"] = out["home_missing_vs_recent"] - out["away_missing_vs_recent"]
    out["available_value_diff"] = out["home_available_value"] - out["away_available_value"]
    return out


def report_missing_value(roster: pd.DataFrame, report_status: pd.DataFrame, miss_rate: dict[str, float]
                         ) -> pd.DataFrame:
    """Expected missing value per team-game using only a pre-game injury report.

    roster:        from compute_availability(..., return_roster=True), with game_date, team
    report_status: one row per (game_date, team, player_id, status) from the report
    miss_rate:     P(player misses the game | status), e.g. from validate_injury_reports.py

    A player not on the report gets miss_rate["Not listed"] (default 0): some unlisted
    players still sit (coach's decisions, late scratches). The `played` column is
    ignored: this feature must only use what was known at report time.
    """
    r = roster.merge(report_status[["game_date", "team", "player_id", "status"]]
                     .drop_duplicates(["game_date", "team", "player_id"]),
                     on=["game_date", "team", "player_id"], how="left")
    r["p_miss"] = r["status"].map(miss_rate).fillna(miss_rate.get("Not listed", 0.0))
    r["exp_missing"] = r["value"].clip(lower=0) * r["p_miss"]
    return (r.groupby(["game_id", "team_id"], as_index=False)
            .agg(report_missing_value=("exp_missing", "sum")))
