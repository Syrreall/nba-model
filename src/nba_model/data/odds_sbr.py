"""Free historical NBA closing lines from the Sportsbook Review (SBR) odds archive.

Source: https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba/nbaoddsarchives.htm
Coverage: full seasons through 2021-22; 2022-23 stops in mid-January 2023; nothing later.
For recent seasons a paid feed (The Odds API historical endpoint) is needed.

Page format: one HTML table per season, two rows per game (visitor then home; "N"
rows at neutral sites). Columns: Date (MMDD), Rot, VH, Team, quarters, Final, Open,
Close, ML, 2H. Open/Close mix two markets: the favorite's row has the spread, the
other row has the game total. Totals are ~180-260 and spreads are under ~25, so the
larger number is always the total.
"""
from __future__ import annotations

import io
import logging
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from nba_model.config import RAW_DIR

log = logging.getLogger(__name__)

SBR_DIR = RAW_DIR / "odds" / "sbr"
SBR_URL = "https://www.sportsbookreviewsonline.com/scoresoddsarchives/nba-odds-{season}/"
SBR_SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]

# SBR team names (spaces removed) -> NBA abbreviation.
SBR_TEAMS = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA", "Chicago": "CHI",
    "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN", "Detroit": "DET", "GoldenState": "GSW",
    "Golden State": "GSW", "Houston": "HOU", "Indiana": "IND", "LAClippers": "LAC", "LALakers": "LAL",
    "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL", "Minnesota": "MIN", "NewOrleans": "NOP",
    "NewYork": "NYK", "OklahomaCity": "OKC", "OklahomaCityThunder": "OKC", "Orlando": "ORL",
    "Philadelphia": "PHI", "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC",
    "SanAntonio": "SAS", "Toronto": "TOR", "Utah": "UTA", "Washington": "WAS",
}


def fetch_season_html(season: str, refresh: bool = False) -> str:
    """Download (or read cached) the archive page for one season."""
    SBR_DIR.mkdir(parents=True, exist_ok=True)
    path = SBR_DIR / f"nba_odds_{season}.html"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                             "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"}
    resp = httpx.get(SBR_URL.format(season=season), headers=headers, timeout=30, follow_redirects=True)
    resp.raise_for_status()
    path.write_text(resp.text, encoding="utf-8")
    time.sleep(1.0)
    return resp.text


def _num(x) -> float:
    """SBR cells: numbers, 'pk'/'PK' (pick'em = 0), or junk like 'NL' (no line)."""
    s = str(x).strip().lower()
    if s in {"pk", "p"}:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_season(html: str, season: str) -> pd.DataFrame:
    """One row per game: date, both teams, closing spread/total, moneylines."""
    t = pd.read_html(io.StringIO(html))[0]
    t.columns = [str(c).strip() for c in t.iloc[0]]
    t = t.iloc[1:].reset_index(drop=True)
    t = t[t["VH"].isin(["V", "H", "N"])].reset_index(drop=True)
    if len(t) % 2:
        raise ValueError(f"{season}: odd number of team rows ({len(t)})")

    # Dates are MMDD with no year. Rows are in date order, so the year advances exactly
    # when the month number drops (Dec -> Jan). This also handles the 2019-20 season
    # running into October 2020 and 2020-21 starting in December 2020.
    year, prev_month = int(season[:4]), None
    rows = []
    for i in range(0, len(t), 2):
        a, b = t.iloc[i], t.iloc[i + 1]  # visitor (or first neutral team), then home
        team_a = SBR_TEAMS.get(str(a["Team"]).replace(" ", ""), None) or SBR_TEAMS.get(str(a["Team"]))
        team_b = SBR_TEAMS.get(str(b["Team"]).replace(" ", ""), None) or SBR_TEAMS.get(str(b["Team"]))
        if team_a is None or team_b is None:
            raise KeyError(f"{season}: unknown SBR team name {a['Team']!r} or {b['Team']!r}")

        mmdd = str(a["Date"]).strip().zfill(4)
        month, day = int(mmdd[:-2]), int(mmdd[-2:])
        if prev_month is not None and month < prev_month:
            year += 1
        prev_month = month

        rec = {"game_date": pd.Timestamp(year=year, month=month, day=day),
               "team_a": team_a, "team_b": team_b, "neutral_sbr": a["VH"] == "N"}
        for kind in ("Open", "Close"):
            va, vb = _num(a[kind]), _num(b[kind])
            if np.isnan(va) or np.isnan(vb):
                rec[f"{kind.lower()}_total"] = np.nan
                rec[f"{kind.lower()}_fav"] = None
                rec[f"{kind.lower()}_fav_points"] = np.nan
                continue
            # Larger number = total; smaller = spread, on the favorite's row.
            if va >= vb:
                rec[f"{kind.lower()}_total"], rec[f"{kind.lower()}_fav"], rec[f"{kind.lower()}_fav_points"] = va, team_b, vb
            else:
                rec[f"{kind.lower()}_total"], rec[f"{kind.lower()}_fav"], rec[f"{kind.lower()}_fav_points"] = vb, team_a, va
        rec["ml_a"], rec["ml_b"] = _num(a["ML"]), _num(b["ML"])
        rows.append(rec)

    df = pd.DataFrame(rows)
    df["season"] = season
    return df


def load_sbr(seasons: list[str] | None = None, refresh: bool = False) -> pd.DataFrame:
    seasons = seasons or SBR_SEASONS
    return pd.concat([parse_season(fetch_season_html(s, refresh), s) for s in seasons], ignore_index=True)


def match_to_games(odds: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Attach closing lines to our games, oriented to our home team.

    Matching is on date plus the unordered pair of teams, so it works for neutral
    sites where SBR's home/visitor order may differ from the NBA's.

    Output columns (home perspective, betting convention):
      close_spread  home team's spread, e.g. -5.5 = home favored by 5.5
      close_total, open_spread, open_total, ml_home, ml_away
    """
    o = odds.copy()
    o["pair"] = [frozenset(p) for p in zip(o["team_a"], o["team_b"])]
    g = games[["game_id", "game_date", "home_team", "away_team"]].copy()
    g["pair"] = [frozenset(p) for p in zip(g["home_team"], g["away_team"])]

    m = g.merge(o, on=["game_date", "pair"], how="inner")
    # A pair can meet twice on one date only in data errors; drop those.
    m = m[~m.duplicated("game_id", keep=False)]

    for kind in ("open", "close"):
        sign = np.where(m[f"{kind}_fav"] == m["home_team"], -1.0, 1.0)
        m[f"{kind}_spread"] = sign * m[f"{kind}_fav_points"]
    home_is_a = m["team_a"] == m["home_team"]
    m["ml_home"] = np.where(home_is_a, m["ml_a"], m["ml_b"])
    m["ml_away"] = np.where(home_is_a, m["ml_b"], m["ml_a"])

    # The archive has occasional typos (e.g. a total of 41). Blank out impossible values.
    for kind in ("open", "close"):
        m.loc[~m[f"{kind}_total"].between(170, 290), f"{kind}_total"] = np.nan
        m.loc[m[f"{kind}_spread"].abs() > 25, f"{kind}_spread"] = np.nan
    for col in ("ml_home", "ml_away"):
        m.loc[m[col].abs() < 100, col] = np.nan  # American odds are never between -100 and +100

    cols = ["game_id", "open_spread", "close_spread", "open_total", "close_total", "ml_home", "ml_away"]
    return m[cols].reset_index(drop=True)
