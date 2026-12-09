"""Check the official injury reports against who actually played.

    python scripts/validate_injury_reports.py            # every 7th game day since 2021-22
    python scripts/validate_injury_reports.py --every 3  # denser sample (more downloads)

For a sample of game days, takes the report published around 5 PM ET (about two hours
before most tip-offs) and answers:
  1. How often does each status (Out, Doubtful, Questionable, ...) end up not playing?
     These rates turn tonight's report into expected missing value for live predictions.
  2. Of the players our box-score method marks as missing, how many were already on the
     5 PM report? That measures how much of the "missing value" signal was public
     before the game.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.data.injury_report import HEADERS, fetch_report, match_report_to_players, parse_report  # noqa: E402
from nba_model.features.availability import compute_availability, replacement_rate  # noqa: E402

FIRST_DATE = "2021-10-19"  # archive coverage starts around the 2021-22 season
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=7, help="use every Nth game day")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")

    days = sorted(games.loc[games["game_date"] >= FIRST_DATE, "game_date"].unique())[:: args.every]
    reports = []
    with httpx.Client(headers=HEADERS, timeout=30) as client:
        for i, d in enumerate(days, 1):
            res = fetch_report(pd.Timestamp(d).date(), client=client)
            if res is None:
                print(f"  no report found for {pd.Timestamp(d).date()}")
                continue
            rep = parse_report(res[0])
            rep = rep[rep["game_date"] == d]  # reports also list the next day's games
            reports.append(rep.assign(report=res[1].rsplit("/", 1)[1]))
            if i % 20 == 0:
                print(f"  {i}/{len(days)} days")
            time.sleep(0.3)
    rep = pd.concat(reports, ignore_index=True)
    rep = match_report_to_players(rep, players)
    print(f"\n{len(days)} game days, {len(rep):,} report rows, "
          f"{rep['player_id'].notna().mean():.1%} matched to a player")

    # 1) What happened to each status?
    played = players[["game_date", "team", "player_id"]].assign(played=1)
    rep = rep.merge(played, on=["game_date", "team", "player_id"], how="left")
    rep["played"] = rep["played"].fillna(0)
    m = rep[rep["player_id"].notna()]
    by_status = (m.groupby("status")["played"].agg(["size", "mean"])
                 .rename(columns={"size": "listed", "mean": "played_rate"}))
    by_status["miss_rate"] = 1 - by_status["played_rate"]
    print("\nWhat happened to listed players:")
    print(by_status.round(3).to_string())

    # 2) How much box-score "missing value" was already on the 5 PM report?
    repl = replacement_rate(players, "2017-18")
    _, _, roster = compute_availability(players, team_games, repl, return_roster=True)
    missing = roster[~roster["played"]].merge(team_games[["game_id", "team_id", "team", "game_date"]], on=["game_id", "team_id"])
    missing = missing[missing["game_date"].isin(rep["game_date"].unique())]
    listed = m[["game_date", "team", "player_id", "status"]].drop_duplicates(["game_date", "team", "player_id"])
    missing = missing.merge(listed, on=["game_date", "team", "player_id"], how="left")
    missing["status"] = missing["status"].fillna("not listed")
    cov = missing.groupby("status").agg(players=("player_id", "size"), value=("value", lambda v: v.clip(lower=0).sum()))
    cov["share_of_missing_value"] = cov["value"] / cov["value"].sum()

    # Roster players NOT on the report still sometimes sit (coach's decision, late scratch).
    # Value-weighted miss rate for them, so live features aren't biased low.
    ros = roster.merge(team_games[["game_id", "team_id", "team", "game_date"]], on=["game_id", "team_id"])
    ros = ros[ros["game_date"].isin(rep["game_date"].unique())]
    ros = ros.merge(listed[["game_date", "team", "player_id"]].assign(listed=True),
                    on=["game_date", "team", "player_id"], how="left")
    unl = ros[ros["listed"].isna()]
    v = unl["value"].clip(lower=0)
    unlisted_rate = float((v * (~unl["played"])).sum() / v.sum())
    by_status.loc["Not listed", ["listed", "played_rate", "miss_rate"]] = [len(unl), 1 - unlisted_rate, unlisted_rate]
    print(f"\nNot-listed roster players: value-weighted miss rate {unlisted_rate:.3f}")
    print("\nBox-score absences, by their 5 PM report status:")
    print(cov.sort_values("value", ascending=False).round(3).to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    by_status.to_csv(REPORTS_DIR / "injury_status_outcomes.csv")
    cov.to_csv(REPORTS_DIR / "injury_report_coverage.csv")
    rep.to_parquet(PROCESSED_DIR / "injury_reports_sample.parquet", index=False)


if __name__ == "__main__":
    main()
