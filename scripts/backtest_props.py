"""Phase 5: minutes and player-stat models, walk-forward, plus over/under calibration.

    python scripts/backtest_props.py      (after build_dataset.py and backtest_win_prob.py)

Season roles match the game models: train from 2018-19, test 2020-21 onward.
No free historical prop lines exist, so calibration uses synthetic half-point lines
near each prediction; comparison with real prop prices starts with the live snapshots.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.features.player_features import build_player_table  # noqa: E402
from nba_model.models.props import (  # noqa: E402
    calibration, calibration_empirical, error_table, walk_forward_props,
)

TRAIN_START = "2018-19"
FIRST_TEST = "2020-21"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    pre = pd.read_parquet(PROCESSED_DIR / "player_pregame.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    table = pd.read_parquet(PROCESSED_DIR / "model_table.parquet")

    pt = build_player_table(players, pre, team_games, table)
    pt.to_parquet(PROCESSED_DIR / "player_table.parquet", index=False)
    seasons = sorted(s for s in pt["season"].unique() if s >= FIRST_TEST)
    preds = walk_forward_props(pt, seasons, TRAIN_START)
    preds.to_parquet(PROCESSED_DIR / "props_backtest.parquet", index=False)

    err = error_table(preds)
    err.to_csv(REPORTS_DIR / "phase5_props_errors.csv", index=False)
    pd.set_option("display.width", 160)
    print("Mean absolute error, all test seasons:")
    print(err[err.season == "ALL"].pivot(index="target", columns="method", values="mae").round(3).to_string())
    print("\nMean error (prediction - actual), all test seasons:")
    print(err[err.season == "ALL"].pivot(index="target", columns="method", values="bias").round(3).to_string())
    print("\nxgb MAE by season:")
    print(err[err.method == "xgb"].pivot(index="season", columns="target", values="mae").round(3).to_string())

    _, nb_summ = calibration(preds, "xgb")
    rel, summ = calibration_empirical(preds, "xgb")
    rel.to_csv(REPORTS_DIR / "phase5_props_calibration.csv", index=False)
    summ.to_csv(REPORTS_DIR / "phase5_props_calibration_summary.csv", index=False)
    print("\nOver/under at synthetic half-point lines, walk-forward. Negative binomial:")
    print(nb_summ.round(4).to_string(index=False))
    print("\nEmpirical error distribution (used live):")
    print(summ.round(4).to_string(index=False))
    print("\nReliability (points):")
    print(rel[rel.target == "pts"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
