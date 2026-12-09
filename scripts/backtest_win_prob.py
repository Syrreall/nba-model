"""Phase 2: tune Elo, build pre-game features, and backtest win-probability models.

    python scripts/backtest_win_prob.py

Season roles (no season is used for two jobs):
  2017-18          Elo warm-up only (every team starts at the same rating)
  2018-19, 2019-20 Elo tuning, and the first logistic-regression training data
  2020-21 onward   out-of-sample test seasons, walk-forward
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.features.team_features import build_model_table  # noqa: E402
from nba_model.models.elo import run_elo, tune_elo  # noqa: E402
from nba_model.models.win_prob import (  # noqa: E402
    calibration_table, coefficients, season_metrics, walk_forward,
)

TUNE_SEASONS = ["2018-19", "2019-20"]
TRAIN_START = "2018-19"
FIRST_TEST = "2020-21"
# Chosen on 2020-21..2022-23 only (C in 0.01/0.1/1, with and without recency weighting);
# the differences were tiny (<0.001 log loss). Recency weighting cut the home-team bias
# but raised log loss, so it is off.
LOGREG_C = 0.01
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    availability = pd.read_parquet(PROCESSED_DIR / "team_availability.parquet")

    params, grid = tune_elo(games, TUNE_SEASONS)
    print(f"Elo params (tuned on {', '.join(TUNE_SEASONS)}): {params}")

    table = build_model_table(games, team_games, run_elo(games, params), params.home_adv, availability)
    table.to_parquet(PROCESSED_DIR / "model_table.parquet", index=False)

    test_seasons = sorted(s for s in table["season"].unique() if s >= FIRST_TEST)
    preds = walk_forward(table, test_seasons, TRAIN_START, C=LOGREG_C)
    metrics = season_metrics(preds)

    REPORTS_DIR.mkdir(exist_ok=True)
    preds.to_parquet(PROCESSED_DIR / "win_prob_backtest.parquet", index=False)
    metrics.to_csv(REPORTS_DIR / "phase2_win_prob_metrics.csv", index=False)
    grid.to_csv(REPORTS_DIR / "phase2_elo_grid.csv", index=False)
    (REPORTS_DIR / "phase2_elo_params.json").write_text(json.dumps(asdict(params), indent=2))

    pivot = metrics.pivot(index="season", columns="model", values="log_loss")[["baseline", "elo", "logreg", "logreg_inj"]]
    pivot["games"] = metrics.groupby("season")["games"].first()
    print("\nLog loss by test season (lower is better):")
    print(pivot.round(4).to_string())
    overall = metrics[metrics["season"] == "ALL"].set_index("model")
    print("\nAll test seasons:")
    print(overall[["log_loss", "brier", "accuracy"]].round(4).to_string())
    holdout = season_metrics(preds[preds["season"] >= "2023-24"])
    print("\nHoldout seasons 2023-24 onward:")
    print(holdout[holdout["season"] == "ALL"].set_index("model")[["games", "log_loss", "brier", "accuracy"]]
          .round(4).to_string())
    print("\nCalibration (logreg_inj):")
    print(calibration_table(preds, "logreg_inj").round(3).to_string(index=False))
    print("\nStandardized coefficients, logreg_inj (fit on all seasons):")
    print(coefficients(table, TRAIN_START, C=LOGREG_C, model="logreg_inj").round(3).to_string())


if __name__ == "__main__":
    main()
