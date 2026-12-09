"""Phase 3: margin and total models, compared and calibrated against free closing lines.

    python scripts/backtest_spread_total.py      (run backtest_win_prob.py first)

Season roles:
  2018-19          first training season
  2019-20 onward   out-of-sample regression predictions (walk-forward)
  2020-21 to Jan 2023  line-calibrated probabilities and ATS backtest; each season's
                   calibrator is fit on earlier seasons' out-of-sample predictions.
                   Free closing lines end in January 2023.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.data.odds_sbr import load_sbr, match_to_games  # noqa: E402
from nba_model.models.spread_total import (  # noqa: E402
    BREAK_EVEN_110, add_line_edges, ats_backtest, blend_weights, calibrate_against_line,
    error_table, head_to_head, summarize_bets, walk_forward_regression,
)

TRAIN_START = "2018-19"
FIRST_TEST = "2019-20"
FIRST_BET_SEASON = "2020-21"
REPORTS_DIR = PROJECT_ROOT / "reports"


def main() -> None:
    table = pd.read_parquet(PROCESSED_DIR / "model_table.parquet")
    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")

    lines = match_to_games(load_sbr(), games)
    lines.to_parquet(PROCESSED_DIR / "closing_lines_sbr.parquet", index=False)
    table = table.merge(lines, on="game_id", how="left")
    print(f"Closing lines matched: {lines['close_spread'].notna().sum():,} spreads, "
          f"{lines['close_total'].notna().sum():,} totals")

    test_seasons = sorted(s for s in table["season"].unique() if s >= FIRST_TEST)
    preds = walk_forward_regression(table, test_seasons, TRAIN_START)

    errors = error_table(preds)
    h2h = pd.concat([head_to_head(preds, "ridge"), head_to_head(preds, "ridge_inj")]).drop_duplicates(["task", "model"])
    blend = pd.concat([blend_weights(preds, m).assign(model=m) for m in ("ridge", "ridge_inj")])

    edges = add_line_edges(preds)
    bet_seasons = sorted(s for s in edges.dropna(subset=["close_spread"])["season"].unique() if s >= FIRST_BET_SEASON)
    calibrated, fits = calibrate_against_line(edges, bet_seasons)
    bets = ats_backtest(calibrated)
    bet_summary = summarize_bets(bets)

    REPORTS_DIR.mkdir(exist_ok=True)
    calibrated.to_parquet(PROCESSED_DIR / "spread_total_backtest.parquet", index=False)
    errors.to_csv(REPORTS_DIR / "phase3_errors.csv", index=False)
    h2h.to_csv(REPORTS_DIR / "phase3_vs_closing_line.csv", index=False)
    fits.to_csv(REPORTS_DIR / "phase3_line_calibration.csv", index=False)
    bet_summary.to_csv(REPORTS_DIR / "phase3_ats_backtest.csv")

    pd.set_option("display.width", 140)
    for task in ("margin", "total"):
        e = errors[errors.task == task].pivot(index="season", columns="model", values="mae")
        print(f"\n{task.upper()} mean absolute error (points):")
        print(e.round(2).to_string())
    print("\nSame games, model vs. closing line:")
    print(h2h.round(3).to_string(index=False))
    print("\nBlend weights (outcome ~ line + model):")
    print(blend.round(3).to_string(index=False))
    print("\nLine calibration fits (slope = change in log-odds per point of disagreement):")
    print(fits.round(4).to_string(index=False))
    print(f"\nATS backtest, bet when calibrated probability >= {BREAK_EVEN_110:.2%} at -110:")
    print(bet_summary.round(3).to_string())


if __name__ == "__main__":
    main()
