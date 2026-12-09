"""Phase 4 backtest: model win probabilities vs. closing moneylines.

    python scripts/backtest_moneyline.py    (after backtest_win_prob.py and backtest_spread_total.py)

Uses free SBR closing moneylines (through January 2023) and the out-of-sample
predictions from backtest_win_prob.py. Answers:
  1. Log loss: market no-vig probability vs. model, same games.
  2. Anchor weights: how much the model adds beyond the market (walk-forward).
  3. Betting: 1 unit at the closing moneyline when EV >= 2%, using the raw model and
     the market-anchored probability.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.models.market import (  # noqa: E402
    add_market_probs, bootstrap_anchor_ci, compare_log_loss, fit_anchor_weights, fit_line_slopes,
    moneyline_bets, walk_forward_anchor, weights_to_use,
)

MODEL_COL = "p_logreg_inj"
REPORTS_DIR = PROJECT_ROOT / "reports"


def summarize(bets: pd.DataFrame) -> pd.DataFrame:
    g = bets.groupby("season")
    s = pd.DataFrame({"bets": g.size(), "win_rate": g["won"].mean(), "units": g["profit"].sum()})
    tot = pd.DataFrame({"bets": [len(bets)], "win_rate": [bets["won"].mean()], "units": [bets["profit"].sum()]},
                       index=["ALL"])
    s = pd.concat([s, tot])
    s["roi"] = s["units"] / s["bets"]
    return s


def main() -> None:
    preds = pd.read_parquet(PROCESSED_DIR / "win_prob_backtest.parquet")
    lines = pd.read_parquet(PROCESSED_DIR / "closing_lines_sbr.parquet")
    df = add_market_probs(preds.merge(lines[["game_id", "ml_home", "ml_away"]], on="game_id"))
    print(f"{len(df):,} out-of-sample games with a closing moneyline "
          f"({df['game_date'].min().date()} to {df['game_date'].max().date()}); average vig {df['vig'].mean():.1%}")

    seasons = sorted(df["season"].unique())
    anchored, fits = walk_forward_anchor(df, MODEL_COL, seasons)
    ll = compare_log_loss(anchored, ["p_market", "p_logreg", MODEL_COL, "p_anchored"])
    print("\nLog loss, same games (lower is better):")
    print(ll.round(4).to_string(index=False))
    print("\nAnchor weights (walk-forward):")
    print(fits.round(3).to_string(index=False))

    print("\nBetting 1 unit at the closing moneyline when EV >= 2%:")
    for col in (MODEL_COL, "p_anchored"):
        bets = moneyline_bets(anchored, col)
        print(f"\n  using {col}:")
        print(summarize(bets).round(3).to_string())

    # Weights for live use: fit on every game with a moneyline.
    w_mkt, w_mod = fit_anchor_weights(df, MODEL_COL)
    REPORTS_DIR.mkdir(exist_ok=True)
    ci = bootstrap_anchor_ci(df, MODEL_COL)
    used = weights_to_use(w_mkt, w_mod, ci)
    print(f"95% intervals: market {ci['w_market_ci'][0]:.3f} to {ci['w_market_ci'][1]:.3f}, "
          f"model {ci['w_model_ci'][0]:.3f} to {ci['w_model_ci'][1]:.3f} -> live weights {used}")
    slopes = fit_line_slopes(pd.read_parquet(PROCESSED_DIR / "spread_total_backtest.parquet"))
    (REPORTS_DIR / "phase4_anchor_weights.json").write_text(json.dumps(
        {"moneyline": {"w_market": w_mkt, "w_model": w_mod, **ci, "w_market_used": used[0],
                       "w_model_used": used[1], "games": len(df), "model": MODEL_COL}, **slopes}, indent=2))
    print("Spread/total slopes (log-odds per point of model-vs-line edge):",
          {k: round(v["slope_per_point"], 4) for k, v in slopes.items()})
    ll.to_csv(REPORTS_DIR / "phase4_moneyline_log_loss.csv", index=False)
    print(f"\nLive anchor weights (all {len(df):,} games): market {w_mkt:.3f}, model {w_mod:.3f}")


if __name__ == "__main__":
    main()
