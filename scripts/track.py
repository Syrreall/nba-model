"""Grade logged bets and predictions; report ROI, closing-line value and calibration.

    python scripts/track.py              # refresh box scores, grade, print report, save charts
    python scripts/track.py --skip-update

Reads data/tracking/bets.csv and predictions.csv (written by daily_ev.py,
daily_props.py and log_bet.py). Writes data/tracking/bets_graded.csv,
data/tracking/predictions_graded.csv and charts in reports/tracking/.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from nba_model.config import PROCESSED_DIR  # noqa: E402
from nba_model.tracking.log import (  # noqa: E402
    TRACK_DIR, add_clv, calibration_table, closing_rows, grade, model_vs_market, profit, read_bets,
    read_predictions, summarize,
)

FIG_DIR = ROOT / "reports" / "tracking"


def plot_units(bets: pd.DataFrame, path: Path) -> None:
    b = bets[bets["result"].isin(["win", "loss", "push"])].sort_values(["game_date", "logged_at"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for source, g in b.groupby("source"):
        ax.plot(range(1, len(g) + 1), g["profit"].cumsum().values, marker=".", label=f"{source} ({len(g)} bets)")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("bet number"); ax.set_ylabel("units won"); ax.set_title("Cumulative profit"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_calibration(preds: pd.DataFrame, path: Path) -> None:
    d = preds[preds["result"].isin(["win", "loss"])].copy()
    d["won"] = (d["result"] == "win").astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, kind in zip(axes, ("game", "prop")):
        g = d[d["kind"] == kind]
        ax.plot([0, 1], [0, 1], color="gray", ls="--")
        for col, label in (("fair_p", "market (no-vig)"), ("model_p", "model")):
            c = calibration_table(g, col)
            ax.plot(c["predicted"], c["actual"], marker="o", label=label)
        ax.set_title(f"{kind} lines ({len(g)})"); ax.set_xlabel("predicted probability")
    axes[0].set_ylabel("actual win rate"); axes[0].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-update", action="store_true", help="don't refresh box scores first")
    args = ap.parse_args()
    if not args.skip_update:
        print("Updating box scores...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "build_dataset.py")], check=True,
                       stdout=subprocess.DEVNULL)

    games = pd.read_parquet(PROCESSED_DIR / "games.parquet")
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    pred_log = read_predictions()
    bets = read_bets()
    pd.set_option("display.width", 200)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if bets.empty:
        print("No bets logged yet.")
    else:
        bets["stake"] = pd.to_numeric(bets["stake"], errors="coerce").fillna(1.0)
        bets = grade(bets, games, players)
        bets["profit"] = profit(bets["result"], bets["price"], bets["stake"])
        bets = add_clv(bets, pred_log)
        bets.to_csv(TRACK_DIR / "bets_graded.csv", index=False)
        print(f"\nBets: {len(bets)} logged, {(bets.result == 'pending').sum()} pending")
        overall = summarize(bets)
        if not overall.empty:
            print(overall.round(3).to_string())
            print("\nBy source and market:")
            print(summarize(bets, ["source", "market"]).round(3).to_string())
            plot_units(bets, FIG_DIR / "cumulative_units.png")
        clv = bets["clv_ev"].dropna()
        if len(clv):
            print(f"\nClosing-line value: {len(clv)} bets with a later price; average {clv.mean():+.1%}, "
                  f"{(clv > 0).mean():.0%} beat the close")

    if pred_log.empty:
        print("\nNo predictions logged yet.")
        return
    close = grade(closing_rows(pred_log), games, players)
    close.to_csv(TRACK_DIR / "predictions_graded.csv", index=False)
    done = close[close["result"].isin(["win", "loss"])]
    print(f"\nPredictions: {pred_log['logged_at'].nunique()} odds snapshots logged; {len(close)} lines, "
          f"{len(done)} graded")
    if len(done):
        mvm = model_vs_market(close)
        print("Log loss at the last logged price (lower is better; a model edge shows as model < market):")
        print(mvm.round(4).to_string(index=False))
        plot_calibration(close, FIG_DIR / "calibration.png")
        print(f"\nCharts saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
