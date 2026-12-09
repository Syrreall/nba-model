"""Does injury information still help when we only use what was public at 5 PM ET?

    python scripts/validate_injury_reports.py --every 1   # downloads every report (once)
    python scripts/backtest_injury_report.py

The box-score availability features (Phase 2/3) are partly hindsight: about 22% of the
missing value they count was not on the 5 PM report (coach's decisions, late rest,
late scratches). Here models are *trained* on box-score features as before, then
*scored* with the same features rebuilt from the 5 PM report alone:

    report_missing_value = sum over roster players of value * P(miss | report status)

That is exactly how the model would run live. Seasons 2021-22 onward (report archive).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402

from nba_model.config import PROCESSED_DIR, PROJECT_ROOT  # noqa: E402
from nba_model.features.availability import (  # noqa: E402
    compute_availability, replacement_rate, report_missing_value,
)
from nba_model.models.spread_total import features_for, ridge_model  # noqa: E402
from nba_model.models.win_prob import FEATURE_SETS, make_model  # noqa: E402

REPORTS_DIR = PROJECT_ROOT / "reports"
TRAIN_START = "2018-19"
LOGREG_C = 0.01
FIRST_TEST = "2021-22"


def report_features(table: pd.DataFrame) -> pd.DataFrame:
    """Swap the box-score availability features for 5 PM-report versions."""
    players = pd.read_parquet(PROCESSED_DIR / "player_games.parquet")
    team_games = pd.read_parquet(PROCESSED_DIR / "team_games.parquet")
    av = pd.read_parquet(PROCESSED_DIR / "team_availability.parquet")
    rep = pd.read_parquet(PROCESSED_DIR / "injury_reports_sample.parquet")
    rates = pd.read_csv(REPORTS_DIR / "injury_status_outcomes.csv", index_col="status")["miss_rate"].to_dict()

    _, _, roster = compute_availability(players, team_games, replacement_rate(players, "2017-18"), return_roster=True)
    roster = roster.merge(team_games[["game_id", "team_id", "team", "game_date"]], on=["game_id", "team_id"])
    covered_dates = set(rep["game_date"].unique())
    roster = roster[roster["game_date"].isin(covered_dates)]
    rmv = report_missing_value(roster, rep.dropna(subset=["player_id"]), rates)
    rmv = rmv.merge(av[["game_id", "team_id", "missing_value_recent"]], on=["game_id", "team_id"])
    rmv["report_missing_vs_recent"] = rmv["report_missing_value"] - rmv["missing_value_recent"].fillna(0)

    out = table[table["game_date"].isin(covered_dates)].copy()
    for side in ("home", "away"):
        f = rmv.rename(columns={"report_missing_value": f"{side}_missing_value",
                                "report_missing_vs_recent": f"{side}_missing_vs_recent"})
        out = out.drop(columns=[f"{side}_missing_value", f"{side}_missing_vs_recent"]).merge(
            f[["game_id", "team_id", f"{side}_missing_value", f"{side}_missing_vs_recent"]],
            left_on=["game_id", f"{side}_team_id"], right_on=["game_id", "team_id"], how="left"
        ).drop(columns="team_id")
        out[[f"{side}_missing_value", f"{side}_missing_vs_recent"]] = out[
            [f"{side}_missing_value", f"{side}_missing_vs_recent"]].fillna(0)
    out["missing_value_diff"] = out["home_missing_value"] - out["away_missing_value"]
    out["missing_vs_recent_diff"] = out["home_missing_vs_recent"] - out["away_missing_vs_recent"]
    return out


def main() -> None:
    table = pd.read_parquet(PROCESSED_DIR / "model_table.parquet")
    lines = pd.read_parquet(PROCESSED_DIR / "closing_lines_sbr.parquet")
    rep_table = report_features(table)
    print(f"Games with a 5 PM report: {len(rep_table):,} "
          f"({rep_table['game_date'].min().date()} to {rep_table['game_date'].max().date()})")
    corr = rep_table[["game_id", "missing_value_diff"]].merge(
        table[["game_id", "missing_value_diff"]], on="game_id", suffixes=("_report", "_box"))
    print(f"Correlation of report-based vs box-score missing_value_diff: "
          f"{corr['missing_value_diff_report'].corr(corr['missing_value_diff_box']):.3f}")

    # Win probability: same training, three ways to score the test games.
    rows, margin_rows = [], []
    seasons = sorted(s for s in rep_table["season"].unique() if s >= FIRST_TEST)
    for season in seasons:
        train = table[(table["season"] >= TRAIN_START) & (table["season"] < season)]
        test_box = table[table["game_id"].isin(rep_table.loc[rep_table["season"] == season, "game_id"])]
        test_rep = rep_table[rep_table["season"] == season].set_index("game_id").loc[test_box["game_id"]].reset_index()
        feats, feats_inj = FEATURE_SETS["logreg"], FEATURE_SETS["logreg_inj"]
        tr = train.dropna(subset=feats_inj)
        m0 = make_model(LOGREG_C).fit(tr[feats], tr["home_win"])
        m1 = make_model(LOGREG_C).fit(tr[feats_inj], tr["home_win"])
        ok = test_box[feats_inj].notna().all(axis=1).to_numpy() & test_rep[feats_inj].notna().all(axis=1).to_numpy()
        tb, trp = test_box[ok], test_rep[ok]
        y = tb["home_win"].to_numpy()
        rows.append({"season": season, "games": len(tb),
                     "no_injury_info": log_loss(y, m0.predict_proba(tb[feats])[:, 1], labels=[0, 1]),
                     "report_5pm": log_loss(y, m1.predict_proba(trp[feats_inj])[:, 1], labels=[0, 1]),
                     "box_score_hindsight": log_loss(y, m1.predict_proba(tb[feats_inj])[:, 1], labels=[0, 1])})

        # Margin vs. closing line (where free lines exist).
        mf0, mf1 = features_for("margin", "ridge"), features_for("margin", "ridge_inj")
        trm = train.dropna(subset=mf1 + ["margin"])
        r0 = ridge_model().fit(trm[mf0], trm["margin"])
        r1 = ridge_model().fit(trm[mf1], trm["margin"])
        g = trp.merge(lines[["game_id", "close_spread"]], on="game_id").dropna(subset=["close_spread"])
        if len(g):
            gb = tb.set_index("game_id").loc[g["game_id"]].reset_index()
            margin_rows.append(pd.DataFrame({
                "season": season, "margin": g["margin"].to_numpy(), "line": -g["close_spread"].to_numpy(),
                "no_injury_info": r0.predict(gb[mf0]), "report_5pm": r1.predict(g[mf1]),
                "box_score_hindsight": r1.predict(gb[mf1]),
            }))

    wp = pd.DataFrame(rows)
    total = (wp[["no_injury_info", "report_5pm", "box_score_hindsight"]].mul(wp["games"], axis=0).sum()
             / wp["games"].sum())
    wp = pd.concat([wp, pd.DataFrame([{"season": "ALL", "games": wp["games"].sum(), **total.to_dict()}])])
    print("\nWin probability log loss (lower is better), same games:")
    print(wp.round(4).to_string(index=False))

    if margin_rows:
        mr = pd.concat(margin_rows, ignore_index=True)
        print(f"\nMargin vs. closing line, {len(mr):,} games with a free closing line (mean absolute error):")
        mae = {c: (mr["margin"] - mr[c]).abs().mean() for c in ["line", "no_injury_info", "report_5pm", "box_score_hindsight"]}
        print(pd.Series(mae).round(3).to_string())
        X = np.column_stack([np.ones(len(mr)), mr["line"], mr["report_5pm"]])
        coef = np.linalg.lstsq(X, mr["margin"], rcond=None)[0]
        print(f"Blend weights, outcome ~ line + report model: line {coef[1]:.3f}, model {coef[2]:.3f}")

    REPORTS_DIR.mkdir(exist_ok=True)
    wp.to_csv(REPORTS_DIR / "injury_report_backtest.csv", index=False)


if __name__ == "__main__":
    main()
