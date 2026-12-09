"""Spread and totals: predict margin and total points, then price them against closing lines.

1. Regression (walk-forward by season, like Phase 2): ridge and XGBoost predict
   home margin and game total from pre-game features.
2. Market comparison: on games with free closing lines (SBR, 2017-18 to Jan 2023),
   compare model error to the closing line's error. The closing line is the
   benchmark to beat: it already contains injuries, lineups and sharp money.
3. Calibration against the line: the raw "model says 6, line says 3" gap is not a
   probability. A logistic regression, fit on earlier seasons only, maps the
   model-vs-line gap to P(home covers) and P(over). The fitted slope directly measures
   how much the model's disagreement with the market is worth.
4. ATS backtest: bet when the calibrated probability beats the -110 break-even
   (52.38%), and report record and ROI.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

MARGIN_FEATURES = [
    "elo_diff", "net_rtg_ewm_diff", "net_rtg_season_diff",
    "home_off_rtg_ewm", "home_def_rtg_ewm", "away_off_rtg_ewm", "away_def_rtg_ewm",
    "home_rest_capped", "away_rest_capped", "home_is_b2b", "away_is_b2b",
    "home_court", "no_crowd_season", "is_playoffs",
]
TOTAL_FEATURES = [
    "league_total_trailing", "league_pace_trailing", "pace_ewm_sum",
    "home_pace_ewm", "away_pace_ewm", "home_exp_eff", "away_exp_eff",
    "home_off_rtg_ewm", "home_def_rtg_ewm", "away_off_rtg_ewm", "away_def_rtg_ewm",
    "home_rest_capped", "away_rest_capped", "home_is_b2b", "away_is_b2b",
    "is_playoffs", "no_crowd_season",
]
TASKS = {"margin": MARGIN_FEATURES, "total": TOTAL_FEATURES}
# Player availability (see features/availability.py). Value of players out tonight,
# and how that compares with the stretch the team's form was measured on.
INJURY_FEATURES = {
    "margin": ["home_missing_value", "away_missing_value", "home_missing_vs_recent",
               "away_missing_vs_recent", "available_value_diff"],
    "total": ["home_missing_value", "away_missing_value", "home_missing_vs_recent",
              "away_missing_vs_recent", "home_available_value", "away_available_value"],
}

BREAK_EVEN_110 = 110 / 210  # win rate needed at -110 odds: 52.38%


def ridge_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0))


def xgb_model():
    # Shallow, slow, heavily regularized: ~1,300 games a season is not much data.
    # Chosen on 2019-20 and 2020-21 only; deeper trees (3-4) did worse there.
    return XGBRegressor(
        n_estimators=800, learning_rate=0.01, max_depth=2, min_child_weight=100,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=0, n_jobs=4,
    )


# name -> (model factory, uses injury features)
MODEL_SPECS: dict[str, tuple[Callable, bool]] = {
    "ridge": (ridge_model, False),
    "xgb": (xgb_model, False),
    "ridge_inj": (ridge_model, True),
    "xgb_inj": (xgb_model, True),
}
MODEL_FACTORIES = {name: f for name, (f, _) in MODEL_SPECS.items()}  # model names, in order
# Model used against the line. Ridge beat XGBoost on margin and total MAE in 2019-20 and
# 2020-21 (the seasons used for choices); the signal at this data size is mostly linear.
# The injury version was made primary before its results were seen: availability is the
# information the box-score-only model was missing.
PRIMARY_MODEL = "ridge_inj"


def features_for(task: str, model_name: str) -> list[str]:
    return TASKS[task] + (INJURY_FEATURES[task] if MODEL_SPECS[model_name][1] else [])


def walk_forward_regression(df: pd.DataFrame, test_seasons: list[str], train_start: str) -> pd.DataFrame:
    """Out-of-sample margin and total predictions from every model, season by season."""
    out = []
    for season in test_seasons:
        test = df[df["season"] == season].copy()
        for task in TASKS:
            # Same training and test games for every model of a task: rows with all features.
            all_feats = TASKS[task] + INJURY_FEATURES[task]
            all_feats = [f for f in all_feats if f in df.columns]
            train = df[(df["season"] >= train_start) & (df["season"] < season)].dropna(subset=all_feats + [task])
            ok = test[all_feats].notna().all(axis=1)
            for name, (factory, uses_inj) in MODEL_SPECS.items():
                feats = features_for(task, name)
                if not set(feats) <= set(df.columns):
                    continue
                model = factory().fit(train[feats], train[task])
                pred = np.full(len(test), np.nan)
                pred[ok.to_numpy()] = model.predict(test.loc[ok, feats])
                test[f"pred_{task}_{name}"] = pred
                # Residual spread from training data, used to turn a point estimate into a distribution.
                test[f"sigma_{task}_{name}"] = float(np.std(train[task] - model.predict(train[feats])))
        out.append(test)
    return pd.concat(out, ignore_index=True)


def error_table(preds: pd.DataFrame) -> pd.DataFrame:
    """MAE / RMSE per season for each model, plus the closing line where available."""
    rows = []
    for task, line_col in (("margin", "close_spread"), ("total", "close_total")):
        for season, g in list(preds.groupby("season")) + [("ALL", preds)]:
            candidates = {name: g[f"pred_{task}_{name}"] for name in MODEL_SPECS if f"pred_{task}_{name}" in g}
            if line_col in g:
                # Line as a prediction: margin = -spread (spread is from the home team's side).
                candidates["closing_line"] = -g[line_col] if task == "margin" else g[line_col]
            for name, pred in candidates.items():
                err = (g[task] - pred).dropna()
                if len(err):
                    rows.append({"task": task, "season": season, "model": name, "games": len(err),
                                 "mae": err.abs().mean(), "rmse": float(np.sqrt((err ** 2).mean()))})
    return pd.DataFrame(rows)


def head_to_head(preds: pd.DataFrame, model: str = PRIMARY_MODEL) -> pd.DataFrame:
    """Model vs. closing line on exactly the same games (only games that have a line)."""
    rows = []
    for task, line_col in (("margin", "close_spread"), ("total", "close_total")):
        g = preds.dropna(subset=[line_col, f"pred_{task}_{model}"])
        line_pred = -g[line_col] if task == "margin" else g[line_col]
        for name, p in (("closing_line", line_pred), (model, g[f"pred_{task}_{model}"])):
            err = g[task] - p
            rows.append({"task": task, "model": name, "games": len(g),
                         "mae": err.abs().mean(), "rmse": float(np.sqrt((err ** 2).mean()))})
    return pd.DataFrame(rows)


def blend_weights(preds: pd.DataFrame, model: str = PRIMARY_MODEL) -> pd.DataFrame:
    """Regress the outcome on (closing line, model). A model weight near 0 means the
    model adds nothing the line doesn't already know. In-sample, so descriptive only."""
    rows = []
    for task, line_col in (("margin", "close_spread"), ("total", "close_total")):
        g = preds.dropna(subset=[line_col, f"pred_{task}_{model}"])
        line_pred = -g[line_col] if task == "margin" else g[line_col]
        X = np.column_stack([np.ones(len(g)), line_pred, g[f"pred_{task}_{model}"]])
        coef = np.linalg.lstsq(X, g[task], rcond=None)[0]
        rows.append({"task": task, "games": len(g), "line_weight": coef[1], "model_weight": coef[2]})
    return pd.DataFrame(rows)


def add_line_edges(preds: pd.DataFrame, model: str = PRIMARY_MODEL) -> pd.DataFrame:
    """Model-vs-line gaps and bet outcomes (pushes are NaN)."""
    p = preds.copy()
    # Positive spread_edge: model likes the home team more than the line does.
    p["spread_edge"] = p[f"pred_margin_{model}"] + p["close_spread"]
    cover_margin = p["margin"] + p["close_spread"]
    p["home_covered"] = np.where(cover_margin == 0, np.nan, (cover_margin > 0).astype(float))
    p["total_edge"] = p[f"pred_total_{model}"] - p["close_total"]
    over_margin = p["total"] - p["close_total"]
    p["went_over"] = np.where(over_margin == 0, np.nan, (over_margin > 0).astype(float))
    p.loc[p["close_spread"].isna(), ["spread_edge", "home_covered"]] = np.nan
    p.loc[p["close_total"].isna(), ["total_edge", "went_over"]] = np.nan
    return p


def calibrate_against_line(p: pd.DataFrame, test_seasons: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward logistic calibration of P(home covers) and P(over) from the model-vs-line gap.

    Each test season's calibrator is fit only on earlier seasons' out-of-sample predictions.
    Returns (predictions with p_cover / p_over, fitted slopes per season).
    """
    p = p.copy()
    p["p_cover"] = np.nan
    p["p_over"] = np.nan
    fits = []
    for season in test_seasons:
        for edge, outcome, out_col in (("spread_edge", "home_covered", "p_cover"),
                                       ("total_edge", "went_over", "p_over")):
            train = p[(p["season"] < season)].dropna(subset=[edge, outcome])
            test_mask = (p["season"] == season) & p[edge].notna()
            if len(train) < 300 or not test_mask.any():
                continue
            # No intercept: assume the closing line itself is unbiased (50/50 when the model
            # agrees with it) and learn only what the model's disagreement is worth. With an
            # intercept, the calibrator learned "overs hit" from the 2019-20 bubble and bet
            # 500 overs into 2020-21 at a loss.
            lr = LogisticRegression(fit_intercept=False).fit(train[[edge]], train[outcome])
            p.loc[test_mask, out_col] = lr.predict_proba(p.loc[test_mask, [edge]])[:, 1]
            fits.append({"season": season, "market": out_col.removeprefix("p_"),
                         "train_games": len(train), "slope_per_point": lr.coef_[0][0]})
    return p, pd.DataFrame(fits)


def ats_backtest(p: pd.DataFrame, threshold: float = BREAK_EVEN_110) -> pd.DataFrame:
    """Bet one unit at -110 whenever a calibrated probability clears `threshold`."""
    bets = []
    for prob_col, outcome, market in (("p_cover", "home_covered", "spread"), ("p_over", "went_over", "total")):
        g = p.dropna(subset=[prob_col])
        side_a = g[prob_col] >= threshold          # bet home / over
        side_b = (1 - g[prob_col]) >= threshold    # bet away / under
        for mask, wins_if in ((side_a, 1.0), (side_b, 0.0)):
            b = g[mask]
            bets.append(pd.DataFrame({
                "game_id": b["game_id"], "season": b["season"], "market": market,
                "side": ("home" if market == "spread" else "over") if wins_if else
                        ("away" if market == "spread" else "under"),
                "prob": np.where(wins_if, b[prob_col], 1 - b[prob_col]),
                "result": np.where(b[outcome].isna(), np.nan, (b[outcome] == wins_if).astype(float)),
            }))
    bets = pd.concat(bets, ignore_index=True)
    bets["profit"] = np.select([bets["result"] == 1, bets["result"] == 0], [100 / 110, -1.0], 0.0)  # push = 0
    return bets


def summarize_bets(bets: pd.DataFrame) -> pd.DataFrame:
    def agg(g):
        decided = g["result"].dropna()
        return pd.Series({
            "bets": len(g), "wins": int(decided.sum()), "losses": int((decided == 0).sum()),
            "win_rate": decided.mean() if len(decided) else np.nan,
            "units": g["profit"].sum(), "roi": g["profit"].sum() / len(g) if len(g) else np.nan,
        })
    by = bets.groupby(["market", "season"]).apply(agg, include_groups=False)
    total = bets.groupby("market").apply(agg, include_groups=False).assign(season="ALL").set_index("season", append=True)
    return pd.concat([by, total]).sort_index()
