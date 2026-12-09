"""Win probability: logistic regression on pre-game features, with a walk-forward backtest.

Walk-forward means: to predict season S, fit only on seasons before S. That mirrors
how the model would have been used live, so the scores are honest out-of-sample
numbers. Three predictors are compared on the same games:

  baseline  home win rate from the training seasons (neutral sites get 50%)
  elo       Elo's own probability (no fitting on the test season)
  logreg      logistic regression on Elo + team form + rest + context
  logreg_inj  the same plus player availability (missing value from absences)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "elo_logit",            # Elo's implied log-odds (includes home court)
    "net_rtg_ewm_diff",     # recent form, points per 100 possessions
    "net_rtg_season_diff",  # season-to-date form, shrunk early in the season
    "rest_diff_capped",
    "home_is_b2b",
    "away_is_b2b",
    "home_court",           # 0 at neutral sites
    "no_crowd_season",
    "is_playoffs",
]
INJURY_FEATURES = [
    "missing_value_diff",      # home minus away value of players out tonight
    "missing_vs_recent_diff",  # tonight's absences vs. the stretch team form was measured on
]
FEATURE_SETS = {"logreg": FEATURES, "logreg_inj": FEATURES + INJURY_FEATURES}
TARGET = "home_win"
MODELS = ["baseline", "elo", "logreg", "logreg_inj"]


def make_model(C: float = 1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))


def walk_forward(df: pd.DataFrame, test_seasons: list[str], train_start: str, C: float = 1.0) -> pd.DataFrame:
    """Out-of-sample predictions for every game in `test_seasons`."""
    sets = {name: f for name, f in FEATURE_SETS.items() if set(f) <= set(df.columns)}
    needed = sorted({c for f in sets.values() for c in f})
    out = []
    for season in test_seasons:
        # Every model is scored on the same games: those with all features present.
        train = df[(df["season"] >= train_start) & (df["season"] < season)].dropna(subset=needed)
        test = df[df["season"] == season].dropna(subset=needed).copy()
        if test.empty:
            continue
        home_rate = train.loc[train["home_court"] == 1, TARGET].mean()
        test["p_baseline"] = np.where(test["home_court"] == 1, home_rate, 0.5)
        test["p_elo"] = test["elo_prob"]
        for name, feats in sets.items():
            model = make_model(C).fit(train[feats], train[TARGET])
            test[f"p_{name}"] = model.predict_proba(test[feats])[:, 1]
        test["n_train"] = len(train)
        out.append(test)
    return pd.concat(out, ignore_index=True)


def score(y: pd.Series, p: pd.Series) -> dict:
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "accuracy": float(((p > 0.5).astype(int) == y).mean()),
    }


def season_metrics(preds: pd.DataFrame) -> pd.DataFrame:
    """Log loss / Brier / accuracy per test season and overall, for each model."""
    rows = []
    groups = [(s, g) for s, g in preds.groupby("season")] + [("ALL", preds)]
    for season, g in groups:
        for m in [m for m in MODELS if f"p_{m}" in g]:
            rows.append({"season": season, "model": m, "games": len(g), **score(g[TARGET], g[f"p_{m}"])})
    return pd.DataFrame(rows)


def calibration_table(preds: pd.DataFrame, model: str = "logreg", bins: int = 10) -> pd.DataFrame:
    """Predicted vs. actual home win rate in probability bins."""
    p = preds[f"p_{model}"]
    edges = np.linspace(0, 1, bins + 1)
    b = pd.cut(p, edges, include_lowest=True)
    return (preds.assign(bin=b).groupby("bin", observed=True)
            .agg(predicted=(f"p_{model}", "mean"), actual=(TARGET, "mean"), games=(TARGET, "size"))
            .reset_index())


def coefficients(df: pd.DataFrame, train_start: str, C: float = 1.0, model: str = "logreg") -> pd.Series:
    """Standardized coefficients of a model fit on all seasons from train_start (for inspection)."""
    feats = FEATURE_SETS[model]
    train = df[df["season"] >= train_start].dropna(subset=feats)
    fitted = make_model(C).fit(train[feats], train[TARGET])
    coefs = fitted.named_steps["logisticregression"].coef_[0]
    return pd.Series(coefs, index=feats).sort_values(key=np.abs, ascending=False)
