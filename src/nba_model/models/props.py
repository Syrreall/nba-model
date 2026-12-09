"""Player props: minutes, points, rebounds, assists and threes.

Three predictors per stat, walk-forward by season (fit only on earlier seasons):
  baseline   the player's recent average (EWM; for minutes, expected minutes)
  xgb        XGBoost on all player and team features
  two_stage  XGBoost minutes prediction x the player's per-minute rate

Over/under probabilities: each stat is treated as a count with mean = prediction and
variance = a*mu + b*mu^2 (a negative binomial when variance > mean), with a and b fit
on earlier seasons' out-of-sample errors. P(over line) comes from that distribution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import nbinom, poisson
from xgboost import XGBRegressor

from nba_model.features.player_features import FEATURES, TARGETS

BASELINE = {"min": "exp_min_pre", "pts": "pts_ewm", "reb": "reb_ewm", "ast": "ast_ewm", "fg3m": "fg3m_ewm"}
STAT_TARGETS = [t for t in TARGETS if t != "min"]


def xgb_props():
    return XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=5, min_child_weight=50,
                        subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, tree_method="hist",
                        random_state=0, n_jobs=8)


def walk_forward_props(pt: pd.DataFrame, test_seasons: list[str], train_start: str) -> pd.DataFrame:
    """Out-of-sample predictions for every target and method."""
    pt = pt[pt["games_before"] >= 1]
    out = []
    for season in test_seasons:
        train = pt[(pt["season"] >= train_start) & (pt["season"] < season)]
        test = pt[pt["season"] == season].copy()
        if test.empty:
            continue
        for tgt in TARGETS:
            test[f"pred_{tgt}_baseline"] = test[BASELINE[tgt]]
            m = xgb_props().fit(train[FEATURES], train[tgt])
            test[f"pred_{tgt}_xgb"] = np.clip(m.predict(test[FEATURES]), 0, None)
        for tgt in STAT_TARGETS:
            test[f"pred_{tgt}_two_stage"] = test["pred_min_xgb"] * test[f"{tgt}_per_min"]
        out.append(test)
    return pd.concat(out, ignore_index=True)


def error_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tgt in TARGETS:
        for season, g in list(preds.groupby("season")) + [("ALL", preds)]:
            for method in ("baseline", "xgb", "two_stage"):
                col = f"pred_{tgt}_{method}"
                if col not in g:
                    continue
                d = g.dropna(subset=[col])
                rows.append({"target": tgt, "season": season, "method": method, "rows": len(d),
                             "mae": (d[tgt] - d[col]).abs().mean(), "bias": (d[col] - d[tgt]).mean()})
    return pd.DataFrame(rows)


# ---------- distributions and over/under probabilities ----------

def fit_variance(mu: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit var = a*mu + b*mu^2 by least squares on squared errors (a, b >= 0)."""
    mu, y = np.asarray(mu, float), np.asarray(y, float)
    ok = np.isfinite(mu) & np.isfinite(y) & (mu > 0)
    X = np.column_stack([mu[ok], mu[ok] ** 2])
    coef, *_ = np.linalg.lstsq(X, (y[ok] - mu[ok]) ** 2, rcond=None)
    return float(max(coef[0], 1e-3)), float(max(coef[1], 0.0))


def prob_over(mu, line, a: float, b: float):
    """P(X > line) for a count with mean mu and variance a*mu + b*mu^2.
    Lines are normally half-points (24.5), so there are no pushes."""
    mu = np.clip(np.asarray(mu, float), 1e-6, None)
    line = np.asarray(line, float)
    var = a * mu + b * mu ** 2
    k = np.floor(line)
    over_dispersed = var > mu * 1.0001
    r = np.where(over_dispersed, mu ** 2 / np.maximum(var - mu, 1e-9), 1.0)
    p = np.where(over_dispersed, r / (r + mu), 0.5)
    nb = 1 - nbinom.cdf(k, r, p)
    po = 1 - poisson.cdf(k, mu)
    return np.where(over_dispersed, nb, po)


def calibration(preds: pd.DataFrame, method: str = "xgb", test_seasons: list[str] | None = None,
                offsets=(-2, 0, 2)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward check of P(over) at synthetic half-point lines near the prediction.

    No free historical prop lines exist, so lines are set where a book would put them
    (prediction rounded to a half point, plus offsets). Variance parameters for season
    S come from seasons < S. Returns (binned reliability table, summary by target).
    """
    seasons = test_seasons or sorted(preds["season"].unique())[1:]
    rows = []
    for tgt in STAT_TARGETS:
        col = f"pred_{tgt}_{method}"
        for season in seasons:
            past = preds[preds["season"] < season].dropna(subset=[col])
            cur = preds[preds["season"] == season].dropna(subset=[col])
            if past.empty or cur.empty:
                continue
            a, b = fit_variance(past[col], past[tgt])
            for off in offsets:
                line = np.floor(cur[col] + off) + 0.5
                line = np.maximum(line, 0.5)
                p = prob_over(cur[col], line, a, b)
                rows.append(pd.DataFrame({"target": tgt, "season": season, "offset": off, "p_over": p,
                                          "over": (cur[tgt] > line).astype(int)}))
    r = pd.concat(rows, ignore_index=True)
    r["bin"] = pd.cut(r["p_over"], np.linspace(0, 1, 11), include_lowest=True)
    rel = (r.groupby(["target", "bin"], observed=True)
           .agg(predicted=("p_over", "mean"), actual=("over", "mean"), n=("over", "size")).reset_index())
    eps = 1e-9
    r["ll"] = -(r["over"] * np.log(r["p_over"] + eps) + (1 - r["over"]) * np.log(1 - r["p_over"] + eps))
    r["ll_half"] = np.log(2)
    summ = r.groupby("target").agg(n=("over", "size"), mean_pred=("p_over", "mean"), actual=("over", "mean"),
                                   log_loss=("ll", "mean"), log_loss_coinflip=("ll_half", "mean")).reset_index()
    return rel, summ


def final_variance_params(preds: pd.DataFrame, method: str = "xgb") -> dict:
    """Variance parameters fit on all out-of-sample predictions (for live use)."""
    return {t: dict(zip(("a", "b"), fit_variance(preds[f"pred_{t}_{method}"], preds[t]))) for t in STAT_TARGETS}


class EmpiricalResidualDist:
    """P(stat > line) from the actual errors of past predictions with a similar mean.

    Predictions are bucketed by value (quantile bins). Within a bucket, the stored
    errors (actual - predicted) give the whole outcome distribution, including skew
    and the heavy low tail from short-minute games, which a negative binomial misses.
    """

    def __init__(self, n_bins: int = 25):
        self.n_bins = n_bins

    def fit(self, mu, y) -> "EmpiricalResidualDist":
        mu, y = np.asarray(mu, float), np.asarray(y, float)
        ok = np.isfinite(mu) & np.isfinite(y)
        mu, y = mu[ok], y[ok]
        self.edges = np.unique(np.quantile(mu, np.linspace(0, 1, self.n_bins + 1)))
        idx = np.clip(np.searchsorted(self.edges, mu, side="right") - 1, 0, len(self.edges) - 2)
        self.resid = [np.sort(y[idx == i] - mu[idx == i]) for i in range(len(self.edges) - 1)]
        return self

    def prob_over(self, mu, line):
        mu, line = np.atleast_1d(np.asarray(mu, float)), np.atleast_1d(np.asarray(line, float))
        idx = np.clip(np.searchsorted(self.edges, mu, side="right") - 1, 0, len(self.resid) - 1)
        out = np.empty(len(mu))
        for i in np.unique(idx):
            m = idx == i
            r = self.resid[i]
            # P(mu + resid > line) = share of residuals above line - mu
            out[m] = 1 - np.searchsorted(r, line[m] - mu[m], side="right") / len(r)
        return out


def calibration_empirical(preds: pd.DataFrame, method: str = "xgb", test_seasons: list[str] | None = None,
                          offsets=(-2, 0, 2)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same check as calibration(), with EmpiricalResidualDist fit on earlier seasons."""
    seasons = test_seasons or sorted(preds["season"].unique())[1:]
    rows = []
    for tgt in STAT_TARGETS:
        col = f"pred_{tgt}_{method}"
        for season in seasons:
            past = preds[preds["season"] < season].dropna(subset=[col])
            cur = preds[preds["season"] == season].dropna(subset=[col])
            if past.empty or cur.empty:
                continue
            dist = EmpiricalResidualDist().fit(past[col], past[tgt])
            for off in offsets:
                line = np.maximum(np.floor(cur[col] + off) + 0.5, 0.5)
                rows.append(pd.DataFrame({"target": tgt, "season": season, "offset": off,
                                          "p_over": dist.prob_over(cur[col], line),
                                          "over": (cur[tgt] > line).astype(int)}))
    r = pd.concat(rows, ignore_index=True)
    r["p_over"] = r["p_over"].clip(0.001, 0.999)
    r["bin"] = pd.cut(r["p_over"], np.linspace(0, 1, 11), include_lowest=True)
    rel = (r.groupby(["target", "bin"], observed=True)
           .agg(predicted=("p_over", "mean"), actual=("over", "mean"), n=("over", "size")).reset_index())
    r["ll"] = -(r["over"] * np.log(r["p_over"]) + (1 - r["over"]) * np.log(1 - r["p_over"]))
    summ = r.groupby("target").agg(n=("over", "size"), mean_pred=("p_over", "mean"), actual=("over", "mean"),
                                   log_loss=("ll", "mean")).reset_index()
    return rel, summ
