"""Model vs. market on moneylines, and how much weight the model deserves.

The market's no-vig closing probability is the benchmark. A model is worth betting
only if it adds information the market doesn't have. We measure that by fitting

    logit(P(home wins)) = w_market * logit(p_market) + w_model * logit(p_model)

on earlier seasons (no intercept: home-court and other common effects are already in
both inputs). w_model near 0 means "follow the market"; the anchored probability is
then close to the market and +EV flags become rare, which is what should happen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from nba_model.odds.pricing import (
    american_to_decimal, expected_value, implied_prob, logit, market_anchored_prob, no_vig_two_way,
)


def add_market_probs(df: pd.DataFrame) -> pd.DataFrame:
    """Adds p_market (no-vig home win prob) from ml_home / ml_away American odds."""
    out = df.dropna(subset=["ml_home", "ml_away"]).copy()
    out["p_market"], _ = no_vig_two_way(out["ml_home"], out["ml_away"])
    out["vig"] = implied_prob(out["ml_home"]) + implied_prob(out["ml_away"]) - 1
    return out


def fit_anchor_weights(df: pd.DataFrame, model_col: str) -> tuple[float, float]:
    X = np.column_stack([logit(df["p_market"]), logit(df[model_col])])
    lr = LogisticRegression(fit_intercept=False, C=1e6).fit(X, df["home_win"])
    return float(lr.coef_[0][0]), float(lr.coef_[0][1])


def walk_forward_anchor(df: pd.DataFrame, model_col: str, test_seasons: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Out-of-sample anchored probabilities; weights for season S fit on seasons < S."""
    df = df.copy()
    df["p_anchored"] = np.nan
    fits = []
    for season in test_seasons:
        train = df[df["season"] < season]
        mask = df["season"] == season
        if len(train) < 500 or not mask.any():
            continue
        w_mkt, w_mod = fit_anchor_weights(train, model_col)
        df.loc[mask, "p_anchored"] = market_anchored_prob(df.loc[mask, "p_market"], df.loc[mask, model_col], w_mkt, w_mod)
        fits.append({"season": season, "train_games": len(train), "w_market": w_mkt, "w_model": w_mod})
    return df, pd.DataFrame(fits)


def moneyline_bets(df: pd.DataFrame, prob_col: str, min_ev: float = 0.02) -> pd.DataFrame:
    """Bet 1 unit on whichever side has EV >= min_ev at the closing moneyline."""
    d = df.dropna(subset=[prob_col]).copy()
    ev_home = expected_value(d[prob_col], d["ml_home"])
    ev_away = expected_value(1 - d[prob_col], d["ml_away"])
    rows = []
    for side, ev, price, won in (("home", ev_home, d["ml_home"], d["home_win"] == 1),
                                 ("away", ev_away, d["ml_away"], d["home_win"] == 0)):
        m = ev >= min_ev
        dec = american_to_decimal(price)
        rows.append(pd.DataFrame({"game_id": d.loc[m, "game_id"], "season": d.loc[m, "season"], "side": side,
                                  "price": price[m], "ev": ev[m], "won": won[m].astype(int),
                                  "profit": np.where(won[m], dec[m] - 1, -1.0)}))
    return pd.concat(rows, ignore_index=True)


def compare_log_loss(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for season, g in list(df.groupby("season")) + [("ALL", df)]:
        row = {"season": season, "games": len(g)}
        for c in cols:
            gg = g.dropna(subset=[c])
            row[c] = log_loss(gg["home_win"], gg[c], labels=[0, 1]) if len(gg) == len(g) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fit_line_slopes(spread_total_bt: pd.DataFrame) -> dict:
    """Spread/total anchoring: P(side) = sigmoid(logit(market fair) + slope * edge), with
    edge = model minus line in points. Fit (no intercept) on all games with a closing line."""
    out = {}
    for edge, outcome, name in (("spread_edge", "home_covered", "spread"), ("total_edge", "went_over", "total")):
        d = spread_total_bt.dropna(subset=[edge, outcome])
        lr = LogisticRegression(fit_intercept=False, C=1e6).fit(d[[edge]], d[outcome])
        out[name] = {"slope_per_point": float(lr.coef_[0][0]), "games": len(d)}
    return out


def bootstrap_anchor_ci(df: pd.DataFrame, model_col: str, n: int = 300, seed: int = 0) -> dict:
    """95% bootstrap intervals for (w_market, w_model)."""
    rng = np.random.default_rng(seed)
    ws = np.array([fit_anchor_weights(df.sample(len(df), replace=True, random_state=int(rng.integers(1e9))), model_col)
                   for _ in range(n)])
    lo, hi = np.percentile(ws, [2.5, 97.5], axis=0)
    return {"w_market_ci": [float(lo[0]), float(hi[0])], "w_model_ci": [float(lo[1]), float(hi[1])]}


def weights_to_use(w_market: float, w_model: float, ci: dict) -> tuple[float, float]:
    """Use the neutral values (market 1, model 0) unless the data rule them out."""
    lo_m, hi_m = ci["w_market_ci"]
    lo_d, hi_d = ci["w_model_ci"]
    wm = 1.0 if lo_m <= 1.0 <= hi_m else w_market
    wd = 0.0 if lo_d <= 0.0 <= hi_d else max(w_model, 0.0)  # never fade the model
    return wm, wd
