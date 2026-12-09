"""Odds math: American odds, implied probability, removing the vig, expected value.

A sportsbook's two prices on a game imply probabilities that add up to more than 1
(e.g. -110/-110 -> 52.4% + 52.4% = 104.8%). The extra is the bookmaker's margin
(vig). Removing it proportionally gives the market's "fair" probability.

Expected value of a 1-unit bet at decimal odds d with win probability p:
    EV = p * (d - 1) - (1 - p) = p * d - 1
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def american_to_decimal(odds):
    odds = np.asarray(odds, dtype=float)
    return np.where(odds > 0, 1 + odds / 100, 1 + 100 / np.abs(odds))


def decimal_to_american(dec):
    dec = np.asarray(dec, dtype=float)
    return np.where(dec >= 2, (dec - 1) * 100, -100 / (dec - 1))


def implied_prob(american):
    """Break-even win probability of a price, vig included."""
    return 1 / american_to_decimal(american)


def no_vig_two_way(price_a, price_b) -> tuple[np.ndarray, np.ndarray]:
    """Fair probabilities for a two-outcome market, margin removed proportionally."""
    pa, pb = implied_prob(price_a), implied_prob(price_b)
    total = pa + pb
    return pa / total, pb / total


def expected_value(p, american):
    """EV per unit staked."""
    return np.asarray(p, dtype=float) * american_to_decimal(american) - 1


def kelly_fraction(p, american, fraction: float = 0.25):
    """Fractional Kelly stake as a share of bankroll (0 when EV <= 0).
    Quarter Kelly by default: full Kelly is far too aggressive given model error."""
    b = american_to_decimal(american) - 1
    p = np.asarray(p, dtype=float)
    k = (b * p - (1 - p)) / b
    return np.clip(k, 0, None) * fraction


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def market_anchored_prob(p_market, p_model, w_market: float, w_model: float):
    """Combine market and model on the log-odds scale:
        logit(p) = w_market * logit(p_market) + w_model * logit(p_model)
    The weights are fit on history (see backtest_moneyline.py). If the model adds
    nothing beyond the market, w_model is ~0 and p stays at the market price."""
    return sigmoid(w_market * logit(p_market) + w_model * logit(p_model))


def consensus_fair(df: pd.DataFrame, group_cols: list[str], prob_col: str = "fair_prob") -> pd.Series:
    """Median no-vig probability across books for each outcome."""
    return df.groupby(group_cols)[prob_col].transform("median")
