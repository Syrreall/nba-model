"""Slip builder: today's bets ranked by value, stake sizing, and a parlay checker.

Every line from the latest daily tables (game markets and props) becomes one row
with a readable label ("ORL -8.5", "Goga Bitadze Under 7.5 pts"), the best price,
the market's fair probability and the model's. A bet's EV uses the same probability
that drives the flags: the market-anchored probability for game markets and the
consensus fair price for props.

Parlays: the true probability of a parlay is the product of its legs' probabilities
only when the legs are independent. Legs from the same game usually aren't (a team
covering and its star going over, for example), so same-game parlays are flagged:
their computed value is not reliable.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from nba_model.odds.pricing import american_to_decimal, decimal_to_american, expected_value, kelly_fraction

STAT_NAMES = {"pts": "pts", "reb": "reb", "ast": "ast", "fg3m": "threes"}
MAX_STAKE = 0.02   # never suggest more than 2% of bankroll on one slip
# Typical bookmaker margin per two-way line: -110/-110 on game lines (4.5%), about
# -115/-115 on player props (7%). Used to estimate what one book would pay for a parlay.
TYPICAL_MARGIN = {"game": 0.045, "prop": 0.07}
EDGE_EV, EDGE_BOOKS = 0.02, 3


def _tokens(s: str) -> list[str]:
    s = str(s).lower().replace("@", " @ ")
    s = re.sub(r"\b(moneyline)\b", "ml", s)
    s = re.sub(r"\b(points?)\b", "pts", s)
    s = re.sub(r"\b(rebounds?)\b", "reb", s)
    s = re.sub(r"\b(assists?)\b", "ast", s)
    s = re.sub(r"\b(3pm|3s|threes?|fg3m)\b", "threes", s)
    s = re.sub(r"\bo(\d)", r"over \1", s)
    s = re.sub(r"\bu(\d)", r"under \1", s)
    return [t for t in re.split(r"[^a-z0-9.+\-]+", s) if t and t != "@"]


def board(ev_table: pd.DataFrame | None, props_table: pd.DataFrame | None) -> pd.DataFrame:
    """One row per bettable line, with label, best price, probabilities and EV."""
    rows = []
    tips = {}
    if ev_table is not None and len(ev_table):
        t = ev_table
        tips = dict(zip(t["event_id"].astype(str), t["tip_et"]))
        for r in t.itertuples(index=False):
            if r.market == "h2h":
                label = f"{r.side} ML"
            elif r.market == "spreads":
                label = f"{r.side} {r.line:+g}"
            else:
                label = f"{r.matchup.replace(' ', '')} {r.side} {r.line:g}"
            rows.append({"label": label, "matchup": r.matchup, "tip": r.tip_et, "kind": "game",
                         "market": r.market, "player": "", "side": r.side, "line": r.line,
                         "price": r.best_price, "book": r.best_book, "n_books": r.n_books,
                         "p_fair": r.fair_consensus, "p_model": r.model_p, "p_bet": r.anchored_p,
                         "flag": r.flag if isinstance(r.flag, str) else ""})
    if props_table is not None and len(props_table):
        for r in props_table.itertuples(index=False):
            for side in ("over", "under"):
                fair = r.fair_over if side == "over" else 1 - r.fair_over
                model = r.model_over if side == "over" else (1 - r.model_over if pd.notna(r.model_over) else np.nan)
                flag = r.flag if isinstance(r.flag, str) else ""
                rows.append({
                    "label": f"{r.player} {side.title()} {r.line:g} {STAT_NAMES.get(r.stat, r.stat)}",
                    "matchup": r.matchup, "tip": tips.get(str(r.event_id), pd.NaT), "kind": "prop",
                    "market": r.stat, "player": r.player, "side": side, "line": r.line,
                    "price": getattr(r, f"best_{side}"), "book": getattr(r, f"book_{side}"), "n_books": r.n_books,
                    "p_fair": fair, "p_model": model, "p_bet": fair,
                    "flag": "+EV" if flag == f"+EV {side}" else ""})
    b = pd.DataFrame(rows)
    if b.empty:
        return b
    b["tip"] = pd.to_datetime(b["tip"], utc=True)
    b["ev"] = expected_value(b["p_bet"], b["price"])
    b["label_tokens"] = [" ".join(_tokens(l)) for l in b["label"]]
    b["search"] = [" ".join(_tokens(f"{l} {m}")) for l, m in zip(b["label"], b["matchup"])]
    return b.reset_index(drop=True)


def stake(p, price, bankroll: float):
    """Quarter-Kelly stake, capped at MAX_STAKE of bankroll."""
    return bankroll * np.minimum(kelly_fraction(p, price), MAX_STAKE)


def best_bets(b: pd.DataFrame, bankroll: float, min_ev: float = 0.02, min_books: int = 3,
              now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Flag-quality bets on games that haven't started, best first. One bet per
    player/market and side of a game (no betting both sides or two lines of one prop)."""
    now = now or pd.Timestamp.now(tz="UTC")
    d = b[(b["ev"] >= min_ev) & (b["n_books"] >= min_books) & ~(b["tip"] <= now)]
    d = d.sort_values("ev", ascending=False)
    d = d.drop_duplicates(["matchup", "market", "player"])
    return d.assign(stake=stake(d["p_bet"], d["price"], bankroll)).reset_index(drop=True)


def find_leg(b: pd.DataFrame, text: str) -> pd.Series:
    """Match free text ('ORL ML', 'bitadze u7.5 pts', 'CHI@ORL over 221.5') to one line."""
    want = _tokens(text)
    # Prefer matching the bet's own label ("ORL ML" must not match "CHI ML" in CHI @ ORL);
    # fall back to label + matchup so "CHI@ORL over 221.5" or "ORL bane over" also work.
    hits = b[[all(w in s.split() for w in want) for s in b["label_tokens"]]]
    if hits.empty:
        hits = b[[all(w in s.split() for w in want) for s in b["search"]]]
    if hits.empty:
        raise LookupError(f"no line matches '{text}' (props are posted for only some players; "
                          f"try: python scripts/slip.py --list <name>)")
    if len(hits) > 1:
        options = "; ".join(hits["label"].head(8) + " (" + hits["matchup"].head(8) + ")")
        raise LookupError(f"'{text}' matches {len(hits)} lines: {options}. Be more specific.")
    return hits.iloc[0]


@dataclass
class ParlayCheck:
    legs: pd.DataFrame
    p_true: float          # product of leg probabilities (assumes independent legs)
    p_model: float
    price: float           # American odds of the parlay
    price_source: str
    fair_price: float      # American odds with no house edge
    ev: float
    stake: float
    same_game: list[str]
    typical_price: float = np.nan   # estimated single-book parlay odds (typical margins)
    ev_typical: float = np.nan
    n_edge: int = 0                 # legs with an edge of their own (2%+ at 3+ books)


def check_parlay(b: pd.DataFrame, legs: list[str], bankroll: float, price: float | None = None) -> ParlayCheck:
    return parlay_from_rows(pd.DataFrame([find_leg(b, leg) for leg in legs]), bankroll, price)


def parlay_from_rows(rows: pd.DataFrame, bankroll: float, price: float | None = None) -> ParlayCheck:
    rows = rows.reset_index(drop=True)
    p = float(np.prod(rows["p_bet"]))
    pm = float(np.prod(rows["p_model"])) if rows["p_model"].notna().all() else np.nan
    if price is None:
        dec = float(np.prod(american_to_decimal(rows["price"].astype(float))))
        price, source = float(decimal_to_american(dec)), "best price on every leg (a single book is usually worse)"
    else:
        source = "price you entered"
    dup = rows["matchup"].value_counts()
    same = list(dup[dup > 1].index) if len(rows) > 1 else []
    ev = float(expected_value(p, price))
    # Estimated single-book payout: a leg with its own edge keeps its best price (you'd
    # place the parlay at that book); every other leg is priced at a typical margin.
    edge = (rows["ev"] >= EDGE_EV) & (rows["n_books"] >= EDGE_BOOKS)
    margin = rows["kind"].map(TYPICAL_MARGIN).fillna(TYPICAL_MARGIN["prop"])
    leg_dec = np.where(edge, american_to_decimal(rows["price"].astype(float)), 1 / (rows["p_bet"] * (1 + margin)))
    typical = float(decimal_to_american(float(np.prod(leg_dec))))
    ev_typ = float(expected_value(p, typical))
    n_edge = int(edge.sum())
    # Stake on the price that will actually be paid: the entered price if given, else the typical one.
    ev_for_stake = ev if source == "price you entered" else ev_typ
    st = 0.0 if same or ev_for_stake <= 0 else float(stake(p, price if source == "price you entered" else typical,
                                                           bankroll))
    return ParlayCheck(rows, p, pm, price, source, float(decimal_to_american(1 / p)), ev, st, same,
                       typical, ev_typ, n_edge)


GOALS = {
    "value": "highest expected value",
    "safe": "highest chance of hitting",
}


def build_parlay(b: pd.DataFrame, n: int, bankroll: float, goal: str = "value", min_books: int = 3,
                 now: pd.Timestamp | None = None) -> ParlayCheck | None:
    """Best n-leg parlay, one leg per game (so legs are independent).

    goal="value": maximize expected value. With independent legs the parlay's value is
      prod(1 + leg value) - 1, so the best parlay takes each game's highest-value line
      and the n best games.
    goal="safe": maximize the chance of hitting (product of leg chances): each game's
      most likely line, the n most likely games. Usually heavy favorites, short payouts
      and negative value.
    Returns None when fewer than n games are available.
    """
    now = now or pd.Timestamp.now(tz="UTC")
    d = b[(b["n_books"] >= min_books) & ~(b["tip"] <= now) & b["price"].notna() & b["p_bet"].notna()]
    key = "ev" if goal == "value" else "p_bet"
    per_game = d.sort_values(key, ascending=False).drop_duplicates("matchup")
    if len(per_game) < n:
        return None
    return parlay_from_rows(per_game.head(n), bankroll)
