"""Bet log, prediction log, grading and performance summaries.

Two CSV logs in data/tracking/ (personal, gitignored):

predictions.csv  every priced line from every daily run: market fair probability,
                 model probability, best price. The last row before tip-off for each
                 line is the "closing" view; graded, these test whether the model adds
                 anything to the market on live data (the props check Phase 5 couldn't do).
bets.csv         bets: "auto" rows are paper bets the daily tables flagged (1 unit,
                 logged the first time a line is flagged); "manual" rows are bets you
                 actually placed (scripts/log_bet.py).

Grading uses the box scores pulled by build_dataset.py: moneylines, spreads, totals
and player props. A prop on a player who doesn't play is void, as at sportsbooks.

Closing-line value (CLV): EV of the price taken, measured against the last market fair
probability logged before tip-off. Beating the close is the standard sign of a real
edge, and it shows up long before ROI is meaningful.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from nba_model.config import DATA_DIR
from nba_model.odds.pricing import american_to_decimal, expected_value

TRACK_DIR = DATA_DIR / "tracking"
PRED_LOG = TRACK_DIR / "predictions.csv"
BET_LOG = TRACK_DIR / "bets.csv"

KEY = ["event_id", "market", "side", "player", "line"]
PRED_COLS = ["logged_at", "kind", "event_id", "game_date", "tip", "matchup", "market", "side", "player", "line",
             "best_price", "best_book", "n_books", "fair_p", "model_p", "ev", "flag"]
BET_COLS = ["bet_id", "logged_at", "source", "kind", "event_id", "game_date", "tip", "matchup", "market", "side",
            "player", "line", "price", "book", "stake", "fair_p", "model_p", "ev", "note"]
PROP_STATS = ("pts", "reb", "ast", "fg3m")


def norm_name(name) -> str:
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", str(name).lower())
    return re.sub(r"[^a-z]", "", s)


def snapshot_time(path) -> str:
    """ISO time from a snapshot file name like nba_odds_20261209T230042Z.json."""
    stamp = re.search(r"(\d{8}T\d{6}Z)", str(path)).group(1)
    return datetime.strptime(stamp, "%Y%m%dT%H%M%SZ").strftime("%Y-%m-%dT%H:%M:%SZ")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read(path, cols) -> pd.DataFrame:
    if path.exists() and path.stat().st_size:
        return pd.read_csv(path, dtype={"event_id": str, "player": str, "bet_id": str})
    return pd.DataFrame(columns=cols)


def read_predictions() -> pd.DataFrame:
    return _read(PRED_LOG, PRED_COLS)


def read_bets() -> pd.DataFrame:
    return _read(BET_LOG, BET_COLS)


# ---------- turning daily tables into log rows ----------

def rows_from_ev_table(table: pd.DataFrame, logged_at: str | None = None) -> pd.DataFrame:
    """Game markets (moneyline, spread, total), one row per side."""
    t = table
    return pd.DataFrame({
        "logged_at": logged_at or _now(), "kind": "game", "event_id": t["event_id"].astype(str),
        "game_date": pd.to_datetime(t["game_date"]).dt.strftime("%Y-%m-%d"),
        "tip": pd.to_datetime(t["tip_et"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "matchup": t["matchup"], "market": t["market"], "side": t["side"], "player": "",
        "line": t["line"], "best_price": t["best_price"], "best_book": t["best_book"], "n_books": t["n_books"],
        "fair_p": t["fair_consensus"], "model_p": t["model_p"],
        "ev": t["ev_anchored"], "flag": t["flag"].fillna(""),
    })


def rows_from_props_table(table: pd.DataFrame, events: pd.DataFrame, logged_at: str | None = None) -> pd.DataFrame:
    """Player props, one row per side (over and under). events: event_id, game_date, commence_time."""
    t = table.merge(events[["event_id", "game_date", "commence_time"]].astype({"event_id": str}),
                    on="event_id", how="left")
    out = []
    for side in ("over", "under"):
        fair = t["fair_over"] if side == "over" else 1 - t["fair_over"]
        model = t["model_over"] if side == "over" else 1 - t["model_over"]
        out.append(pd.DataFrame({
            "logged_at": logged_at or _now(), "kind": "prop", "event_id": t["event_id"].astype(str),
            "game_date": pd.to_datetime(t["game_date"]).dt.strftime("%Y-%m-%d"),
            "tip": pd.to_datetime(t["commence_time"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "matchup": t["matchup"], "market": t["stat"], "side": side, "player": t["player"], "line": t["line"],
            "best_price": t[f"best_{side}"], "best_book": t[f"book_{side}"], "n_books": t["n_books"],
            "fair_p": fair, "model_p": model, "ev": t[f"ev_shop_{side}"],
            "flag": np.where(t["flag"].fillna("") == f"+EV {side}", "+EV", ""),
        }))
    return pd.concat(out, ignore_index=True)


def _keys(df: pd.DataFrame) -> list[tuple]:
    """Line identity that survives a CSV round trip (blank player/line read back as NaN)."""
    line = pd.to_numeric(df["line"], errors="coerce")
    return list(zip(df["event_id"].astype(str), df["market"].astype(str), df["side"].astype(str),
                    df["player"].fillna("").astype(str), line.map(lambda x: "" if pd.isna(x) else f"{x:g}")))


def log_run(rows: pd.DataFrame, pred_path=PRED_LOG, bet_path=BET_LOG) -> int:
    """Append a run's rows to the prediction log and new flags to the bet log.
    Returns the number of new paper bets."""
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    rows = rows.copy()
    rows["player"] = rows["player"].fillna("")
    old = _read(pred_path, PRED_COLS)
    seen = set(zip(old["logged_at"], old["kind"]))
    fresh = rows[[(a, k) not in seen for a, k in zip(rows["logged_at"], rows["kind"])]]
    if len(fresh):  # a snapshot already logged (e.g. a --no-fetch rerun) is not logged again
        fresh[PRED_COLS].to_csv(pred_path, mode="a", header=not len(old), index=False)

    flags = rows[rows["flag"] == "+EV"]
    if flags.empty:
        return 0
    bets = _read(bet_path, BET_COLS)
    have = set(_keys(bets[bets["source"] == "auto"])) if len(bets) else set()
    new = flags[[k not in have for k in _keys(flags)]]
    if new.empty:
        return 0
    add = pd.DataFrame({
        "bet_id": [f"A{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d%H%M%S')}{i:03d}" for i in range(len(new))],
        "logged_at": new["logged_at"].values, "source": "auto", "kind": new["kind"].values,
        "event_id": new["event_id"].values, "game_date": new["game_date"].values, "tip": new["tip"].values,
        "matchup": new["matchup"].values, "market": new["market"].values, "side": new["side"].values,
        "player": new["player"].values, "line": new["line"].values, "price": new["best_price"].values,
        "book": new["best_book"].values, "stake": 1.0, "fair_p": new["fair_p"].values,
        "model_p": new["model_p"].values, "ev": new["ev"].values, "note": "",
    })
    out = add if bets.empty else pd.concat([bets, add], ignore_index=True)
    out[BET_COLS].to_csv(bet_path, index=False)
    return len(add)


def add_manual_bet(bet: dict, bet_path=BET_LOG) -> str:
    """Record a bet you placed. Required: game_date, matchup ('AWAY @ HOME'), market
    (h2h/spreads/totals/pts/reb/ast/fg3m), side (team, Over/Under, or over/under for
    props), price, stake; line for spreads/totals/props; player for props."""
    TRACK_DIR.mkdir(parents=True, exist_ok=True)
    bets = _read(bet_path, BET_COLS)
    bet_id = f"M{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d%H%M%S')}"
    row = {c: bet.get(c, "") for c in BET_COLS}
    row.update(bet_id=bet_id, logged_at=_now(), source="manual",
               kind="prop" if bet["market"] in PROP_STATS else "game")
    new = pd.DataFrame([row])
    (new if bets.empty else pd.concat([bets, new], ignore_index=True))[BET_COLS].to_csv(bet_path, index=False)
    return bet_id


# ---------- grading ----------

def _find_game(games: pd.DataFrame, date, matchup: str):
    away, home = [s.strip() for s in str(matchup).split("@")]
    d = games[(games["game_date"] == pd.Timestamp(date))]
    g = d[((d["home_team"] == home) & (d["away_team"] == away)) | ((d["home_team"] == away) & (d["away_team"] == home))]
    return None if g.empty else g.iloc[0]


def grade(df: pd.DataFrame, games: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Add `result` (win/loss/push/void/pending) to rows with game_date, matchup,
    market, side, line and (for props) player."""
    pl = players.assign(key=players["player_name"].map(norm_name))
    pl_by = {k: g for k, g in pl.groupby("game_id")}
    results = []
    for r in df.itertuples(index=False):
        g = _find_game(games, r.game_date, r.matchup)
        if g is None:
            results.append("pending")
            continue
        line = float(r.line) if pd.notna(r.line) and r.line != "" else np.nan
        if r.market in PROP_STATS:
            box = pl_by.get(g["game_id"])
            row = None if box is None else box[box["key"] == norm_name(r.player)]
            if row is None or row.empty or row["min"].iloc[0] <= 0:
                results.append("void")
                continue
            val = row[r.market].iloc[0]
            over = str(r.side).lower() == "over"
            diff = (val - line) if over else (line - val)
        elif r.market == "totals":
            over = str(r.side).lower() == "over"
            diff = (g["total"] - line) if over else (line - g["total"])
        else:
            pts = {g["home_team"]: g["home_pts"], g["away_team"]: g["away_pts"]}
            if r.side not in pts:
                results.append("void")
                continue
            margin = pts[r.side] - [v for k, v in pts.items() if k != r.side][0]
            diff = margin if r.market == "h2h" else margin + line
        results.append("win" if diff > 0 else "loss" if diff < 0 else "push")
    return df.assign(result=results)


def profit(result: pd.Series, price: pd.Series, stake: pd.Series) -> pd.Series:
    dec = american_to_decimal(pd.to_numeric(price, errors="coerce"))
    return pd.Series(np.select([result == "win", result == "loss"], [stake * (dec - 1), -stake], 0.0),
                     index=result.index)


def closing_rows(pred_log: pd.DataFrame) -> pd.DataFrame:
    """For each line (event, market, side, player, line): the last row logged before tip."""
    p = pred_log.copy()
    p["player"] = p["player"].fillna("")
    p = p[pd.to_datetime(p["logged_at"], utc=True) < pd.to_datetime(p["tip"], utc=True)]
    p = p.sort_values("logged_at")
    return p.groupby(KEY, dropna=False).tail(1).reset_index(drop=True)


def add_clv(bets: pd.DataFrame, pred_log: pd.DataFrame) -> pd.DataFrame:
    """clv_ev: EV of the bet's price at the closing fair probability. NaN when no run
    was logged after the bet and before tip-off (no newer price to compare with)."""
    b = bets.copy()
    b["player"] = b["player"].fillna("")
    if pred_log.empty:
        return b.assign(close_fair_p=np.nan, clv_ev=np.nan)
    p = pred_log.copy()
    p["player"] = p["player"].fillna("")
    p = p[pd.to_datetime(p["logged_at"], utc=True) < pd.to_datetime(p["tip"], utc=True)].sort_values("logged_at")
    close_fair, clv = [], []
    for r in b.itertuples(index=False):
        m = ((p["event_id"].astype(str) == str(r.event_id)) & (p["market"] == r.market) & (p["side"] == r.side)
             & (p["player"] == r.player) & (p["logged_at"] > r.logged_at))
        if pd.notna(r.line) and r.line != "":
            m &= pd.to_numeric(p["line"], errors="coerce") == float(r.line)
        later = p[m]
        if later.empty:
            close_fair.append(np.nan)
            clv.append(np.nan)
        else:
            f = later["fair_p"].iloc[-1]
            close_fair.append(f)
            clv.append(expected_value(f, float(r.price)))
    return b.assign(close_fair_p=close_fair, clv_ev=clv)


# ---------- summaries ----------

def summarize(bets: pd.DataFrame, by: str | list[str] | None = None) -> pd.DataFrame:
    """Bets, record, units, ROI and average CLV for graded bets (pending excluded)."""
    b = bets[bets["result"].isin(["win", "loss", "push", "void"])]

    def agg(g):
        risked = g.loc[g["result"] != "void", "stake"].sum()
        return pd.Series({
            "bets": int((g["result"] != "void").sum()), "wins": int((g["result"] == "win").sum()),
            "losses": int((g["result"] == "loss").sum()), "pushes": int((g["result"] == "push").sum()),
            "units": g["profit"].sum(), "roi": g["profit"].sum() / risked if risked else np.nan,
            "avg_ev_at_bet": g["ev"].mean() if "ev" in g else np.nan,
            "avg_clv": g["clv_ev"].mean() if "clv_ev" in g else np.nan,
        })
    if b.empty:
        return pd.DataFrame()
    if by is None:
        return agg(b).to_frame("ALL").T
    return b.groupby(by).apply(agg, include_groups=False)


def calibration_table(df: pd.DataFrame, prob_col: str, outcome_col: str = "won", bins: int = 10) -> pd.DataFrame:
    d = df.dropna(subset=[prob_col, outcome_col])
    cut = pd.cut(d[prob_col], np.linspace(0, 1, bins + 1), include_lowest=True)
    return d.groupby(cut, observed=True).agg(predicted=(prob_col, "mean"), actual=(outcome_col, "mean"),
                                             n=(outcome_col, "size")).reset_index()


def model_vs_market(graded_preds: pd.DataFrame) -> pd.DataFrame:
    """Log loss of market fair vs. model probability on graded closing predictions."""
    d = graded_preds[graded_preds["result"].isin(["win", "loss"])].dropna(subset=["fair_p", "model_p"]).copy()
    d["won"] = (d["result"] == "win").astype(int)
    eps = 1e-6

    def ll(p, y):
        p = p.clip(eps, 1 - eps)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
    rows = []
    for (kind, market), g in d.groupby(["kind", "market"]):
        rows.append({"kind": kind, "market": market, "lines": len(g), "market_log_loss": ll(g["fair_p"], g["won"]),
                     "model_log_loss": ll(g["model_p"], g["won"])})
    return pd.DataFrame(rows)
