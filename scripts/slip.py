"""Slip builder: the best bets right now, stake sizes, and a parlay/slip checker.

    python scripts/slip.py                          # best slip from the latest daily tables
    python scripts/slip.py --bankroll 200           # stakes in dollars for a $200 bankroll
    python scripts/slip.py --refresh                # rerun daily_ev + daily_props first (~11 credits)
    python scripts/slip.py --list bitadze           # find lines (labels to use with --check)
    python scripts/slip.py --check "ORL ML" "bitadze under 7.5 pts"
    python scripts/slip.py --check "ORL -8.5" "DAL ML" --price +260    # odds the book offers
    python scripts/slip.py --legs 3                 # best 3-leg parlay: chance it hits, payout, value
    python scripts/slip.py --legs 2 3 6 --goal safe # most likely 2-, 3- and 6-leg parlays

Reads the newest data/odds/daily/ev_*.csv and props_*.csv. Bets are "+EV" when the
best available price beats the market's fair probability by 2%+ (3+ books), the
same rule as the daily tables. Stakes are quarter Kelly, capped at 2% of bankroll.
Model estimates, not betting advice.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from nba_model.config import DATA_DIR  # noqa: E402
from nba_model.odds.slip import GOALS, best_bets, board, build_parlay, check_parlay  # noqa: E402

DAILY = DATA_DIR / "odds" / "daily"
STALE_HOURS = 3


def _latest(pattern: str):
    files = sorted(DAILY.glob(pattern))
    return files[-1] if files else None


def _age_hours(path: Path) -> float:
    return (time.time() - path.stat().st_mtime) / 3600


def _fmt_price(p) -> str:
    return f"{float(p):+.0f}"


def _money(x: float, bankroll: float) -> str:
    return f"{x:.2f} units" if bankroll == 100 else f"${x:,.2f}"


def load_board() -> pd.DataFrame:
    ev_path, props_path = _latest("ev_*.csv"), _latest("props_*.csv")
    if ev_path is None:
        sys.exit("No daily table yet: run python scripts/daily_ev.py (or use --refresh)")
    ev = pd.read_csv(ev_path, dtype={"event_id": str})
    props = pd.read_csv(props_path, dtype={"event_id": str}) if props_path else None
    for path in (ev_path, props_path):
        if path is not None:
            age = _age_hours(path)
            note = "  <- prices may have moved; consider --refresh" if age > STALE_HOURS else ""
            print(f"Using {path.name} ({age:.1f} hours old){note}")
    return board(ev, props)


def show_best(b: pd.DataFrame, bankroll: float) -> None:
    bets = best_bets(b, bankroll)
    upcoming = b[~(b["tip"] <= pd.Timestamp.now(tz="UTC"))]
    print(f"\n{upcoming['matchup'].nunique()} upcoming games, {len(upcoming)} lines checked.")
    if bets.empty:
        best = upcoming.sort_values("ev", ascending=False).head(3)
        print("\nNo bet clears the bar (2%+ value at the best price, 3+ books). Best slip: no bet.")
        print("Closest:")
        for r in best.itertuples():
            print(f"  {r.label:38s} {r.matchup:10s} {_fmt_price(r.price):>5s} {r.book:12s} value {r.ev:+.1%}")
        return
    print(f"\nBEST SLIP: {len(bets)} single bet{'s' if len(bets) > 1 else ''} "
          f"(bankroll {_money(bankroll, bankroll)}, quarter Kelly, max 2% each)\n")
    for i, r in enumerate(bets.itertuples(), 1):
        tip = r.tip.tz_convert("America/New_York").strftime("%a %I:%M%p") if pd.notna(r.tip) else "?"
        model = f"model {r.p_model:.0%}" if pd.notna(r.p_model) else "no model view"
        agree = ""
        if pd.notna(r.p_model):
            agree = " (agrees)" if r.p_model > r.p_bet else " (disagrees)"
        print(f"{i}. {r.label}  {_fmt_price(r.price)} at {r.book}   [{r.matchup}, {tip} ET]")
        print(f"   fair chance {r.p_bet:.1%} vs. {1 / (1 + (r.price / 100 if r.price > 0 else 100 / -r.price)):.1%} "
              f"needed to break even -> value {r.ev:+.1%}; {model}{agree}; stake {_money(r.stake, bankroll)}")
    games = bets.drop_duplicates("matchup")
    if len(games) >= 2:
        legs = games.head(2)
        pc = check_parlay(b, [f"{l} {m}" for l, m in zip(legs["label"], legs["matchup"])], bankroll)
        print(f"\nAs a 2-leg parlay ({' + '.join(legs['label'])}): value {pc.ev:+.1%}, but a "
              f"{pc.p_true:.0%} chance to win. Singles have the same edge with far less variance.")
    print("\nLog a bet you place: python scripts/log_bet.py ... (see its --help)")


def show_check(b: pd.DataFrame, legs: list[str], bankroll: float, price: float | None) -> None:
    try:
        pc = check_parlay(b, legs, bankroll, price)
    except LookupError as e:
        sys.exit(str(e))
    print(f"\nSLIP CHECK: {len(pc.legs)} leg{'s' if len(pc.legs) > 1 else ''}")
    for r in pc.legs.itertuples():
        model = f", model {r.p_model:.0%}" if pd.notna(r.p_model) else ""
        print(f"  {r.label:38s} {r.matchup:10s} best {_fmt_price(r.price)} ({r.book}); "
              f"fair chance {r.p_bet:.1%}{model}; value alone {r.ev:+.1%}")
    print(f"\nChance all legs hit: {pc.p_true:.1%}" +
          (f" (model: {pc.p_model:.1%})" if pd.notna(pc.p_model) else ""))
    print(f"Fair odds: {_fmt_price(pc.fair_price)}   Offered: {_fmt_price(pc.price)} ({pc.price_source})")
    print(f"Expected value: {pc.ev:+.1%} per dollar")
    if pc.same_game:
        print(f"\nWARNING: same-game legs ({', '.join(pc.same_game)}). Their outcomes are linked, so the "
              "chance and value above are unreliable. Books price these with extra margin.")
    elif pc.ev > 0:
        print(f"Verdict: positive value. Suggested stake {_money(pc.stake, bankroll)}.")
    else:
        print(f"Verdict: negative value; the book keeps about {-pc.ev:.1%} of every dollar on average. "
              "Skip it, or bet only the legs with positive value alone.")


def _one_in(p: float) -> str:
    return f"about 1 in {1 / p:.0f}" if p < 0.5 else f"{p:.0%}"


def show_legs(b: pd.DataFrame, ns: list[int], goals: list[str], bankroll: float) -> None:
    summary = []
    for n in ns:
        for goal in goals:
            pc = build_parlay(b, n, bankroll, goal)
            title = f"{n}-LEG SLIP: {GOALS[goal]}"
            if pc is None:
                print(f"\n=== {title} ===\n  Only {b['matchup'].nunique()} games available; can't build {n} legs "
                      "from different games.")
                continue
            print(f"\n=== {title} ===")
            for i, r in enumerate(pc.legs.itertuples(), 1):
                model = f"model {r.p_model:.0%}" if pd.notna(r.p_model) else "no model view"
                print(f"  {i}. {r.label:32s} {_fmt_price(r.price):>5s} {r.book:12s} hits {r.p_bet:.0%} "
                      f"({model})  [{r.matchup}]")
            model = f"; the model says {pc.p_model:.1%}" if pd.notna(pc.p_model) else ""
            print(f"  Chance all {n} hit: {pc.p_true:.1%} ({_one_in(pc.p_true)}){model}")
            print(f"  Fair odds {_fmt_price(pc.fair_price)}. A typical book pays about "
                  f"{_fmt_price(pc.typical_price)} (value {pc.ev_typical:+.1%}); shopping every leg's best "
                  f"price would pay {_fmt_price(pc.price)} ({pc.ev:+.1%}), but one parlay can't mix books.")
            print(f"  Legs with an edge of their own: {pc.n_edge} of {n}.")
            if pc.ev_typical > 0:
                print(f"  Verdict: positive value at a typical book. Suggested stake {_money(pc.stake, bankroll)}.")
            else:
                print(f"  Verdict: on average you lose about {-pc.ev_typical:.0%} of what you stake. "
                      "Check your book's actual odds with --check ... --price.")
            summary.append({"legs": n, "goal": goal, "hit chance": f"{pc.p_true:.1%}",
                            "typical pays": _fmt_price(pc.typical_price), "value": f"{pc.ev_typical:+.1%}",
                            "legs with edge": f"{pc.n_edge}/{n}"})
    if len(summary) > 1:
        print("\nSummary:")
        print(pd.DataFrame(summary).to_string(index=False))
    print("\nLegs are from different games, so the chances multiply. Each extra leg multiplies in the "
          "book's margin again;\nany leg without its own edge makes the parlay worse. Model estimates, "
          "not betting advice.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bankroll", type=float, default=100, help="bankroll (default 100 = stakes in units)")
    ap.add_argument("--refresh", action="store_true", help="rerun daily_ev.py and daily_props.py first")
    ap.add_argument("--games", type=int, default=2, help="with --refresh: games to pull props for")
    ap.add_argument("--list", nargs="?", const="", metavar="TEXT", help="list lines (optionally matching TEXT)")
    ap.add_argument("--check", nargs="+", metavar="LEG", help="legs of a slip to evaluate")
    ap.add_argument("--price", type=float, help="with --check: the parlay odds the book offers, e.g. +260")
    ap.add_argument("--legs", nargs="+", type=int, metavar="N", help="build the best N-leg parlay(s), e.g. 2 3 6")
    ap.add_argument("--goal", choices=["value", "safe", "both"], default="both",
                    help="with --legs: highest value, highest chance of hitting, or both (default)")
    a = ap.parse_args()

    if a.refresh:
        for cmd in (["daily_ev.py"], ["daily_props.py", "--games", str(a.games)]):
            subprocess.run([sys.executable, str(ROOT / "scripts" / cmd[0]), *cmd[1:]], check=True,
                           stdout=subprocess.DEVNULL)
    b = load_board()
    if a.list is not None:
        from nba_model.odds.slip import _tokens
        want = _tokens(a.list)
        hits = b[[all(w in s.split() for w in want) for s in b["search"]]]
        cols = ["label", "matchup", "price", "book", "p_bet", "ev"]
        print(hits[cols].assign(p_bet=hits.p_bet.round(3), ev=hits.ev.round(3)).to_string(index=False))
    elif a.legs:
        show_legs(b, a.legs, ["value", "safe"] if a.goal == "both" else [a.goal], a.bankroll)
    elif a.check:
        show_check(b, a.check, a.bankroll, a.price)
    else:
        show_best(b, a.bankroll)


if __name__ == "__main__":
    main()
