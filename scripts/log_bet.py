"""Record a bet you actually placed, so track.py grades it with the paper bets.

    python scripts/log_bet.py --date 2026-12-10 --matchup "NYK @ CHA" --market spreads --side NYK --line -4.5 --price -110 --book fanduel
    python scripts/log_bet.py --date 2026-12-10 --matchup "NYK @ CHA" --market pts --player "Jalen Brunson" --side over --line 26.5 --price -115 --stake 0.5

Markets: h2h, spreads, totals (sides: team abbreviation, or Over/Under) and props
pts, reb, ast, fg3m (sides: over/under, with --player). Matchup is "AWAY @ HOME".
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nba_model.tracking.log import PROP_STATS, add_manual_bet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="game date (US Eastern), YYYY-MM-DD")
    ap.add_argument("--matchup", required=True, help='"AWAY @ HOME", e.g. "NYK @ CHA"')
    ap.add_argument("--market", required=True, choices=["h2h", "spreads", "totals", *PROP_STATS])
    ap.add_argument("--side", required=True)
    ap.add_argument("--line", type=float)
    ap.add_argument("--player")
    ap.add_argument("--price", type=int, required=True, help="American odds, e.g. -110 or 145")
    ap.add_argument("--book", default="")
    ap.add_argument("--stake", type=float, default=1.0, help="units")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    if a.market != "h2h" and a.line is None:
        sys.exit("--line is required for spreads, totals and props")
    if a.market in PROP_STATS and not a.player:
        sys.exit("--player is required for props")
    side = a.side.lower() if a.market in PROP_STATS else (a.side.title() if a.market == "totals" else a.side.upper())
    bet_id = add_manual_bet({"game_date": a.date, "matchup": a.matchup.upper(), "market": a.market, "side": side,
                             "line": a.line, "player": a.player or "", "price": a.price, "book": a.book,
                             "stake": a.stake, "note": a.note})
    print(f"Logged bet {bet_id}")


if __name__ == "__main__":
    main()
