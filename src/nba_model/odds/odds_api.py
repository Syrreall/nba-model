"""The Odds API (https://the-odds-api.com): current NBA odds from US sportsbooks.

Free plan: 500 credits a month. One call for moneyline + spread + total in the US
region costs 3 credits (1 per market per region). Every response is saved as a
timestamped JSON snapshot in data/odds/snapshots/, so running the daily script builds
a free history of line movement going forward.

The API key is read from the ODDS_API_KEY environment variable or from the project's
.env file (excluded from git). Never commit it.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd

from nba_model.config import DATA_DIR, PROJECT_ROOT

log = logging.getLogger(__name__)

API = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds"
SNAPSHOT_DIR = DATA_DIR / "odds" / "snapshots"
MARKETS = ("h2h", "spreads", "totals")


def api_key() -> str:
    key = os.environ.get("ODDS_API_KEY")
    env = PROJECT_ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("ODDS_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        raise RuntimeError("No ODDS_API_KEY: set it in the environment or in the project's .env file")
    return key


def fetch_odds(markets: tuple[str, ...] = MARKETS, regions: str = "us") -> tuple[list[dict], dict]:
    """Fetch current odds and save the raw snapshot. Returns (events, usage)."""
    r = httpx.get(API, params={"apiKey": api_key(), "regions": regions, "markets": ",".join(markets),
                               "oddsFormat": "american", "dateFormat": "iso"}, timeout=30)
    r.raise_for_status()
    usage = {"used": r.headers.get("x-requests-used"), "remaining": r.headers.get("x-requests-remaining"),
             "last_cost": r.headers.get("x-requests-last")}
    events = r.json()
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (SNAPSHOT_DIR / f"nba_odds_{stamp}.json").write_text(json.dumps(events), encoding="utf-8")
    log.info("Fetched %d events; credits used %s, remaining %s", len(events), usage["used"], usage["remaining"])
    return events, usage


def latest_snapshot() -> tuple[list[dict], Path] | None:
    files = sorted(SNAPSHOT_DIR.glob("nba_odds_*.json"))
    if not files:
        return None
    return json.loads(files[-1].read_text(encoding="utf-8")), files[-1]


def _team_abbr() -> dict[str, str]:
    from nba_api.stats.static import teams
    m = {t["full_name"]: t["abbreviation"] for t in teams.get_teams()}
    m["LA Clippers"] = "LAC"
    return m


def odds_to_frame(events: list[dict]) -> pd.DataFrame:
    """Long table: one row per (event, book, market, outcome).

    outcome is home/away for moneyline and spread, over/under for totals. point is the
    spread from that side's perspective (-5.5 = favored by 5.5) or the total.
    """
    abbr = _team_abbr()
    rows = []
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        tip = pd.Timestamp(ev["commence_time"])
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                for oc in mk.get("outcomes", []):
                    name = oc["name"]
                    side = ("home" if name == home else "away" if name == away else name.lower())
                    rows.append({
                        "event_id": ev["id"], "commence_time": tip,
                        "game_date": tip.tz_convert("US/Eastern").tz_localize(None).normalize(),
                        "home_team": abbr.get(home, home), "away_team": abbr.get(away, away),
                        "book": bk["key"], "book_title": bk["title"], "market": mk["key"],
                        "outcome": side, "price": oc["price"], "point": oc.get("point"),
                        "last_update": mk.get("last_update"),
                    })
    return pd.DataFrame(rows)


EVENT_API = "https://api.the-odds-api.com/v4/sports/basketball_nba/events/{event_id}/odds"
PROP_MARKETS = {"player_points": "pts", "player_rebounds": "reb", "player_assists": "ast", "player_threes": "fg3m"}


def fetch_event_props(event_ids: list[str], markets: tuple[str, ...] = tuple(PROP_MARKETS), regions: str = "us"
                      ) -> tuple[list[dict], dict]:
    """Player-prop odds for specific games. Cost: len(markets) credits per game per region
    (4 per game by default), so fetch only the games you need. Saves a snapshot."""
    key = api_key()
    events, usage = [], {}
    with httpx.Client(timeout=30) as client:
        for eid in event_ids:
            r = client.get(EVENT_API.format(event_id=eid), params={
                "apiKey": key, "regions": regions, "markets": ",".join(markets), "oddsFormat": "american"})
            r.raise_for_status()
            events.append(r.json())
            usage = {"used": r.headers.get("x-requests-used"), "remaining": r.headers.get("x-requests-remaining")}
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (SNAPSHOT_DIR / f"nba_props_{stamp}.json").write_text(json.dumps(events), encoding="utf-8")
    return events, usage


def props_to_frame(events: list[dict]) -> pd.DataFrame:
    """One row per (event, book, market, player, over/under)."""
    abbr = _team_abbr()
    rows = []
    for ev in events:
        for bk in ev.get("bookmakers", []):
            for mk in bk.get("markets", []):
                if mk["key"] not in PROP_MARKETS:
                    continue
                for oc in mk.get("outcomes", []):
                    rows.append({"event_id": ev["id"], "home_team": abbr.get(ev["home_team"], ev["home_team"]),
                                 "away_team": abbr.get(ev["away_team"], ev["away_team"]),
                                 "book": bk["key"], "stat": PROP_MARKETS[mk["key"]],
                                 "player": oc.get("description"), "side": oc["name"].lower(),
                                 "line": oc.get("point"), "price": oc["price"]})
    return pd.DataFrame(rows)
