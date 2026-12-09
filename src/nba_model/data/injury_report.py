"""Official NBA injury report: download and parse the league's PDF reports.

Teams must file injury reports for every game; the league publishes a combined PDF
many times a day at
    https://ak-static.cms.nba.com/referee/injury/Injury-Report_<YYYY-MM-DD>_<time>.pdf
<time> is "05PM" style in older reports and "05_00PM" in newer ones (2025-26 on).
Archived reports go back to at least the 2021-22 season.

The PDF table can't be read with plain table extraction in the newer format (spaces are
stripped from words and cells wrap), so parsing uses each word's x position to assign
it to a column, then builds one record per line that carries a status. Game date,
time, matchup and team are written only on the first row of each group and carried
forward.

Statuses: Out, Doubtful, Questionable, Probable, Available.
"""
from __future__ import annotations

import io
import logging
import re
from datetime import date
from pathlib import Path

import httpx
import pandas as pd

from nba_model.config import RAW_DIR

log = logging.getLogger(__name__)

REPORT_DIR = RAW_DIR / "injury_reports"
BASE = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
STATUSES = {"out", "doubtful", "questionable", "probable", "available"}
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", str(s).lower())


def team_name_to_abbr() -> dict[str, str]:
    from nba_api.stats.static import teams  # offline lookup table
    m = {_norm(t["full_name"]): t["abbreviation"] for t in teams.get_teams()}
    m[_norm("LA Clippers")] = "LAC"
    return m


def candidate_urls(day: date, hour: int) -> list[str]:
    """Both filename styles for a report published at `hour` (24h clock, ET)."""
    h12 = hour % 12 or 12
    ampm = "AM" if hour < 12 else "PM"
    d = day.isoformat()
    return [BASE.format(d=d, t=f"{h12:02d}_00{ampm}"), BASE.format(d=d, t=f"{h12:02d}{ampm}"),
            BASE.format(d=d, t=f"{h12:02d}_30{ampm}")]


def fetch_report(day: date, hours: tuple[int, ...] = (17, 16, 18, 15, 13), client: httpx.Client | None = None
                 ) -> tuple[bytes, str] | None:
    """The first report found for `day`, trying `hours` in order (default ~5 PM ET,
    about two hours before most tip-offs). Cached on disk. Returns (pdf_bytes, url)."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client or httpx.Client(headers=HEADERS, timeout=30)
    try:
        for hour in hours:
            for url in candidate_urls(day, hour):
                path = REPORT_DIR / url.rsplit("/", 1)[1]
                if path.exists():
                    return path.read_bytes(), url
                r = client.get(url)
                if r.status_code == 200 and r.content[:4] == b"%PDF":
                    path.write_bytes(r.content)
                    return r.content, url
        return None
    finally:
        if own:
            client.close()


def _column_bounds(words: list[dict]) -> dict[str, float] | None:
    """x positions where each column starts, from the header row."""
    xs = {}
    for w in words:
        t = w["text"].replace(" ", "")
        if t in ("Matchup",):
            xs["matchup"] = w["x0"]
        elif t == "Team":
            xs["team"] = w["x0"]
        elif t in ("Player", "PlayerName"):
            xs["player"] = w["x0"]
        elif t in ("Current", "CurrentStatus"):
            xs["status"] = w["x0"]
        elif t == "Reason":
            xs["reason"] = w["x0"]
        elif t in ("Time", "GameTime"):
            xs.setdefault("time", w["x0"] - (40 if t == "Time" else 0))
    return xs if {"matchup", "team", "player", "status", "reason"} <= xs.keys() else None


def parse_report(pdf_bytes: bytes) -> pd.DataFrame:
    """One row per listed player: game_date, matchup, team, player_name, status, reason."""
    import pdfplumber

    abbr = team_name_to_abbr()
    rows, ctx, bounds = [], {"game_date": None, "matchup": None, "team": None}, None
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5)
            page_bounds = _column_bounds([w for w in words if w["top"] < 120])
            bounds = page_bounds or bounds
            if bounds is None:
                continue
            order = sorted(bounds.items(), key=lambda kv: kv[1])
            lines: dict[int, list[dict]] = {}
            for w in words:
                lines.setdefault(round(w["top"] / 3), []).append(w)
            for _, ws in sorted(lines.items()):
                cols: dict[str, list[str]] = {}
                for w in sorted(ws, key=lambda w: w["x0"]):
                    col = "date"
                    for name, x in order:
                        if w["x0"] >= x - 2:
                            col = name
                    cols.setdefault(col, []).append(w["text"])
                text = {k: " ".join(v) for k, v in cols.items()}
                joined = " ".join(text.values())
                if joined.startswith(("Injury Report", "Page")) or "Reason" in text.get("reason", "")[:6]:
                    continue
                if re.match(r"\d{2}/\d{2}/\d{4}", text.get("date", "")):
                    ctx["game_date"] = text["date"][:10]
                if "@" in text.get("matchup", ""):
                    ctx["matchup"] = text["matchup"].replace(" ", "")
                team_txt = text.get("team", "")
                if _norm(team_txt) in abbr:
                    ctx["team"] = abbr[_norm(team_txt)]
                status = text.get("status", "").strip()
                if _norm(status) in STATUSES and text.get("player"):
                    rows.append({**ctx, "player_name": text["player"], "status": status.title(),
                                 "reason": text.get("reason", "")})
    # A report can have no player rows (e.g. only "NOT YET SUBMITTED" teams on an off-day).
    df = pd.DataFrame(rows, columns=["game_date", "matchup", "team", "player_name", "status", "reason"])
    df["game_date"] = pd.to_datetime(df["game_date"], format="%m/%d/%Y")
    df["player_key"] = df["player_name"].map(report_name_key)
    return df


def report_name_key(name: str) -> str:
    """'Porter Jr., Michael' or 'PorterJr.,Michael' -> 'porterjrmichael' (last + first)."""
    if "," in name:
        last, first = name.split(",", 1)
        return _norm(last) + _norm(first)
    return _norm(name)


def box_score_name_keys(name: str) -> list[str]:
    """Every last+first split of a box-score name: 'Michael Porter Jr.' ->
    ['porterjrmichael', 'jrmichaelporter', ...]. One of them matches the report key."""
    toks = str(name).split()
    return [_norm("".join(toks[k:])) + _norm("".join(toks[:k])) for k in range(1, len(toks))] or [_norm(name)]


def match_report_to_players(report: pd.DataFrame, players: pd.DataFrame) -> pd.DataFrame:
    """Attach player_id to report rows by (team, name key). `players` needs
    player_id, player_name, team (box-score abbreviation)."""
    keys = []
    for r in players[["player_id", "player_name", "team"]].drop_duplicates().itertuples(index=False):
        for k in box_score_name_keys(r.player_name):
            keys.append((r.team, k, r.player_id))
    kdf = pd.DataFrame(keys, columns=["team", "player_key", "player_id"]).drop_duplicates(["team", "player_key"])
    return report.merge(kdf, on=["team", "player_key"], how="left")
