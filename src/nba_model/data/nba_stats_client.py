"""Minimal client for the stats.nba.com JSON API.

Why not nba_api's built-in HTTP layer? stats.nba.com sits behind bot filtering that
silently stalls requests (read timeout, no error code) from clients it doesn't like.
From this project's network, `requests` (what nba_api uses) is stalled even with
browser headers, while `httpx` with the same headers gets through. nba_api is still
useful for its static team/player lookups and endpoint parameter docs.
"""
from __future__ import annotations

import logging
import time

import httpx
import pandas as pd

log = logging.getLogger(__name__)

BASE_URL = "https://stats.nba.com/stats"

NBA_STATS_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "sec-ch-ua": '"Chromium";v="131", "Not_A Brand";v="24"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

_client: httpx.Client | None = None


def _get_client(timeout: float) -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(headers=NBA_STATS_HEADERS, timeout=timeout, http2=False)
    return _client


def get_result_set(
    endpoint: str,
    params: dict,
    index: int = 0,
    retries: int = 4,
    timeout: float = 30,
) -> pd.DataFrame:
    """GET /stats/<endpoint> and return one of its resultSets as a DataFrame."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = _get_client(timeout).get(f"{BASE_URL}/{endpoint}", params=params)
            resp.raise_for_status()
            payload = resp.json()
            result_sets = payload.get("resultSets") or [payload["resultSet"]]
            rs = result_sets[index]
            return pd.DataFrame(rs["rowSet"], columns=rs["headers"])
        except (httpx.HTTPError, ValueError, KeyError) as err:
            last_err = err
            wait = 2 ** attempt
            log.warning("%s attempt %d failed (%r); retrying in %ds", endpoint, attempt, err, wait)
            time.sleep(wait)
    raise RuntimeError(f"stats.nba.com/{endpoint} failed after {retries} attempts") from last_err
