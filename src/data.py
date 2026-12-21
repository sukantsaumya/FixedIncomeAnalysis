"""
Treasury yield data from FRED, cached in a local SQLite file.

FRED publishes every series as a public CSV (no API key needed). The first call
downloads daily constant-maturity Treasury yields from 2010; later calls only
fetch the days after the newest one already stored.
"""

from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# FRED series id -> maturity in years
SERIES = {
    "DGS1MO": 1 / 12,
    "DGS3MO": 3 / 12,
    "DGS6MO": 6 / 12,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS5": 5.0,
    "DGS10": 10.0,
    "DGS30": 30.0,
}
MATURITIES = np.array(list(SERIES.values()))

FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
DEFAULT_DB = Path("data/treasury_data.db")
HISTORY_START = dt.date(2010, 1, 1)
REFRESH_EVERY = dt.timedelta(hours=6)


def fetch_fred(start: dt.date, url: str = FRED_CSV_URL) -> pd.DataFrame:
    """Download all series from `start` onwards. Days with any missing tenor are dropped."""
    query = f"{url}?id={','.join(SERIES)}&cosd={start.isoformat()}"
    log.info("Fetching Treasury yields from FRED since %s", start)
    df = pd.read_csv(query, index_col=0, parse_dates=True, na_values=".")
    df.index.name = "date"
    df = df[list(SERIES)]
    # FRED returns the whole history for some series regardless of cosd.
    return df.loc[df.index >= pd.Timestamp(start)].dropna()


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    cols = ", ".join(f"{s} REAL NOT NULL" for s in SERIES)
    conn.execute(f"CREATE TABLE IF NOT EXISTS treasury_data (date TEXT PRIMARY KEY, {cols})")
    conn.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    return conn


def _last_checked(conn: sqlite3.Connection) -> dt.datetime | None:
    row = conn.execute("SELECT value FROM meta WHERE key = 'last_checked'").fetchone()
    return dt.datetime.fromisoformat(row[0]) if row else None


def _mark_checked(conn: sqlite3.Connection, when: dt.datetime) -> None:
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_checked', ?)",
            (when.isoformat(),),
        )


def _upsert(conn: sqlite3.Connection, df: pd.DataFrame) -> None:
    cols = ["date", *SERIES]
    placeholders = ", ".join("?" for _ in cols)
    rows = [(idx.strftime("%Y-%m-%d"), *map(float, row)) for idx, row in df.iterrows()]
    with conn:
        conn.executemany(
            f"INSERT OR REPLACE INTO treasury_data ({', '.join(cols)}) VALUES ({placeholders})",
            rows,
        )


def read_cache(db_path: Path = DEFAULT_DB) -> pd.DataFrame:
    """Everything stored so far, oldest first (empty if nothing is cached)."""
    with _connect(db_path) as conn:
        df = pd.read_sql_query(
            "SELECT * FROM treasury_data ORDER BY date",
            conn,
            index_col="date",
            parse_dates=["date"],
        )
    return df


def load_treasury_data(
    db_path: Path = DEFAULT_DB, fetch=fetch_fred, now: dt.datetime | None = None
) -> pd.DataFrame:
    """
    Cached yields, topped up from FRED when the cache is behind and hasn't been
    checked in the last few hours.

    If FRED can't be reached, returns whatever is cached; raises only when there is
    nothing cached at all.
    """
    now = now or dt.datetime.now()
    cached = read_cache(db_path)
    with _connect(db_path) as conn:
        checked = _last_checked(conn)
    recently_checked = checked is not None and now - checked < REFRESH_EVERY
    start = HISTORY_START if cached.empty else (cached.index.max() + pd.Timedelta(days=1)).date()

    if start <= now.date() and (cached.empty or not recently_checked):
        try:
            new = fetch(start)
        except Exception as exc:  # network errors, FRED outages, malformed CSV
            if cached.empty:
                raise RuntimeError(f"Could not download Treasury data from FRED: {exc}") from exc
            log.warning("FRED fetch failed (%s); using cached data up to %s", exc, start)
        else:
            with _connect(db_path) as conn:
                if not new.empty:
                    _upsert(conn, new)
                _mark_checked(conn, now)
            if not new.empty:
                cached = read_cache(db_path)

    return cached
