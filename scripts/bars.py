"""Loading kline files, shared by the pipeline scripts.

Two defects of the source dataset are repaired here, so every script sees the same bars:
  * dead stretches - when a contract stopped trading, the dataset keeps repeating its last price with zero
    volume (LIT: 325 days between Litentry's delisting and Lighter's listing). Runs of zero-volume bars
    are removed, which turns them into holes that the callers already handle.
  * holes in the daily files - SOL's daily file lacks 213 days that its 15m file has. Daily bars are
    rebuilt from 15m whenever the 15m file is on disk.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SUFFIX = "_USDT_USDT"            # USDT-margined perpetual naming in the dataset
DEAD_15M, DEAD_1D = 96, 2        # zero-volume run length (one day / two days) that counts as "not trading"
AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def drop_dead_stretches(df: pd.DataFrame, min_bars: int) -> pd.DataFrame:
    zero = (df["volume"] == 0).to_numpy()
    if not zero.any():
        return df
    edges = np.flatnonzero(np.diff(np.r_[0, zero.astype(np.int8), 0]))
    keep = np.ones(len(df), dtype=bool)
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a >= min_bars:
            keep[a:b] = False
    return df[keep]


def load_bars(path: Path, dead_bars: int = DEAD_15M) -> pd.DataFrame:
    """OHLCV indexed by bar open time (UTC, nanoseconds), sorted, de-duplicated, dead stretches removed."""
    df = pd.read_parquet(path, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.as_unit("ns")  # the dataset stores milliseconds
    return drop_dead_stretches(df.drop_duplicates("date").set_index("date").sort_index(), dead_bars)


def daily_bars(data: Path, pair: str) -> pd.DataFrame:
    """Daily bars for a pair: rebuilt from 15m when that file is on disk, else the dataset's daily file."""
    f15 = data / "raw" / "futures" / "15m" / f"{pair}.parquet"
    if f15.exists():
        g = load_bars(f15).resample("1D", label="left", closed="left")
        return g.agg(AGG)[g["close"].count() >= 90]   # a day needs at least 90 of its 96 bars
    return load_bars(data / "raw" / "futures" / "1d" / f"{pair}.parquet", DEAD_1D)
