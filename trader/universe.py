"""Universo de inversión point-in-time.

Fase 2 con datos gratis: miembros históricos del S&P 500 (reference/sp500_membership.csv),
incluidos los que salieron del índice. En cada fecha solo cuentan los que eran miembros
ese día, con precio y liquidez suficientes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from trader.config import ROOT

MEMBERSHIP_CSV = ROOT / "reference" / "sp500_membership.csv"


def load_membership(path: str | Path = MEMBERSHIP_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df["end_date"] = pd.to_datetime(df["end_date"]).fillna(pd.Timestamp("2262-01-01"))
    df["ticker"] = df["ticker"].str.strip().str.replace(".", "-", regex=False)  # BRK.B -> BRK-B (Yahoo)
    return df


def all_tickers(path: str | Path = MEMBERSHIP_CSV, since: str = "1998-01-01") -> list[str]:
    m = load_membership(path)
    m = m[m["end_date"] >= pd.Timestamp(since)]
    return sorted(m["ticker"].unique())


def membership_matrix(dates: pd.DatetimeIndex, symbols: list[str], path: str | Path = MEMBERSHIP_CSV) -> pd.DataFrame:
    """DataFrame booleano fechas x símbolos: ¿era miembro ese día?
    El cambio se da por conocido el día efectivo (S&P lo anuncia días antes)."""
    m = load_membership(path)
    out = pd.DataFrame(False, index=dates, columns=symbols)
    d = dates.values
    for row in m.itertuples(index=False):
        if row.ticker not in out.columns:
            continue
        mask = (d >= np.datetime64(row.start_date)) & (d < np.datetime64(row.end_date))
        out.loc[mask, row.ticker] = True
    return out


def tradable(close: pd.DataFrame, volume: pd.DataFrame, members: pd.DataFrame,
             min_price: float = 5.0, min_dollar_volume: float = 5e6, window: int = 20) -> pd.DataFrame:
    """Miembros con precio >= min_price y volumen medio en dólares >= min_dollar_volume.
    Todo con datos hasta cada fecha (ventanas hacia atrás)."""
    dv = (close * volume).rolling(window, min_periods=window // 2).mean()
    ok = members.reindex_like(close).fillna(False).astype(bool)
    return ok & (close >= min_price) & (dv >= min_dollar_volume)
