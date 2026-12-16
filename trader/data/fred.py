"""Series de FRED (Reserva Federal de San Luis), gratis y sin clave.

BAA10Y: diferencial de crédito (bonos corporativos Baa de Moody's menos el bono del
Tesoro a 10 años), en puntos porcentuales, diario desde 1986.

FRED publica el dato de un día al día siguiente: se da por conocido a las 21:30 UTC
del siguiente día hábil, para no adelantarlo nunca.
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from trader.store import BAR_KNOWN_UTC, MarketStore

log = logging.getLogger(__name__)
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def fetch(sid: str) -> pd.DataFrame:
    r = requests.get(URL.format(sid=sid), timeout=60)
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text))
    date_col = raw.columns[0]
    vals = pd.to_numeric(raw[sid], errors="coerce")  # FRED pone "." en los huecos
    df = pd.DataFrame({"name": sid, "date": pd.to_datetime(raw[date_col]), "value": vals}).dropna()
    nxt = df["date"] + pd.offsets.BDay(1)
    df["known_at"] = [pd.Timestamp.combine(d.date(), BAR_KNOWN_UTC) for d in nxt]
    return df


def ingest(store: MarketStore, series: list[str]) -> dict[str, int]:
    out = {}
    for sid in series:
        try:
            out[sid] = store.write_series(fetch(sid), source="fred")
        except Exception as e:
            log.error("FRED %s: %s", sid, e)
            out[sid] = -1
    return out
