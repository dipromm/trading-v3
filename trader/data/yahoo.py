"""Descarga de precios diarios de Yahoo Finance (fase 0 y 1; datos gratis).

Se guardan cierres SIN ajustar por dividendos (auto_adjust=False) y los dividendos
aparte. Yahoo sí ajusta por splits todo el histórico. Esta fuente tiene sesgo de
supervivencia (solo empresas vivas): vale para ETFs y para las fases 0 y 1, no para
el universo de 1.000 acciones de la fase 2, donde se pasa a datos de pago.

Solo funciona desde un ordenador con acceso a Yahoo (el PC de Mario, no la nube).
"""
from __future__ import annotations

import logging

import pandas as pd

from trader.store import MarketStore

log = logging.getLogger(__name__)


def fetch(symbol: str, start: str = "1993-01-01", end: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    import yfinance as yf

    t = yf.Ticker(symbol)
    h = t.history(start=start, end=end, auto_adjust=False, actions=True)
    if h.empty:
        return pd.DataFrame(), pd.DataFrame()
    h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
    prices = pd.DataFrame({
        "symbol": symbol, "date": h.index,
        "open": h["Open"].values, "high": h["High"].values, "low": h["Low"].values,
        "close": h["Close"].values, "volume": h["Volume"].values,
    })
    # Yahoo publica la barra de hoy antes del cierre: nunca guardamos una barra incompleta
    now_ny = pd.Timestamp.now(tz="America/New_York")
    if now_ny.hour < 17:
        prices = prices[prices["date"] < now_ny.normalize().tz_localize(None)]
    acts = []
    if "Dividends" in h:
        for d, v in h["Dividends"][h["Dividends"] > 0].items():
            acts.append({"symbol": symbol, "date": d, "kind": "dividend", "value": float(v)})
    if "Stock Splits" in h:
        for d, v in h["Stock Splits"][h["Stock Splits"] > 0].items():
            acts.append({"symbol": symbol, "date": d, "kind": "split", "value": float(v)})
    # comprobación de la descarga: adj close de Yahoo, solo para el test de réplica
    adj = pd.DataFrame({"symbol": symbol, "date": h.index, "adj_close": h["Adj Close"].values})
    prices.attrs["adj_close"] = adj
    return prices, pd.DataFrame(acts, columns=["symbol", "date", "kind", "value"])


def ingest(store: MarketStore, symbols: list[str], start: str = "1993-01-01") -> dict[str, int]:
    out = {}
    for s in symbols:
        try:
            p, a = fetch(s, start)
        except Exception as e:  # red, símbolo inexistente...
            log.error("Yahoo %s: %s", s, e)
            out[s] = -1
            continue
        n = store.write_prices(p, source="yahoo")
        store.write_actions(a, source="yahoo")
        adj = p.attrs.get("adj_close")
        if adj is not None and len(adj):
            store.con.execute("CREATE TABLE IF NOT EXISTS yahoo_adj_close (symbol VARCHAR, date DATE, adj_close DOUBLE)")
            store.con.execute("DELETE FROM yahoo_adj_close WHERE symbol = ?", [s])
            store.con.register("adj", adj)
            store.con.execute("INSERT INTO yahoo_adj_close SELECT symbol, date, adj_close FROM adj")
            store.con.unregister("adj")
        out[s] = n
        log.info("Yahoo %s: %d filas nuevas", s, n)
    return out


def ingest_series(store: MarketStore, names: list[str], start: str = "1990-01-01") -> dict[str, int]:
    """Índices que no se operan (^VIX, ^VIX3M, ^IRX): se guarda el cierre como serie."""
    import yfinance as yf

    out = {}
    for name in names:
        try:
            h = yf.Ticker(name).history(start=start, auto_adjust=False)
        except Exception as e:
            log.error("Yahoo %s: %s", name, e)
            out[name] = -1
            continue
        if h.empty:
            out[name] = 0
            continue
        h.index = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
        now_ny = pd.Timestamp.now(tz="America/New_York")
        if now_ny.hour < 17:
            h = h[h.index < now_ny.normalize().tz_localize(None)]
        df = pd.DataFrame({"name": name, "date": h.index, "value": h["Close"].values})
        out[name] = store.write_series(df, source="yahoo")
    return out
