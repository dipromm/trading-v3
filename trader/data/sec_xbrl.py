"""Beneficio por acción trimestral desde los datos XBRL de la SEC (gratis, desde 2009).

Para cada empresa se pide `companyconcept` de EarningsPerShareDiluted (o Basic si no
hay diluido). Cada dato trae la fecha en que se presentó (`filed`): se guarda la
PRIMERA versión presentada de cada trimestre, no las corregidas después, y se da por
conocida al día siguiente de presentarse. Así no se usa nada que no se supiera entonces.

Ticker -> CIK: lista actual de la SEC (company_tickers.json) más los pares que aparecen
en los Form 4 (sirve para empresas que ya no cotizan).

Solo funciona desde el PC de Mario (la nube no llega a la SEC).
"""
from __future__ import annotations

import logging
import os
import time

import pandas as pd
import requests

from trader.store import BAR_KNOWN_UTC, MarketStore

log = logging.getLogger(__name__)
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
CONCEPT_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{concept}.json"
CONCEPTS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS eps_facts (
    symbol VARCHAR, cik BIGINT, concept VARCHAR, period_start DATE, period_end DATE, value DOUBLE,
    form VARCHAR, filed DATE, accn VARCHAR, known_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS eps_done (symbol VARCHAR, cik BIGINT, n INTEGER, done_at TIMESTAMP);
CREATE TABLE IF NOT EXISTS shares_facts (
    symbol VARCHAR, cik BIGINT, period_end DATE, value DOUBLE, form VARCHAR, filed DATE, accn VARCHAR,
    known_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS shares_done (symbol VARCHAR, cik BIGINT, n INTEGER, done_at TIMESTAMP);
"""
SHARES_URL = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/EntityCommonStockSharesOutstanding.json"


def cik_map(store: MarketStore, ua: str) -> dict[str, int]:
    out: dict[str, int] = {}
    tables = {r[0] for r in store.con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if "insider_trades" in tables:
        rows = store.con.execute(
            """SELECT symbol, issuer_cik FROM insider_trades WHERE symbol <> ''
               QUALIFY row_number() OVER (PARTITION BY symbol ORDER BY filing_date DESC) = 1"""
        ).fetchall()
        for sym, cik in rows:
            try:
                out[sym] = int(cik)
            except (TypeError, ValueError):
                pass
    r = requests.get(TICKERS_URL, headers={"User-Agent": ua}, timeout=60)
    r.raise_for_status()
    for v in r.json().values():
        out[str(v["ticker"]).upper().replace(".", "-")] = int(v["cik_str"])  # la lista actual manda
    return out


def fetch_eps(cik: int, ua: str) -> pd.DataFrame:
    for concept in CONCEPTS:
        r = requests.get(CONCEPT_URL.format(cik=cik, concept=concept), headers={"User-Agent": ua}, timeout=60)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        units = r.json().get("units", {})
        facts = units.get("USD/shares") or next(iter(units.values()), [])
        if not facts:
            continue
        df = pd.DataFrame(facts)
        if "start" not in df:
            continue
        df = df.rename(columns={"start": "period_start", "end": "period_end", "val": "value"})
        df["concept"] = concept
        return df[["concept", "period_start", "period_end", "value", "form", "filed", "accn"]]
    return pd.DataFrame()


def fetch_shares(cik: int, ua: str) -> pd.DataFrame:
    """Acciones en circulación de la portada de cada 10-K/10-Q (dato instantáneo)."""
    r = requests.get(SHARES_URL.format(cik=cik), headers={"User-Agent": ua}, timeout=60)
    if r.status_code == 404:
        return pd.DataFrame()
    r.raise_for_status()
    facts = r.json().get("units", {}).get("shares", [])
    if not facts:
        return pd.DataFrame()
    df = pd.DataFrame(facts).rename(columns={"end": "period_end", "val": "value"})
    # varias clases de acciones en la misma presentación: se suman
    df = df.groupby(["accn", "period_end", "form", "filed"], as_index=False)["value"].sum()
    return df[["period_end", "value", "form", "filed", "accn"]]


def ingest_shares(store: MarketStore, symbols: list[str], user_agent: str | None = None) -> dict[str, int]:
    store.con.execute(SCHEMA)
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "trader-v3 research contact@example.com"
    cmap = cik_map(store, ua)
    done = {r[0] for r in store.con.execute("SELECT symbol FROM shares_done").fetchall()}
    out = {}
    for sym in symbols:
        if sym in done:
            continue
        cik = cmap.get(sym)
        if cik is None:
            out[sym] = -2
            continue
        try:
            df = fetch_shares(cik, ua)
        except Exception as e:
            log.warning("XBRL acciones %s: %s", sym, e)
            out[sym] = -1
            continue
        if len(df):
            for c in ("period_end", "filed"):
                df[c] = pd.to_datetime(df[c], errors="coerce")
            df = df.dropna(subset=["period_end", "filed"])
            nxt = df["filed"] + pd.offsets.BDay(1)
            df["known_at"] = [pd.Timestamp.combine(d.date(), BAR_KNOWN_UTC) for d in nxt]
            df.insert(0, "cik", cik)
            df.insert(0, "symbol", sym)
            store.con.register("sh", df)
            store.con.execute("INSERT INTO shares_facts SELECT symbol, cik, period_end, value, form, filed, accn,"
                              " known_at FROM sh")
            store.con.unregister("sh")
        store.con.execute("INSERT INTO shares_done VALUES (?, ?, ?, ?)", [sym, cik, len(df), pd.Timestamp.now()])
        out[sym] = len(df)
        time.sleep(0.12)
    return out


def shares_outstanding(store: MarketStore) -> pd.DataFrame:
    """Primera versión presentada de cada (empresa, fecha de corte)."""
    if not _has_table(store, "shares_facts"):
        return pd.DataFrame(columns=["symbol", "period_end", "value", "filed", "known_at"])
    df = store.con.execute(
        """SELECT symbol, period_end, value, filed, known_at FROM shares_facts WHERE value > 0
           QUALIFY row_number() OVER (PARTITION BY symbol, period_end ORDER BY filed, accn) = 1
           ORDER BY symbol, period_end"""
    ).df()
    for c in ("period_end", "filed", "known_at"):
        df[c] = pd.to_datetime(df[c])
    return df


def ingest(store: MarketStore, symbols: list[str], user_agent: str | None = None) -> dict[str, int]:
    store.con.execute(SCHEMA)
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "trader-v3 research contact@example.com"
    cmap = cik_map(store, ua)
    done = {r[0] for r in store.con.execute("SELECT symbol FROM eps_done").fetchall()}
    out = {}
    for sym in symbols:
        if sym in done:
            continue
        cik = cmap.get(sym)
        if cik is None:
            out[sym] = -2  # sin CIK
            continue
        try:
            df = fetch_eps(cik, ua)
        except Exception as e:
            log.warning("XBRL %s: %s", sym, e)
            out[sym] = -1
            continue
        if len(df):
            for c in ("period_start", "period_end", "filed"):
                df[c] = pd.to_datetime(df[c], errors="coerce")
            df = df.dropna(subset=["period_start", "period_end", "filed"])
            nxt = df["filed"] + pd.offsets.BDay(1)
            df["known_at"] = [pd.Timestamp.combine(d.date(), BAR_KNOWN_UTC) for d in nxt]
            df.insert(0, "cik", cik)
            df.insert(0, "symbol", sym)
            store.con.register("eps", df)
            store.con.execute("INSERT INTO eps_facts SELECT symbol, cik, concept, period_start, period_end, value,"
                              " form, filed, accn, known_at FROM eps")
            store.con.unregister("eps")
        store.con.execute("INSERT INTO eps_done VALUES (?, ?, ?, ?)", [sym, cik, len(df), pd.Timestamp.now()])
        out[sym] = len(df)
        time.sleep(0.12)  # la SEC pide no más de 10 peticiones por segundo
    return out


def _has_table(store: MarketStore, name: str) -> bool:
    return bool(store.con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchall()[0][0])


def quarterly_eps(store: MarketStore) -> pd.DataFrame:
    """EPS de trimestres (60-120 días), primera versión presentada de cada uno."""
    if not _has_table(store, "eps_facts"):  # la conexión puede ser de solo lectura
        return pd.DataFrame(columns=["symbol", "period_end", "value", "filed", "known_at"])
    df = store.con.execute(
        """
        SELECT symbol, period_end, value, filed, known_at FROM eps_facts
        WHERE date_diff('day', period_start, period_end) BETWEEN 60 AND 120
        QUALIFY row_number() OVER (PARTITION BY symbol, period_end ORDER BY filed, accn) = 1
        ORDER BY symbol, period_end
        """
    ).df()
    for c in ("period_end", "filed", "known_at"):
        df[c] = pd.to_datetime(df[c])
    return df
