"""Parecido entre un 10-K y el del año anterior ("Lazy Prices", Cohen, Malloy y Nguyen, 2020).

Las empresas que cambian mucho el texto de su informe anual suelen ir peor después:
los cambios esconden noticias que el mercado tarda en leer. Por cada empresa se bajan
sus 10-K (documento principal) de EDGAR, se quitan etiquetas HTML y se compara la
frecuencia de palabras con el 10-K anterior (coseno). Solo se guarda el número, no el
texto. El dato se da por conocido al día siguiente de presentarse el 10-K.

Solo funciona desde el PC de Mario (la nube no llega a la SEC).
"""
from __future__ import annotations

import logging
import math
import os
import re
import time
from collections import Counter

import pandas as pd
import requests

from trader.data.sec_xbrl import _has_table, cik_map
from trader.store import BAR_KNOWN_UTC, MarketStore

log = logging.getLogger(__name__)
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUB_FILE = "https://data.sec.gov/submissions/{name}"
DOC = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

SCHEMA = """
CREATE TABLE IF NOT EXISTS text_sim (
    symbol VARCHAR, cik BIGINT, filed DATE, prev_filed DATE, cosine DOUBLE, n_words INTEGER, known_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS text_done (symbol VARCHAR, n INTEGER, done_at TIMESTAMP);
"""
TAG = re.compile(r"<[^>]+>")
WORD = re.compile(r"[a-z]{3,}")


def words(html: str) -> Counter:
    text = TAG.sub(" ", html).lower()
    text = re.sub(r"&[a-z#0-9]+;", " ", text)
    return Counter(WORD.findall(text))


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return float("nan")
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb)


def ten_k_list(cik: int, ua: str, since: str = "2008-01-01") -> pd.DataFrame:
    r = requests.get(SUBMISSIONS.format(cik=cik), headers={"User-Agent": ua}, timeout=60)
    r.raise_for_status()
    js = r.json()
    frames = [pd.DataFrame(js["filings"]["recent"])]
    for f in js["filings"].get("files", []):
        if f.get("filingTo", "9999") >= since:
            rr = requests.get(SUB_FILE.format(name=f["name"]), headers={"User-Agent": ua}, timeout=60)
            if rr.ok:
                frames.append(pd.DataFrame(rr.json()))
            time.sleep(0.12)
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["form"] == "10-K") & (df["filingDate"] >= since)]
    return df[["filingDate", "accessionNumber", "primaryDocument"]].sort_values("filingDate")


def ingest(store: MarketStore, symbols: list[str], user_agent: str | None = None, since: str = "2008-01-01") -> dict:
    store.con.execute(SCHEMA)
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "trader-v3 research contact@example.com"
    cmap = cik_map(store, ua)
    done = {r[0] for r in store.con.execute("SELECT symbol FROM text_done").fetchall()}
    out = {}
    for sym in symbols:
        if sym in done:
            continue
        cik = cmap.get(sym)
        if cik is None:
            out[sym] = -2
            continue
        rows = []
        try:
            filings = ten_k_list(cik, ua, since)
            prev, prev_date = None, None
            for f in filings.itertuples(index=False):
                url = DOC.format(cik=cik, acc=f.accessionNumber.replace("-", ""), doc=f.primaryDocument)
                rr = requests.get(url, headers={"User-Agent": ua}, timeout=120)
                time.sleep(0.12)
                if not rr.ok:
                    continue
                w = words(rr.text)
                if prev is not None:
                    filed = pd.Timestamp(f.filingDate)
                    known = pd.Timestamp.combine((filed + pd.offsets.BDay(1)).date(), BAR_KNOWN_UTC)
                    rows.append((sym, cik, filed, prev_date, cosine(w, prev), int(sum(w.values())), known))
                prev, prev_date = w, pd.Timestamp(f.filingDate)
        except Exception as e:
            log.warning("10-K %s: %s", sym, e)
            out[sym] = -1
            continue
        if rows:
            df = pd.DataFrame(rows, columns=["symbol", "cik", "filed", "prev_filed", "cosine", "n_words", "known_at"])
            store.con.register("ts", df)
            store.con.execute("INSERT INTO text_sim SELECT * FROM ts")
            store.con.unregister("ts")
        store.con.execute("INSERT INTO text_done VALUES (?, ?, ?)", [sym, len(rows), pd.Timestamp.now()])
        out[sym] = len(rows)
        log.info("10-K %s: %d comparaciones", sym, len(rows))
    return out


def load(store: MarketStore) -> pd.DataFrame:
    if not _has_table(store, "text_sim"):
        return pd.DataFrame(columns=["symbol", "filed", "cosine", "known_at"])
    df = store.con.execute("SELECT symbol, filed, prev_filed, cosine, n_words, known_at FROM text_sim").df()
    for c in ("filed", "prev_filed", "known_at"):
        df[c] = pd.to_datetime(df[c])
    return df
