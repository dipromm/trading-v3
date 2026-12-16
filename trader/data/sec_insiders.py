"""Operaciones de directivos (Form 4) desde los conjuntos de datos trimestrales de la SEC.

La SEC publica cada trimestre un ZIP con todas las presentaciones de los formularios
3, 4 y 5 (desde 2003) en tablas TSV: SUBMISSION, REPORTINGOWNER, NONDERIV_TRANS.
Es mucho más rápido que bajar cada Form 4 por separado.

Se guardan solo compras (P) y ventas (S) en mercado abierto. El ticker es el que la
empresa declaró en el formulario, así que vale la fecha (point-in-time). Una operación
se da por conocida al día siguiente de su fecha de presentación (las presentaciones
entran hasta las 22:00 de Nueva York).

Solo funciona desde el PC de Mario (la nube no llega a la SEC).
"""
from __future__ import annotations

import io
import logging
import os
import time
import zipfile

import pandas as pd
import requests

from trader.store import BAR_KNOWN_UTC, MarketStore

log = logging.getLogger(__name__)
URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"

SCHEMA = """
CREATE TABLE IF NOT EXISTS insider_trades (
    accession VARCHAR, symbol VARCHAR, issuer_cik VARCHAR, owner_cik VARCHAR, owner_name VARCHAR,
    is_director BOOLEAN, is_officer BOOLEAN, is_ten_pct BOOLEAN, title VARCHAR,
    trans_date DATE, filing_date DATE, code VARCHAR, shares DOUBLE, price DOUBLE, value DOUBLE,
    known_at TIMESTAMP, quarter VARCHAR
);
"""


def _has_table(store: MarketStore, name: str) -> bool:
    return bool(store.con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchall()[0][0])


def _date(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    return d.fillna(pd.to_datetime(s, format="mixed", errors="coerce"))


def _read(z: zipfile.ZipFile, stem: str) -> pd.DataFrame:
    name = next(n for n in z.namelist() if n.upper().endswith(stem.upper() + ".TSV"))
    with z.open(name) as f:
        return pd.read_csv(f, sep="\t", dtype=str, quoting=3, on_bad_lines="skip", low_memory=False)


def parse_quarter_zip(content: bytes, quarter: str) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(content))
    sub = _read(z, "SUBMISSION")
    own = _read(z, "REPORTINGOWNER")
    tr = _read(z, "NONDERIV_TRANS")
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    rel = own.get("RPTOWNER_RELATIONSHIP", pd.Series("", index=own.index)).fillna("").str.lower()
    own = own.assign(
        is_director=rel.str.contains("director"), is_officer=rel.str.contains("officer"),
        is_ten_pct=rel.str.contains("10") | rel.str.contains("tenpercent"),
        title=own.get("RPTOWNER_TITLE", pd.Series("", index=own.index)).fillna(""),
    ).drop_duplicates("ACCESSION_NUMBER")  # un dueño por presentación (el primero)
    df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    shares = pd.to_numeric(df["TRANS_SHARES"], errors="coerce")
    price = pd.to_numeric(df["TRANS_PRICEPERSHARE"], errors="coerce")
    filing = _date(df["FILING_DATE"])
    out = pd.DataFrame({
        "accession": df["ACCESSION_NUMBER"],
        "symbol": df["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip().str.replace(".", "-", regex=False),
        "issuer_cik": df["ISSUERCIK"], "owner_cik": df.get("RPTOWNERCIK"), "owner_name": df.get("RPTOWNERNAME"),
        "is_director": df["is_director"].fillna(False).astype(bool),
        "is_officer": df["is_officer"].fillna(False).astype(bool),
        "is_ten_pct": df["is_ten_pct"].fillna(False).astype(bool),
        "title": df["title"], "trans_date": _date(df["TRANS_DATE"]), "filing_date": filing,
        "code": df["TRANS_CODE"], "shares": shares, "price": price, "value": shares * price,
    })
    nxt = out["filing_date"] + pd.offsets.BDay(1)
    out["known_at"] = [pd.Timestamp.combine(d.date(), BAR_KNOWN_UTC) if pd.notna(d) else pd.NaT for d in nxt]
    out["quarter"] = quarter
    return out.dropna(subset=["filing_date", "trans_date"])


def ingest(store: MarketStore, start_year: int = 2006, end: pd.Timestamp | None = None,
           user_agent: str | None = None) -> dict[str, int]:
    store.con.execute(SCHEMA)
    ua = user_agent or os.environ.get("SEC_USER_AGENT") or "trader-v3 research contact@example.com"
    end = end or pd.Timestamp.now()
    done = {r[0] for r in store.con.execute("SELECT DISTINCT quarter FROM insider_trades").fetchall()}
    out = {}
    for y in range(start_year, end.year + 1):
        for q in range(1, 5):
            qs = f"{y}q{q}"
            if pd.Timestamp(year=y, month=3 * q, day=1) > end:
                break
            if qs in done:
                continue
            r = requests.get(URL.format(y=y, q=q), headers={"User-Agent": ua}, timeout=120)
            if r.status_code == 404:
                q_end = pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)
                if (end - q_end).days < 270:  # la SEC publica con varios meses de retraso
                    out[qs] = 0
                    continue
                raise RuntimeError(f"SEC 404 en {qs} ({URL.format(y=y, q=q)}): ¿ha cambiado la ruta?")
            r.raise_for_status()
            df = parse_quarter_zip(r.content, qs)
            store.con.register("ins", df)
            store.con.execute("INSERT INTO insider_trades SELECT * FROM ins")
            store.con.unregister("ins")
            out[qs] = len(df)
            log.info("Form 4 %s: %d operaciones", qs, len(df))
            time.sleep(0.5)
    return out


def load(store: MarketStore) -> pd.DataFrame:
    if not _has_table(store, "insider_trades"):  # la conexión puede ser de solo lectura
        return pd.DataFrame(columns=["trans_date", "filing_date"])
    df = store.con.execute("SELECT * FROM insider_trades").df()
    for c in ("trans_date", "filing_date"):
        df[c] = pd.to_datetime(df[c])
    return df
