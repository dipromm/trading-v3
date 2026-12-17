"""GDELT 1.0 (base de eventos mundial, gratis): resumen diario por país para el Radar de sucesos.

GDELT codifica automáticamente noticias de todo el mundo como eventos (quién hace qué a
quién y dónde), con una escala de cooperación-conflicto (Goldstein, -10 a +10) y el tono
medio de los artículos. No guardamos los eventos: solo un resumen por día y país del lugar
del suceso (ActionGeo_CountryCode, códigos FIPS de 2 letras).

Archivos (http://data.gdeltproject.org/events/):
- 2006-01 a 2013-03: un ZIP por mes (YYYYMM.zip), 57 columnas. Es un archivo histórico
  reconstruido en 2013. Se agrupa por la fecha del suceso y se da por conocido 2 días
  después (aviso: aproximado).
- desde 2013-04-01: un ZIP por día (YYYYMMDD.export.CSV.zip), 58 columnas, publicado
  hacia las 6:00 de Nueva York del día siguiente. Se agrupa por el día del archivo
  (lo que se publicó ese día) y se da por conocido a las 12:00 UTC del día siguiente.
  Esto es estrictamente sin trampas.

Solo funciona desde el PC de Mario (la nube no llega a GDELT).
"""
from __future__ import annotations

import io
import logging
import time
import zipfile

import pandas as pd
import requests


log = logging.getLogger(__name__)
BASE = "http://data.gdeltproject.org/events/"
DAILY_FROM = pd.Timestamp("2013-04-01")

# columnas (0-based) de GDELT 1.0
C_SQLDATE, C_ROOT, C_QUAD, C_GOLD, C_MENT, C_TONE, C_GEO = 1, 28, 29, 30, 31, 34, 51

SCHEMA = """
CREATE TABLE IF NOT EXISTS gdelt_country_day (
    date DATE, country VARCHAR, n_events INTEGER, mentions DOUBLE, conflict_mentions DOUBLE,
    material_conflict_mentions DOUBLE, goldstein_w DOUBLE, tone_w DOUBLE, known_at TIMESTAMP, source VARCHAR
);
CREATE TABLE IF NOT EXISTS gdelt_done (file VARCHAR, rows BIGINT, done_at TIMESTAMP);
"""


def file_list(start: str, end: str) -> list[tuple[str, str]]:
    """(nombre, tipo) de los archivos que cubren [start, end]."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    for m in pd.period_range(max(s, pd.Timestamp("2006-01-01")).to_period("M"),
                             min(e, DAILY_FROM - pd.Timedelta(days=1)).to_period("M"), freq="M"):
        out.append((f"{m.year}{m.month:02d}.zip", "monthly"))
    for d in pd.date_range(max(s, DAILY_FROM), e, freq="D"):
        out.append((f"{d:%Y%m%d}.export.CSV.zip", "daily"))
    return out


def parse(raw: bytes, kind: str, name: str) -> pd.DataFrame:
    """ZIP -> resumen por (fecha, país)."""
    zf = zipfile.ZipFile(io.BytesIO(raw))
    parts = []
    with zf.open(zf.namelist()[0]) as fh:
        reader = pd.read_csv(fh, sep="\t", header=None, usecols=[C_SQLDATE, C_ROOT, C_QUAD, C_GOLD, C_MENT, C_TONE, C_GEO],
                             dtype={C_GEO: "string", C_ROOT: "string"}, chunksize=500_000, quoting=3,
                             on_bad_lines="skip", low_memory=False)
        for ch in reader:
            ch = ch.rename(columns={C_SQLDATE: "sqldate", C_ROOT: "root", C_QUAD: "quad", C_GOLD: "gold",
                                    C_MENT: "ment", C_TONE: "tone", C_GEO: "country"})
            ch = ch[ch["country"].str.len() == 2]
            ch["gold"] = pd.to_numeric(ch["gold"], errors="coerce")
            ch["tone"] = pd.to_numeric(ch["tone"], errors="coerce")
            ch["ment"] = pd.to_numeric(ch["ment"], errors="coerce").fillna(1).clip(lower=1)
            ch["quad"] = pd.to_numeric(ch["quad"], errors="coerce")
            ch = ch[ch["gold"].between(-10, 10) & ch["tone"].between(-100, 100)]
            if kind == "daily":
                ch["date"] = pd.Timestamp(name[:8])
            else:
                ch["date"] = pd.to_datetime(ch["sqldate"].astype("Int64").astype("string"), format="%Y%m%d",
                                            errors="coerce")
                ch = ch[ch["date"].dt.strftime("%Y%m") == name[:6]]
            ch["conf"] = ch["ment"] * (ch["quad"] >= 3)
            ch["mconf"] = ch["ment"] * (ch["quad"] == 4)
            ch["gw"] = ch["gold"] * ch["ment"]
            ch["tw"] = ch["tone"] * ch["ment"]
            parts.append(ch.groupby(["date", "country"]).agg(
                n_events=("ment", "size"), mentions=("ment", "sum"), conflict_mentions=("conf", "sum"),
                material_conflict_mentions=("mconf", "sum"), gw=("gw", "sum"), tw=("tw", "sum")))
    if not parts:
        return pd.DataFrame()
    g = pd.concat(parts).groupby(level=[0, 1]).sum().reset_index()
    g["goldstein_w"] = g.pop("gw") / g["mentions"]
    g["tone_w"] = g.pop("tw") / g["mentions"]
    if kind == "daily":
        g["known_at"] = g["date"] + pd.Timedelta(days=1, hours=12)
    else:
        g["known_at"] = g["date"] + pd.Timedelta(days=2, hours=12)
    g["source"] = kind
    return g


def ingest(con, start: str = "2006-01-01", end: str = "2022-12-31", sleep: float = 0.2) -> dict:
    """Baja y resume los archivos que falten. Se puede cortar y relanzar."""
    con.execute(SCHEMA)
    done = {r[0] for r in con.execute("SELECT file FROM gdelt_done").fetchall()}
    todo = [(n, k) for n, k in file_list(start, end) if n not in done]
    log.info("GDELT: %d archivos pendientes", len(todo))
    ok = missing = 0
    for i, (name, kind) in enumerate(todo):
        try:
            r = requests.get(BASE + name, timeout=300)
        except requests.RequestException as e:
            log.warning("GDELT %s: %s", name, e)
            time.sleep(5)
            continue
        if r.status_code == 404:
            missing += 1
            con.execute("INSERT INTO gdelt_done VALUES (?, 0, now())", [name])
            continue
        r.raise_for_status()
        g = parse(r.content, kind, name)
        if len(g):
            con.execute("INSERT INTO gdelt_country_day SELECT date, country, n_events, mentions, conflict_mentions, "
                        "material_conflict_mentions, goldstein_w, tone_w, known_at, source FROM g")
        con.execute("INSERT INTO gdelt_done VALUES (?, ?, now())", [name, int(g["n_events"].sum()) if len(g) else 0])
        ok += 1
        if i % 50 == 0:
            log.warning("GDELT %d/%d (%s)", i + 1, len(todo), name)
        time.sleep(sleep)
    return {"files_ok": ok, "missing": missing, "pending_before": len(todo)}


def _has_table(con, name: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchall()[0][0])


def connect(cfg: dict, read_only: bool = False):
    """Archivo propio (data/gdelt.duckdb) para no bloquear market.duckdb durante horas."""
    import duckdb

    from trader.config import data_dir

    path = data_dir(cfg) / "gdelt.duckdb"
    if read_only and not path.exists():
        return duckdb.connect()
    return duckdb.connect(str(path), read_only=read_only)


def load(con) -> pd.DataFrame:
    if not _has_table(con, "gdelt_country_day"):
        return pd.DataFrame(columns=["date", "country", "n_events", "mentions", "conflict_mentions",
                                     "material_conflict_mentions", "goldstein_w", "tone_w", "known_at", "source"])
    return con.execute("SELECT * FROM gdelt_country_day ORDER BY known_at, country").df()
