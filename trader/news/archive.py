"""Archivo propio de noticias, point-in-time.

Cada noticia se guarda con la hora en que NOS llegó (`received_at`), además de la
que dice la fuente (`published_at`). Las fuentes gratis tienen poco histórico, así
que este archivo es el activo: en 6 a 12 meses tendremos un histórico que no depende
de nadie y que no se puede reescribir hacia atrás.

Fuentes (todas gratis):
- SEC EDGAR: feed "últimas presentaciones" por tipo de formulario (8-K, Form 4, 10-K...).
- RSS de notas de prensa (PR Newswire, GlobeNewswire, Business Wire).
- Finnhub: noticias por empresa y generales (necesita FINNHUB_API_KEY, gratis).

Se ejecuta en el PC de Mario (la nube no llega a la SEC):
    python -m trader news collect --every 10
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from typing import Iterable

import duckdb
import pandas as pd
import requests

from trader.config import data_dir

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS news (
    id VARCHAR PRIMARY KEY,
    source VARCHAR,          -- sec | rss:<nombre> | finnhub
    received_at TIMESTAMP,   -- cuándo lo vimos nosotros (UTC). Es la fecha que vale.
    published_at TIMESTAMP,  -- lo que dice la fuente (UTC), puede ser anterior
    title VARCHAR,
    url VARCHAR,
    summary VARCHAR,
    symbols VARCHAR,         -- separados por coma, si la fuente los da
    form_type VARCHAR,       -- solo SEC
    cik VARCHAR,             -- solo SEC
    raw JSON
);
CREATE TABLE IF NOT EXISTS news_fetch_log (
    logged_at TIMESTAMP, source VARCHAR, ok BOOLEAN, n_seen INTEGER, n_new INTEGER, error VARCHAR
);
"""


def _scrub(text: str) -> str:
    """Quita claves de las URLs de un mensaje de error antes de mostrarlo o guardarlo."""
    import re

    return re.sub(r"(token|apikey|api_key|key)=[^&\s]+", r"\1=<oculto>", text, flags=re.I)


def _now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _id(source: str, key: str) -> str:
    return hashlib.sha256(f"{source}|{key}".encode()).hexdigest()[:24]


def _ts(x) -> pd.Timestamp | None:
    if x is None or x == "":
        return None
    try:
        t = pd.Timestamp(x, unit="s") if isinstance(x, (int, float)) else pd.Timestamp(x)
        return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t
    except Exception:
        return None


class NewsArchive:
    def __init__(self, path):
        self.con = duckdb.connect(str(path))
        self.con.execute(SCHEMA)

    @classmethod
    def from_config(cls, cfg: dict) -> "NewsArchive":
        return cls(data_dir(cfg) / "news.duckdb")

    def close(self):
        self.con.close()

    def add(self, items: Iterable[dict]) -> int:
        rows = list(items)
        if not rows:
            return 0
        now = _now()
        df = pd.DataFrame([{
            "id": r["id"], "source": r["source"], "received_at": now,
            "published_at": r.get("published_at"), "title": (r.get("title") or "")[:1000],
            "url": r.get("url"), "summary": (r.get("summary") or "")[:4000],
            "symbols": r.get("symbols"), "form_type": r.get("form_type"), "cik": r.get("cik"),
            "raw": json.dumps(r.get("raw", {}), default=str)[:20000],
        } for r in rows]).drop_duplicates("id")
        before = self.con.execute("SELECT count(*) FROM news").fetchall()[0][0]
        self.con.register("inc", df)
        self.con.execute("INSERT INTO news SELECT * FROM inc WHERE id NOT IN (SELECT id FROM news)")
        self.con.unregister("inc")
        return self.con.execute("SELECT count(*) FROM news").fetchall()[0][0] - before

    def log_fetch(self, source, ok, n_seen, n_new, error=None):
        self.con.execute("INSERT INTO news_fetch_log VALUES (?, ?, ?, ?, ?, ?)",
                         [_now(), source, ok, n_seen, n_new, error])

    def known_ids(self, ids: list[str]) -> set[str]:
        if not ids:
            return set()
        q = f"SELECT id FROM news WHERE id IN ({','.join('?' * len(ids))})"
        return {r[0] for r in self.con.execute(q, ids).fetchall()}

    def stats(self) -> pd.DataFrame:
        return self.con.execute(
            "SELECT source, count(*) n, min(received_at) first, max(received_at) last FROM news GROUP BY 1 ORDER BY 1"
        ).df()


# ============================================================================ fuentes
def fetch_sec(form: str, user_agent: str, archive: NewsArchive, max_pages: int = 10) -> list[dict]:
    """Feed Atom de EDGAR con las últimas presentaciones de un formulario.
    Pagina hasta encontrar algo ya archivado (máx. max_pages x 100)."""
    import feedparser

    out = []
    for page in range(max_pages):
        url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent"
               f"&type={requests.utils.quote(form)}&company=&dateb=&owner=include"
               f"&start={page * 100}&count=100&output=atom")
        r = requests.get(url, headers={"User-Agent": user_agent, "Accept-Encoding": "gzip"}, timeout=30)
        r.raise_for_status()
        feed = feedparser.parse(r.content)
        items = []
        for e in feed.entries:
            link = e.get("link", "")
            title = e.get("title", "")
            # título típico: "8-K - APPLE INC (0000320193) (Filer)"
            cik = None
            if "(" in title:
                try:
                    cik = title.split("(")[1].split(")")[0].strip()
                except IndexError:
                    pass
            items.append({
                "id": _id("sec", e.get("id", link)), "source": "sec",
                "published_at": _ts(e.get("updated")), "title": title, "url": link,
                "summary": e.get("summary", ""), "form_type": form, "cik": cik,
                "raw": {k: e.get(k) for k in ("id", "updated", "title", "link", "category")},
            })
        out += items
        seen = archive.known_ids([i["id"] for i in items])
        if not items or seen or len(feed.entries) < 100:
            break
        time.sleep(0.2)  # la SEC pide no más de 10 peticiones por segundo
    return out


def fetch_rss(name: str, url: str) -> list[dict]:
    import feedparser

    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (news archive)"}, timeout=30)
    r.raise_for_status()
    feed = feedparser.parse(r.content)
    out = []
    for e in feed.entries:
        key = e.get("id") or e.get("link") or e.get("title")
        tags = [t.get("term") for t in e.get("tags", []) if t.get("term")]
        out.append({
            "id": _id(f"rss:{name}", key), "source": f"rss:{name}",
            "published_at": _ts(e.get("published") or e.get("updated")),
            "title": e.get("title"), "url": e.get("link"), "summary": e.get("summary", ""),
            "symbols": ",".join(t for t in tags if ":" in t) or None,  # p. ej. "NYSE:XYZ"
            "raw": {"id": e.get("id"), "tags": tags},
        })
    return out


def fetch_finnhub(symbols: list[str], token: str, days_back: int = 2) -> list[dict]:
    base = "https://finnhub.io/api/v1"
    out = []
    today = pd.Timestamp.now(tz="UTC").date()
    frm = today - pd.Timedelta(days=days_back)
    calls = [("general", f"{base}/news", {"category": "general"})]
    calls += [(s, f"{base}/company-news", {"symbol": s, "from": str(frm), "to": str(today)}) for s in symbols]
    for sym, url, params in calls:
        # la clave va en cabecera, no en la URL, para que no acabe en logs ni en errores
        hdr = {"X-Finnhub-Token": token}
        r = requests.get(url, params=params, headers=hdr, timeout=30)
        if r.status_code == 429:
            time.sleep(60)
            r = requests.get(url, params=params, headers=hdr, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"Finnhub HTTP {r.status_code} en {url.rsplit('/', 1)[-1]}")
        for e in r.json() or []:
            out.append({
                "id": _id("finnhub", str(e.get("id") or e.get("url"))), "source": "finnhub",
                "published_at": _ts(e.get("datetime")), "title": e.get("headline"), "url": e.get("url"),
                "summary": e.get("summary"),
                "symbols": e.get("related") or (sym if sym != "general" else None),
                "raw": {k: e.get(k) for k in ("id", "category", "source", "related", "image")},
            })
        time.sleep(1.1)  # 60 llamadas por minuto en el plan gratis
    return out


# ============================================================================ recogida
def collect_once(cfg: dict, archive: NewsArchive) -> dict[str, int]:
    ncfg = cfg["news"]
    result = {}

    def run(source: str, fn):
        try:
            items = fn()
            n = archive.add(items)
            archive.log_fetch(source, True, len(items), n)
            result[source] = n
        except Exception as e:  # una fuente caída no para las demás
            msg = _scrub(str(e))[:500]
            log.warning("%s: %s", source, msg)
            archive.log_fetch(source, False, 0, 0, msg)
            result[source] = -1

    ua = os.environ.get("SEC_USER_AGENT") or ncfg["sec_user_agent"]
    for form in ncfg["sec_forms"]:
        run(f"sec:{form}", lambda form=form: fetch_sec(form, ua, archive))
    for name, url in ncfg["rss_feeds"].items():
        run(f"rss:{name}", lambda name=name, url=url: fetch_rss(name, url))
    token = os.environ.get("FINNHUB_API_KEY")
    if token:
        run("finnhub", lambda: fetch_finnhub(ncfg["finnhub_symbols"], token))
    else:
        result["finnhub"] = 0
        log.info("Finnhub: sin FINNHUB_API_KEY, se salta")
    return result


def collect_forever(cfg: dict, every_minutes: float) -> None:
    while True:
        archive = NewsArchive.from_config(cfg)  # se abre y cierra en cada vuelta: otros procesos pueden leer
        try:
            res = collect_once(cfg, archive)
            log.info("Noticias nuevas: %s", res)
        finally:
            archive.close()
        time.sleep(every_minutes * 60)
