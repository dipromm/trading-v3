"""Almacén point-in-time (bitemporal) sobre DuckDB.

Cada dato guarda dos fechas:
- `known_at`: cuándo el dato fue público (una barra diaria se conoce tras el cierre;
  un Form 4, cuando la SEC lo publica). Es la que usa el backtest.
- `ingested_at`: cuándo lo guardamos nosotros. Si un proveedor corrige un dato,
  se añade una fila nueva; nunca se pisa la anterior.

Los precios se guardan SIN ajustar por dividendos (sí por splits, como los da Yahoo)
y los dividendos y splits van en una tabla aparte. La rentabilidad total se calcula
con eso, en lugar de usar el "adj close" de Yahoo, que se recalcula con dividendos
futuros y por tanto mira al futuro.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import duckdb
import pandas as pd

from trader.config import data_dir

# Una barra diaria del NYSE se da por conocida a las 21:30 UTC del mismo día
# (16:00 hora de Nueva York = 20:00 o 21:00 UTC según horario de verano).
BAR_KNOWN_UTC = dt.time(21, 30)
# Un dividendo o split se da por conocido en la apertura de su fecha ex
# (en realidad se anuncia semanas antes: así somos conservadores).
ACTION_KNOWN_UTC = dt.time(13, 0)


class HoldoutError(RuntimeError):
    """Se ha intentado leer el periodo bloqueado en modo investigación."""


SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol VARCHAR, date DATE,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE,
    known_at TIMESTAMP, ingested_at TIMESTAMP, source VARCHAR
);
CREATE TABLE IF NOT EXISTS series (
    name VARCHAR, date DATE, value DOUBLE,
    known_at TIMESTAMP, ingested_at TIMESTAMP, source VARCHAR
);
CREATE TABLE IF NOT EXISTS actions (
    symbol VARCHAR, date DATE, kind VARCHAR, value DOUBLE,
    known_at TIMESTAMP, ingested_at TIMESTAMP, source VARCHAR
);
"""


def bar_known_at(d: pd.Timestamp | dt.date) -> pd.Timestamp:
    return pd.Timestamp.combine(pd.Timestamp(d).date(), BAR_KNOWN_UTC)


def decision_time(d: pd.Timestamp | dt.date) -> pd.Timestamp:
    """Momento en que el sistema decide tras el cierre del día d."""
    return pd.Timestamp.combine(pd.Timestamp(d).date(), dt.time(22, 0))


class MarketStore:
    def __init__(self, path: str | Path, read_only: bool = False):
        self.path = str(path)
        self.con = duckdb.connect(self.path, read_only=read_only)
        if not read_only:
            self.con.execute(SCHEMA)

    @classmethod
    def from_config(cls, cfg: dict, read_only: bool = False) -> "MarketStore":
        return cls(data_dir(cfg) / "market.duckdb", read_only=read_only)

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------ escritura
    def write_prices(self, df: pd.DataFrame, source: str, ingested_at: pd.Timestamp | None = None) -> int:
        """df: columnas symbol, date, open, high, low, close, volume. Solo añade filas
        nuevas o que cambian respecto a la última versión guardada."""
        if df.empty:
            return 0
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        if "known_at" not in df:
            df["known_at"] = df["date"].map(bar_known_at)
        df["ingested_at"] = ingested_at or pd.Timestamp.now(tz="UTC").tz_localize(None)
        df["source"] = source
        cols = ["symbol", "date", "open", "high", "low", "close", "volume", "known_at", "ingested_at", "source"]
        df = df[cols]
        self.con.register("incoming", df)
        self.con.execute(
            """
            CREATE OR REPLACE TEMP TABLE new_rows AS
            WITH latest AS (
                SELECT * FROM prices
                QUALIFY row_number() OVER (PARTITION BY symbol, date ORDER BY ingested_at DESC) = 1
            )
            SELECT i.* FROM incoming i LEFT JOIN latest l
              ON i.symbol = l.symbol AND i.date = l.date
            WHERE l.symbol IS NULL
               OR abs(i.close - l.close) > 1e-6 * greatest(abs(l.close), 1)
               OR abs(i.open - l.open) > 1e-6 * greatest(abs(l.open), 1)
            """
        )
        n = self.con.execute("SELECT count(*) FROM new_rows").fetchall()[0][0]
        self.con.execute("INSERT INTO prices SELECT * FROM new_rows; DROP TABLE new_rows;")
        self.con.unregister("incoming")
        return int(n)

    def write_actions(self, df: pd.DataFrame, source: str, ingested_at: pd.Timestamp | None = None) -> int:
        """df: columnas symbol, date (fecha ex), kind ('dividend'|'split'), value."""
        if df.empty:
            return 0
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        if "known_at" not in df:
            df["known_at"] = df["date"].map(lambda d: pd.Timestamp.combine(d.date(), ACTION_KNOWN_UTC))
        df["ingested_at"] = ingested_at or pd.Timestamp.now(tz="UTC").tz_localize(None)
        df["source"] = source
        df = df[["symbol", "date", "kind", "value", "known_at", "ingested_at", "source"]]
        self.con.register("incoming", df)
        n = self.con.execute(
            """
            SELECT count(*) FROM incoming i WHERE NOT EXISTS (
              SELECT 1 FROM actions a WHERE a.symbol=i.symbol AND a.date=i.date AND a.kind=i.kind
                AND abs(a.value-i.value) < 1e-9)
            """
        ).fetchall()[0][0]
        self.con.execute(
            """
            INSERT INTO actions SELECT * FROM incoming i WHERE NOT EXISTS (
              SELECT 1 FROM actions a WHERE a.symbol=i.symbol AND a.date=i.date AND a.kind=i.kind
                AND abs(a.value-i.value) < 1e-9)
            """
        )
        self.con.unregister("incoming")
        return int(n)

    def write_series(self, df: pd.DataFrame, source: str, ingested_at: pd.Timestamp | None = None) -> int:
        """Series de mercado que no se operan (VIX, tipos, diferenciales).
        df: columnas name, date, value y opcionalmente known_at."""
        if df.empty:
            return 0
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
        if "known_at" not in df:
            df["known_at"] = df["date"].map(bar_known_at)
        df["ingested_at"] = ingested_at or pd.Timestamp.now(tz="UTC").tz_localize(None)
        df["source"] = source
        df = df[["name", "date", "value", "known_at", "ingested_at", "source"]].dropna(subset=["value"])
        self.con.register("incoming", df)
        self.con.execute(
            """
            CREATE OR REPLACE TEMP TABLE new_rows AS
            WITH latest AS (
                SELECT * FROM series
                QUALIFY row_number() OVER (PARTITION BY name, date ORDER BY ingested_at DESC) = 1
            )
            SELECT i.* FROM incoming i LEFT JOIN latest l ON i.name = l.name AND i.date = l.date
            WHERE l.name IS NULL OR abs(i.value - l.value) > 1e-9 * greatest(abs(l.value), 1)
            """
        )
        n = self.con.execute("SELECT count(*) FROM new_rows").fetchall()[0][0]
        self.con.execute("INSERT INTO series SELECT * FROM new_rows; DROP TABLE new_rows;")
        self.con.unregister("incoming")
        return int(n)

    # ------------------------------------------------------------------ lectura
    def load_series(self, names: list[str], start=None, end=None) -> pd.DataFrame:
        if not names:
            return pd.DataFrame(columns=["name", "date", "value", "known_at"])
        df = self.con.execute(
            f"""
            SELECT name, date, value, known_at FROM series
            WHERE name IN ({",".join("?" * len(names))}) AND date >= ? AND date <= ?
            QUALIFY row_number() OVER (PARTITION BY name, date ORDER BY ingested_at DESC) = 1
            ORDER BY name, date
            """,
            [*names, pd.Timestamp(start or "1900-01-01"), pd.Timestamp(end or "2262-01-01")],
        ).df()
        df["date"] = pd.to_datetime(df["date"])
        return df

    def symbols(self) -> list[str]:
        return [r[0] for r in self.con.execute("SELECT DISTINCT symbol FROM prices ORDER BY 1").fetchall()]

    def last_date(self, symbol: str | None = None) -> pd.Timestamp | None:
        q = "SELECT max(date) FROM prices" + (" WHERE symbol = ?" if symbol else "")
        r = self.con.execute(q, [symbol] if symbol else []).fetchall()[0][0]
        return pd.Timestamp(r) if r else None

    def load_prices(
        self,
        symbols: list[str],
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        recorded_as_of: pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """Última versión de cada barra (o la que teníamos en `recorded_as_of`)."""
        rec = recorded_as_of or pd.Timestamp("2262-01-01")
        df = self.con.execute(
            f"""
            SELECT symbol, date, open, high, low, close, volume, known_at FROM prices
            WHERE symbol IN ({",".join("?" * len(symbols))})
              AND date >= ? AND date <= ? AND ingested_at <= ?
            QUALIFY row_number() OVER (PARTITION BY symbol, date ORDER BY ingested_at DESC) = 1
            ORDER BY symbol, date
            """,
            [*symbols, pd.Timestamp(start or "1900-01-01"), pd.Timestamp(end or "2262-01-01"), rec],
        ).df()
        df["date"] = pd.to_datetime(df["date"])
        return df

    def load_actions(self, symbols: list[str], start=None, end=None) -> pd.DataFrame:
        df = self.con.execute(
            f"""
            SELECT symbol, date, kind, value, known_at FROM actions
            WHERE symbol IN ({",".join("?" * len(symbols))}) AND date >= ? AND date <= ?
            QUALIFY row_number() OVER (PARTITION BY symbol, date, kind ORDER BY ingested_at DESC) = 1
            ORDER BY symbol, date
            """,
            [*symbols, pd.Timestamp(start or "1900-01-01"), pd.Timestamp(end or "2262-01-01")],
        ).df()
        df["date"] = pd.to_datetime(df["date"])
        return df
