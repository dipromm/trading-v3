"""Panel de investigación: precios de todo el universo en formato ancho (fechas x símbolos).

Las señales se calculan sobre el panel entero con ventanas que SOLO miran hacia atrás
(rolling, shift positivo). `check_signal_no_lookahead` lo verifica recortando el panel
en varias fechas y comprobando que el valor de la señal en esa fecha no cambia.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from trader.store import HoldoutError, MarketStore
from trader.universe import dollar_volume_band, membership_matrix, tradable


@dataclass
class Panel:
    close: pd.DataFrame
    volume: pd.DataFrame
    dividends: pd.DataFrame
    members: pd.DataFrame
    extras: dict = field(default_factory=dict)  # datos de eventos (insiders, resultados...)
    min_dollar_volume: float = 5e6

    def __post_init__(self):
        prev = self.close.shift(1)
        r = (self.close + self.dividends.reindex_like(self.close).fillna(0.0)) / prev - 1.0
        # rentabilidades absurdas (errores de datos o tickers reciclados) se anulan
        r = r.where(r.abs() < 0.9)
        self.ret = r
        self.tri = (1.0 + r.fillna(0.0)).cumprod().where(self.close.notna())
        self.universe = tradable(self.close, self.volume, self.members, min_dollar_volume=self.min_dollar_volume)

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.close.index

    def truncate(self, t: pd.Timestamp) -> "Panel":
        return Panel(self.close.loc[:t], self.volume.loc[:t], self.dividends.loc[:t], self.members.loc[:t],
                     {k: _cut_events(v, t) for k, v in self.extras.items()}, self.min_dollar_volume)

    @classmethod
    def from_store(cls, store: MarketStore, symbols: list[str], start: str, end: str | None,
                   holdout_start: str | None, universe: str = "sp500") -> "Panel":
        """universe: "sp500" (miembros históricos) o "broad" (puestos 501-2000 por volumen
        en dólares, sin índice: medianas y pequeñas)."""
        if holdout_start is not None:
            hs = pd.Timestamp(holdout_start)
            end = min(pd.Timestamp(end), hs - pd.Timedelta(days=1)) if end else hs - pd.Timedelta(days=1)
        px = store.load_prices(symbols, start, end)
        if px.empty:
            raise ValueError("Sin precios para el universo")
        if holdout_start is not None and px["date"].max() >= pd.Timestamp(holdout_start):
            raise HoldoutError("Periodo bloqueado en el panel de investigación")
        close = px.pivot(index="date", columns="symbol", values="close")
        volume = px.pivot(index="date", columns="symbol", values="volume").reindex_like(close)
        acts = store.load_actions(symbols, start, end)
        divs = acts[acts["kind"] == "dividend"]
        dividends = (divs.pivot_table(index="date", columns="symbol", values="value", aggfunc="sum")
                     .reindex(index=close.index, columns=close.columns).fillna(0.0)) if len(divs) else \
            pd.DataFrame(0.0, index=close.index, columns=close.columns)
        close, volume = close.astype("float64"), volume.astype("float64")
        if universe == "broad":
            members = dollar_volume_band(close, volume)
            return cls(close, volume, dividends, members, min_dollar_volume=1e6)
        members = membership_matrix(close.index, list(close.columns))
        return cls(close, volume, dividends, members)


def _cut_events(df: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Recorta una tabla de eventos a lo publicado hasta la decisión de t."""
    if "known_at" in df:
        return df[df["known_at"] <= pd.Timestamp(t) + pd.Timedelta(hours=22)]
    return df


def check_signal_no_lookahead(fn, panel: Panel, n_dates: int = 6, seed: int = 0) -> list[pd.Timestamp]:
    """Fechas donde la señal calculada con el panel recortado difiere de la calculada
    con el panel completo (vacío = sin fuga)."""
    full = fn(panel)
    rng = np.random.default_rng(seed)
    cands = panel.dates[300:-30]
    bad = []
    for t in sorted(rng.choice(cands, size=min(n_dates, len(cands)), replace=False)):
        t = pd.Timestamp(t)
        part = fn(panel.truncate(t)).loc[t]
        a, b = full.loc[t], part
        both = a.notna() & b.notna()
        if (a.notna() != b.notna()).any() or not np.allclose(a[both], b[both], rtol=1e-9, atol=1e-12):
            bad.append(t)
    return bad
