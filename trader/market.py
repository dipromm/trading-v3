"""Datos de mercado en memoria y la vista con candado anti-futuro.

`Market` carga de una vez el panel de precios y dividendos (para que el backtest
sea rápido). Las estrategias NUNCA tocan `Market`: reciben un `DataView`, que solo
deja ver filas con `known_at <= as_of`. Es la defensa estructural contra la fuga
de información; el test anti-fuga (validation/leakage.py) lo comprueba además
por fuerza bruta.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.store import HoldoutError, MarketStore


def nyse_calendar(start, end) -> pd.DatetimeIndex:
    """Días de negociación del NYSE (el calendario es público: no es fuga mirarlo)."""
    try:
        import pandas_market_calendars as mcal

        sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
        return pd.DatetimeIndex(sched.index).tz_localize(None).normalize()
    except Exception:  # pragma: no cover - sin la librería, días laborables
        return pd.bdate_range(start, end)


class Market:
    def __init__(self, prices: pd.DataFrame, actions: pd.DataFrame | None = None,
                 calendar: pd.DatetimeIndex | None = None, series: pd.DataFrame | None = None):
        """prices: formato largo (symbol, date, open, high, low, close, volume, known_at)."""
        prices = prices.sort_values(["date", "symbol"])
        self.symbols = sorted(prices["symbol"].unique())

        def wide(col):
            return prices.pivot(index="date", columns="symbol", values=col).reindex(columns=self.symbols)

        self.open = wide("open")
        self.high = wide("high")
        self.low = wide("low")
        self.close = wide("close")
        self.volume = wide("volume")
        self.known_at = wide("known_at")
        self.dates = self.close.index
        actions = actions if actions is not None else pd.DataFrame(columns=["symbol", "date", "kind", "value", "known_at"])
        divs = actions[actions["kind"] == "dividend"]
        self.dividends = (
            divs.pivot_table(index="date", columns="symbol", values="value", aggfunc="sum")
            .reindex(index=self.dates, columns=self.symbols)
            .fillna(0.0)
        ) if len(divs) else pd.DataFrame(0.0, index=self.dates, columns=self.symbols)
        cal = calendar if calendar is not None else nyse_calendar(self.dates.min(), self.dates.max() + pd.Timedelta(days=14))
        self.calendar = pd.DatetimeIndex(sorted(set(cal) | set(self.dates)))
        self._known_ns = self.known_at.to_numpy(dtype="datetime64[ns]")
        # series que no se operan: {nombre: DataFrame(date, value, known_at)}
        self.series: dict[str, pd.DataFrame] = {}
        if series is not None and len(series):
            for name, g in series.groupby("name"):
                g = g.sort_values("date")
                self.series[name] = pd.DataFrame({"value": g["value"].to_numpy(),
                                                  "known_at": pd.to_datetime(g["known_at"]).to_numpy()},
                                                 index=pd.DatetimeIndex(g["date"]))

    # ------------------------------------------------------------------ construcción
    @classmethod
    def from_store(cls, store: MarketStore, symbols: list[str], start=None, end=None,
                   mode: str = "research", holdout_start: str | None = None,
                   recorded_as_of: pd.Timestamp | None = None,
                   series: list[str] | None = None) -> "Market":
        """mode='research' no deja cargar nada desde el inicio del periodo bloqueado."""
        if mode == "research" and holdout_start is not None:
            hs = pd.Timestamp(holdout_start)
            if end is None or pd.Timestamp(end) >= hs:
                end = hs - pd.Timedelta(days=1)
        prices = store.load_prices(symbols, start, end, recorded_as_of=recorded_as_of)
        if prices.empty:
            raise ValueError(f"No hay precios para {symbols} entre {start} y {end}")
        if mode == "research" and holdout_start is not None and prices["date"].max() >= pd.Timestamp(holdout_start):
            raise HoldoutError("Se han cargado datos del periodo bloqueado en modo investigación")
        actions = store.load_actions(symbols, start, end)
        ser = store.load_series(series or [], start, end)
        return cls(prices, actions, series=ser)

    # ------------------------------------------------------------------ uso del motor
    def view(self, as_of: pd.Timestamp) -> "DataView":
        return DataView(self, pd.Timestamp(as_of))

    def bar(self, d: pd.Timestamp, field: str = "close") -> pd.Series:
        return getattr(self, field).loc[d]

    def next_trading_day(self, d: pd.Timestamp) -> pd.Timestamp | None:
        i = self.calendar.searchsorted(pd.Timestamp(d), side="right")
        return self.calendar[i] if i < len(self.calendar) else None


class DataView:
    """Lo que una estrategia puede ver en el instante `as_of`. Nada más."""

    def __init__(self, market: Market, as_of: pd.Timestamp):
        self._m = market
        self.as_of = as_of
        # filas cuyo dato completo era conocido en as_of (en cualquier símbolo)
        n = int(market.dates.searchsorted(as_of.normalize() + pd.Timedelta(days=1)))
        # retrocede si la última barra aún no era pública (p. ej. decisión antes del cierre)
        while n > 0 and not (market._known_ns[n - 1] <= np.datetime64(as_of)).any():
            n -= 1
        self._n = n
        self._mask = market._known_ns[:n] <= np.datetime64(as_of)

    @property
    def today(self) -> pd.Timestamp | None:
        return self._m.dates[self._n - 1] if self._n else None

    @property
    def symbols(self) -> list[str]:
        return list(self._m.symbols)

    def history(self, field: str = "close", symbols: list[str] | None = None, lookback: int | None = None) -> pd.DataFrame:
        frame = getattr(self._m, field).iloc[: self._n]
        frame = frame.where(self._mask)
        if symbols is not None:
            frame = frame[symbols]
        if lookback is not None:
            frame = frame.iloc[-lookback:]
        return frame

    def series(self, name: str) -> pd.Series:
        """Serie no operable (VIX, tipos...) con solo los valores ya publicados en as_of."""
        df = self._m.series.get(name)
        if df is None:
            return pd.Series(dtype=float, name=name)
        ka = df["known_at"].to_numpy()
        if len(ka) and (ka[1:] >= ka[:-1]).all():  # caso normal: publicado en orden
            n = int(ka.searchsorted(np.datetime64(self.as_of), side="right"))
            return df["value"].iloc[:n].rename(name)
        return df.loc[ka <= np.datetime64(self.as_of), "value"].rename(name)

    def dividends(self, symbols: list[str] | None = None) -> pd.DataFrame:
        d = self._m.dividends.iloc[: self._n]
        return d[symbols] if symbols is not None else d

    def total_return_index(self, symbols: list[str] | None = None, lookback: int | None = None) -> pd.DataFrame:
        """Índice de rentabilidad total (dividendos reinvertidos el día ex) hasta as_of.
        Con `lookback`, solo los últimos N días (base 1 al principio de la ventana)."""
        close = self.history("close", symbols, lookback=lookback + 1 if lookback else None)
        div = self.dividends(symbols).reindex_like(close).fillna(0.0)
        prev = close.shift(1)
        r = (close + div) / prev - 1.0
        return (1.0 + r.fillna(0.0)).cumprod()

    def is_last_trading_day_of_week(self) -> bool:
        if self.today is None:
            return False
        nxt = self._m.next_trading_day(self.today)
        return nxt is None or nxt.isocalendar().week != self.today.isocalendar().week

    def is_last_trading_day_of_month(self) -> bool:
        if self.today is None:
            return False
        nxt = self._m.next_trading_day(self.today)
        return nxt is None or nxt.month != self.today.month
