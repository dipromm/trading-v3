"""Listones 1 a 3 del plan: lo que el sistema tiene que batir.

1. BuyHold("SPY"): comprar el índice y aguantar.
2. TrendFilter("SPY"): SPY con una regla simple de tendencia (media de 10 meses).
   Es el sustituto barato del Conspiranoico v2: si en la fase 1 el motor de riesgo
   no la bate, nos quedamos con esta.
3. EqualWeight(["MTUM", "QUAL"]): ETF de factores a partes iguales, rebalanceo mensual.
"""
from __future__ import annotations

from trader.market import DataView
from trader.strategies.base import drift_exceeds


class BuyHold:
    """Invierte todo en un símbolo y reinvierte la caja (dividendos) cuando se acumula."""

    def __init__(self, symbol: str = "SPY", cash_buffer: float = 0.0, reinvest_tol: float = 0.01):
        self.symbol = symbol
        self.cash_buffer = cash_buffer
        self.reinvest_tol = reinvest_tol
        self.name = f"buy_hold_{symbol}"

    def params(self) -> dict:
        return {"symbol": self.symbol, "cash_buffer": self.cash_buffer, "reinvest_tol": self.reinvest_tol}

    def target_weights(self, view: DataView, portfolio: dict):
        target = {self.symbol: 1.0 - self.cash_buffer}
        px = view.history("close", [self.symbol], lookback=1)
        if px.empty or px.iloc[-1].isna().all():
            return None
        if not portfolio["holdings"] or drift_exceeds(portfolio, target, self.reinvest_tol):
            return target
        return None


class TrendFilter:
    """100 % en el símbolo si su precio (rentabilidad total) está sobre su media de
    `months` meses al cierre de mes; si no, 100 % en caja. Se revisa a fin de mes."""

    def __init__(self, symbol: str = "SPY", months: int = 10):
        self.symbol = symbol
        self.months = months
        self.name = f"trend_{symbol}_{months}m"

    def params(self) -> dict:
        return {"symbol": self.symbol, "months": self.months}

    def target_weights(self, view: DataView, portfolio: dict):
        if not view.is_last_trading_day_of_month():
            return None
        tri = view.total_return_index([self.symbol])[self.symbol].dropna()
        monthly = tri.resample("ME").last()
        if len(monthly) < self.months:
            return None
        sma = monthly.iloc[-self.months:].mean()
        on = monthly.iloc[-1] > sma
        target = {self.symbol: 1.0} if on else {}
        if drift_exceeds(portfolio, target, 0.02):
            return target
        return None


class EqualWeight:
    """Pesos iguales entre los símbolos disponibles; rebalanceo mensual."""

    def __init__(self, symbols: list[str], tol: float = 0.0):
        self.symbols = list(symbols)
        self.tol = tol
        self.name = "equal_weight_" + "_".join(self.symbols)

    def params(self) -> dict:
        return {"symbols": self.symbols, "tol": self.tol}

    def target_weights(self, view: DataView, portfolio: dict):
        last = view.history("close", self.symbols, lookback=1)
        if last.empty:
            return None
        live = [s for s in self.symbols if last[s].notna().iloc[-1]]
        if not live:
            return None
        target = {s: 1.0 / len(live) for s in live}
        if not portfolio["holdings"]:
            return target
        if view.is_last_trading_day_of_month() and drift_exceeds(portfolio, target, self.tol):
            return target
        return None
