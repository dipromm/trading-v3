"""Motor único: el mismo código hace el backtest y el paper trading.

Ciclo de un día de negociación D (`Engine.step(D)`):
  1. Ejecuta en la apertura de D las órdenes decididas tras el cierre anterior.
  2. Abona dividendos con fecha ex D (netos de retención).
  3. Si D es el primer día del año, liquida los impuestos del año anterior.
  4. Valora la cartera al cierre de D y guarda la fila de patrimonio.
  5. Pide a la estrategia los pesos objetivo con una vista que solo ve lo conocido
     a las 22:00 UTC de D, y prepara las órdenes para la apertura siguiente.

El backtest es llamar a `step` para cada día. El paper es llamar a `step` cada día
real con el estado guardado en disco. Como el camino es idéntico, paper == backtest
(lo comprueba validation/parity.py).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from trader.engine.costs import CostModel
from trader.engine.tax import settle_year
from trader.market import Market
from trader.store import decision_time


@dataclass
class Lot:
    date: str
    shares: float
    cost: float  # precio por acción, comisión incluida


@dataclass
class State:
    cash: float
    lots: dict[str, list[Lot]] = field(default_factory=dict)
    pending: dict[str, float] = field(default_factory=dict)   # símbolo -> acciones (+compra, -venta)
    pending_ref: dict[str, float] = field(default_factory=dict)  # precio de referencia al decidir
    last_date: str | None = None
    year: int | None = None
    realized_by_year: dict[str, float] = field(default_factory=dict)
    div_gross_by_year: dict[str, float] = field(default_factory=dict)
    withheld_by_year: dict[str, float] = field(default_factory=dict)
    loss_carry: list[list] = field(default_factory=list)
    interest_by_year: dict[str, float] = field(default_factory=dict)
    wash_block: dict[str, str] = field(default_factory=dict)  # símbolo -> bloqueado hasta (fecha)
    last_close: dict[str, float] = field(default_factory=dict)
    totals: dict[str, float] = field(default_factory=lambda: {"commission": 0.0, "slippage": 0.0,
                                                                "tax": 0.0, "traded_value": 0.0,
                                                                "dividends_net": 0.0, "interest": 0.0})

    def shares(self, sym: str) -> float:
        return math.fsum(l.shares for l in self.lots.get(sym, []))

    def holdings(self) -> dict[str, float]:
        return {s: self.shares(s) for s in self.lots if self.shares(s) > 1e-12}

    # ---------------------------------------------------------------- persistencia
    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps(d, sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "State":
        d = json.loads(s)
        d["lots"] = {k: [Lot(**l) for l in v] for k, v in d["lots"].items()}
        return cls(**d)


class Engine:
    def __init__(self, cfg: dict, market: Market, strategy, state: State | None = None,
                 costs: CostModel | None = None, tax_enabled: bool | None = None,
                 recorder=None):
        self.cfg = cfg
        self.m = market
        self.strategy = strategy
        self.costs = costs or CostModel(cfg)
        self.tax_enabled = cfg["tax"]["enabled"] if tax_enabled is None else tax_enabled
        self.state = state or State(cash=float(cfg["engine"]["initial_cash"]))
        self.fractional = bool(cfg["engine"]["fractional_shares"])
        self.min_trade = float(cfg["engine"]["min_trade_value"])
        self.withholding = float(cfg["tax"]["dividend_withholding"])
        self.wash_days = int(cfg["tax"]["wash_rule_days"])
        self.rate_series = cfg["engine"].get("cash_rate_series")
        self.rate_spread = float(cfg["engine"].get("cash_rate_spread", 0.0))
        self.recorder = recorder  # objeto con .equity(row) .fill(row) .decision(row); opcional
        self.equity_rows: list[dict] = []
        self.fills: list[dict] = []
        self.decisions: list[dict] = []

    # ================================================================ bucle
    def run(self, start=None, end=None) -> pd.DataFrame:
        dates = self.m.dates
        if start is not None:
            dates = dates[dates >= pd.Timestamp(start)]
        if end is not None:
            dates = dates[dates <= pd.Timestamp(end)]
        for d in dates:
            self.step(d)
        return self.equity_frame()

    def step(self, d: pd.Timestamp) -> None:
        d = pd.Timestamp(d)
        st = self.state
        if st.last_date is not None and d <= pd.Timestamp(st.last_date):
            raise ValueError(f"El día {d.date()} ya está procesado (último: {st.last_date})")
        if st.year is not None and d.year != st.year and self.tax_enabled:
            self._settle_taxes(st.year, d)
        st.year = d.year
        self._accrue_interest(d)
        self._execute_pending(d)
        self._credit_dividends(d)
        equity = self._mark(d)
        self._decide(d, equity)
        st.last_date = str(d.date())

    # ================================================================ pasos
    def _execute_pending(self, d: pd.Timestamp) -> None:
        st = self.state
        if not st.pending:
            return
        opens = self.m.open.loc[d] if d in self.m.open.index else pd.Series(dtype=float)
        orders = st.pending
        st.pending, st.pending_ref = {}, {}
        # ventas primero, para tener caja para las compras
        for sym in sorted(orders, key=lambda s: (orders[s] > 0, s)):
            qty = float(orders[sym])
            px = float(opens.get(sym, float("nan")))
            if not (px == px) or px <= 0:  # sin precio: la orden caduca
                self._log_fill(d, sym, 0.0, float("nan"), 0.0, "sin_precio")
                continue
            side = 1 if qty > 0 else -1
            fill = self.costs.fill_price(px, side)
            if side > 0:
                # escalar si no hay caja suficiente
                comm = self.costs.commission(qty, fill)
                need = qty * fill + comm
                if need > st.cash:
                    qty = max((st.cash - self.costs.cmin) / (fill * (1 + self.costs.cmax_pct)), 0.0)
                    if not self.fractional:
                        qty = math.floor(qty)
                    if qty * fill < self.min_trade:
                        self._log_fill(d, sym, 0.0, fill, 0.0, "sin_caja")
                        continue
                    comm = self.costs.commission(qty, fill)
                st.cash -= qty * fill + comm
                st.lots.setdefault(sym, []).append(Lot(str(d.date()), qty, fill + comm / qty))
            else:
                qty = -min(-qty, st.shares(sym))
                if qty == 0:
                    continue
                comm = self.costs.commission(qty, fill)
                st.cash += -qty * fill - comm
                self._realize(sym, -qty, fill - comm / (-qty), d)
            st.totals["commission"] += comm
            st.totals["slippage"] += abs(qty) * abs(fill - px)
            st.totals["traded_value"] += abs(qty) * fill
            self._log_fill(d, sym, qty, fill, comm, "ok")

    def _realize(self, sym: str, qty: float, net_price: float, d: pd.Timestamp) -> None:
        st = self.state
        lots = st.lots.get(sym, [])
        pnl, left = 0.0, qty
        while left > 1e-12 and lots:
            lot = lots[0]
            take = min(lot.shares, left)
            pnl += take * (net_price - lot.cost)
            lot.shares -= take
            left -= take
            if lot.shares <= 1e-12:
                lots.pop(0)
        if not lots:
            st.lots.pop(sym, None)
        y = str(d.year)
        st.realized_by_year[y] = st.realized_by_year.get(y, 0.0) + pnl
        if pnl < 0 and self.wash_days > 0:
            st.wash_block[sym] = str((d + pd.Timedelta(days=self.wash_days)).date())
        # TODO(fase 2): si hubo compras del mismo valor en los 2 meses previos a una venta
        # con pérdida, esa pérdida no computa hasta vender esas acciones.

    def _accrue_interest(self, d: pd.Timestamp) -> None:
        """Intereses de la caja desde el último día procesado, al tipo de las letras del
        Tesoro a 3 meses conocido entonces, menos el margen del bróker."""
        st = self.state
        if st.last_date is None or st.cash <= 0 or not self.rate_series:
            return
        ser = self.m.series.get(self.rate_series)
        if ser is None or ser.empty:
            return
        prev = pd.Timestamp(st.last_date)
        known = ser[ser["known_at"] <= np.datetime64(decision_time(prev))]
        if known.empty:
            return
        rate = max(float(known["value"].iloc[-1]) / 100.0 - self.rate_spread, 0.0)
        interest = float(st.cash * rate * (d - prev).days / 365.0)
        st.cash += interest
        st.totals["interest"] += interest
        y = str(d.year)
        st.interest_by_year[y] = st.interest_by_year.get(y, 0.0) + interest

    def _credit_dividends(self, d: pd.Timestamp) -> None:
        st = self.state
        if d not in self.m.dividends.index:
            return
        row = self.m.dividends.loc[d]
        y = str(d.year)
        for sym, sh in sorted(st.holdings().items()):
            dps = float(row.get(sym, 0.0) or 0.0)
            if dps <= 0:
                continue
            gross = float(sh * dps)
            wh = gross * self.withholding if self.tax_enabled else 0.0
            st.cash += gross - wh
            st.totals["dividends_net"] += gross - wh
            st.div_gross_by_year[y] = st.div_gross_by_year.get(y, 0.0) + gross
            st.withheld_by_year[y] = st.withheld_by_year.get(y, 0.0) + wh

    def _settle_taxes(self, year: int, d: pd.Timestamp) -> None:
        st = self.state
        y = str(year)
        horizon = int(self.cfg["tax"]["loss_carryforward_years"])
        st.loss_carry = [c for c in st.loss_carry if year - int(c[0]) <= horizon]
        income = st.div_gross_by_year.get(y, 0.0) + st.interest_by_year.get(y, 0.0)
        tax, carry, detail = settle_year(st.realized_by_year.get(y, 0.0), income,
                                         st.withheld_by_year.get(y, 0.0), st.loss_carry, self.cfg)
        if detail["new_loss"] > 0:
            carry.append([year, detail["new_loss"]])
        st.loss_carry = carry
        st.cash -= float(tax)
        st.totals["tax"] += tax
        self._log_fill(d, "TAX", 0.0, 0.0, tax, f"impuestos_{year}")

    def _mark(self, d: pd.Timestamp) -> float:
        st = self.state
        closes = self.m.close.loc[d]
        value = 0.0
        st.cash = float(st.cash)
        for sym, sh in sorted(st.holdings().items()):
            px = closes.get(sym, float("nan"))
            if px == px:
                st.last_close[sym] = float(px)
            value += sh * st.last_close.get(sym, 0.0)
        equity = st.cash + value
        row = {"date": d, "equity": equity, "cash": st.cash, "invested": value,
               "exposure": value / equity if equity > 0 else 0.0}
        self.equity_rows.append(row)
        if self.recorder:
            self.recorder.equity(row)
        return equity

    def _decide(self, d: pd.Timestamp, equity: float) -> None:
        st = self.state
        view = self.m.view(decision_time(d))
        target = self.strategy.target_weights(view, self._portfolio_snapshot(equity))
        if target is None:
            return
        target = {k: float(v) for k, v in target.items() if v and v > 0}
        gross = sum(target.values())
        if gross > 1.0 + 1e-9:
            raise ValueError(f"Pesos objetivo suman {gross:.3f} > 1: sin apalancamiento")
        self.decisions.append({"date": d, "target": dict(target)})
        if self.recorder:
            self.recorder.decision({"date": d, "target": json.dumps(target, sort_keys=True)})
        closes = self.m.close.loc[d]
        orders: dict[str, float] = {}
        for sym in sorted(set(target) | set(st.holdings())):
            px = float(st.last_close.get(sym) or closes.get(sym, float("nan")))
            if not (px == px) or px <= 0:
                continue
            want = target.get(sym, 0.0) * equity / px
            have = st.shares(sym)
            block = st.wash_block.get(sym)
            if block and pd.Timestamp(block) >= d and want > have:
                want = have  # regla de los dos meses: no recomprar
            delta = want - have
            if not self.fractional:
                delta = math.floor(delta) if delta > 0 else -math.floor(-delta)
                if want == 0:
                    delta = -have
            if abs(delta) * px < self.min_trade and not (want == 0 and have > 0):
                continue
            if abs(delta) > 1e-12:
                orders[sym] = float(delta)
                st.pending_ref[sym] = float(px)
        st.wash_block = {k: v for k, v in st.wash_block.items() if pd.Timestamp(v) >= d}
        st.pending = orders

    def _portfolio_snapshot(self, equity: float) -> dict:
        st = self.state
        return {"equity": equity, "cash": st.cash, "holdings": st.holdings(),
                "weights": {s: sh * st.last_close.get(s, 0.0) / equity for s, sh in st.holdings().items()} if equity > 0 else {}}

    def _log_fill(self, d, sym, qty, price, comm, status) -> None:
        row = {"date": d, "symbol": sym, "shares": qty, "price": price, "commission": comm, "status": status}
        self.fills.append(row)
        if self.recorder:
            self.recorder.fill(row)

    # ================================================================ salida
    def equity_frame(self) -> pd.DataFrame:
        if not self.equity_rows:
            return pd.DataFrame(columns=["equity"])
        return pd.DataFrame(self.equity_rows).set_index("date")

    def save_state(self, path: str | Path) -> None:
        Path(path).write_text(self.state.to_json(), encoding="utf-8")

    @staticmethod
    def load_state(path: str | Path) -> State:
        return State.from_json(Path(path).read_text(encoding="utf-8"))
