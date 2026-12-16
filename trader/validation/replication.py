"""Réplica de SPY: el motor, sin costes ni impuestos, tiene que dar lo mismo que
la rentabilidad total publicada (adj close de Yahoo), con un error menor de 0,5 %
al año. Si no, el motor o los datos están mal y ningún número vale."""
from __future__ import annotations

import pandas as pd

from trader.engine.costs import CostModel
from trader.engine.engine import Engine
from trader.market import Market
from trader.metrics import cagr
from trader.strategies.benchmarks import BuyHold


def replicate(cfg: dict, market: Market, reference: pd.Series, symbol: str = "SPY",
              reinvest_tol: float = 0.0) -> dict:
    """reference: serie de precios ajustados (rentabilidad total) del mismo periodo."""
    cfg = {**cfg, "tax": {**cfg["tax"], "dividend_withholding": 0.0},
           "engine": {**cfg["engine"], "min_trade_value": 0.0}}
    eng = Engine(cfg, market, BuyHold(symbol, reinvest_tol=reinvest_tol), costs=CostModel.zero(), tax_enabled=False)
    eq = eng.run()["equity"]
    # el motor compra en la apertura del día 2: se compara desde ese cierre
    eq = eq.iloc[1:]
    ref = reference.reindex(eq.index).dropna()
    eq = eq.reindex(ref.index)
    own_tri = market.view(pd.Timestamp(eq.index[-1]) + pd.Timedelta(hours=23)).total_return_index([symbol])[symbol]
    own_tri = own_tri.reindex(ref.index)
    out = {
        "engine_cagr": cagr(eq), "reference_cagr": cagr(ref), "own_tri_cagr": cagr(own_tri),
        "tracking_error_per_year": abs(cagr(eq) - cagr(ref)),
        "own_tri_error_per_year": abs(cagr(own_tri) - cagr(ref)),
        "start": str(eq.index[0].date()), "end": str(eq.index[-1].date()),
    }
    out["ok"] = out["tracking_error_per_year"] < 0.005
    return out
