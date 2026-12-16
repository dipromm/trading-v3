"""Paper == backtest.

Simula N días de paper trading tal y como ocurrirán de verdad: cada día se carga
SOLO lo que existía hasta ese día, se recupera el estado guardado en disco, se
procesa el día y se vuelve a guardar. El resultado tiene que coincidir con el
backtest de corrido sobre las mismas fechas.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from trader.engine.engine import Engine, State
from trader.market import Market


def paper_vs_backtest(cfg: dict, prices: pd.DataFrame, actions: pd.DataFrame, strategy_factory,
                      start, n_days: int = 20, series: pd.DataFrame | None = None, **engine_kw) -> dict:
    full = Market(prices, actions, series=series)
    start = pd.Timestamp(start)
    days = full.dates[full.dates >= start][:n_days]
    if len(days) < n_days:
        raise ValueError("No hay suficientes días para la prueba de paridad")
    # 1) backtest de corrido (calentamiento + los n días)
    bt = Engine(cfg, full, strategy_factory(), **engine_kw)
    bt.run(end=days[-1])
    bt_eq = bt.equity_frame()["equity"].loc[days]

    # 2) paper: calentamiento por backtest hasta el día anterior, luego día a día
    warm = Engine(cfg, full, strategy_factory(), **engine_kw)
    warm.run(end=days[0] - pd.Timedelta(days=1))
    with tempfile.TemporaryDirectory() as tmp:
        state_path = Path(tmp) / "state.json"
        warm.save_state(state_path)
        paper_eq = {}
        for d in days:
            known = prices[prices["date"] <= d]
            known_actions = actions[actions["date"] <= d] if len(actions) else actions
            known_series = series[series["date"] <= d] if series is not None and len(series) else None
            m = Market(known, known_actions, calendar=full.calendar, series=known_series)
            eng = Engine(cfg, m, strategy_factory(), state=State.from_json(state_path.read_text()), **engine_kw)
            eng.step(d)
            eng.save_state(state_path)
            paper_eq[d] = eng.equity_frame()["equity"].iloc[-1]
        final_state = state_path.read_text()
    paper = pd.Series(paper_eq)
    diff = (paper - bt_eq).abs().max()
    return {"days": len(days), "max_abs_diff": float(diff),
            "same_final_state": final_state == bt.state.to_json(),
            "ok": bool(diff < 1e-6 and final_state == bt.state.to_json())}
