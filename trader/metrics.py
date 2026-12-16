"""Métricas de rendimiento."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def cagr(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else 0.0


def sharpe(r: pd.Series, rf: float = 0.0) -> float:
    r = r - rf / TRADING_DAYS
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def summary(equity: pd.Series, totals: dict | None = None) -> dict:
    r = returns(equity)
    out = {
        "start": str(equity.index[0].date()), "end": str(equity.index[-1].date()),
        "final_equity": float(equity.iloc[-1]),
        "cagr": cagr(equity), "vol": float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r), "max_drawdown": max_drawdown(equity),
        "n_days": int(len(equity)),
    }
    if totals:
        years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
        avg_eq = float(equity.mean())
        out.update({
            "commission": totals.get("commission", 0.0), "slippage": totals.get("slippage", 0.0),
            "tax": totals.get("tax", 0.0),
            "turnover_per_year": totals.get("traded_value", 0.0) / avg_eq / years / 2,
        })
    return out


def compare(strategy: pd.Series, benchmark: pd.Series) -> dict:
    a, b = strategy.align(benchmark, join="inner")
    return {"excess_cagr": cagr(a) - cagr(b),
            "sharpe_diff": sharpe(returns(a)) - sharpe(returns(b)),
            "mdd_ratio": max_drawdown(a) / max_drawdown(b) if max_drawdown(b) else float("nan")}
