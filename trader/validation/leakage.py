"""Test anti-fuga por fuerza bruta.

Para varias fechas t: se calcula la decisión de la estrategia con los datos reales,
y otra vez con todo lo posterior a t sustituido por basura aleatoria. Si alguna
decisión cambia, la estrategia está usando el futuro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.market import Market
from trader.store import decision_time


def _corrupt_after(m: Market, t: pd.Timestamp, rng: np.random.Generator) -> Market:
    c = Market.__new__(Market)
    c.__dict__.update(m.__dict__)
    future = m.dates > t
    for name in ("open", "high", "low", "close", "volume"):
        f = getattr(m, name).copy()
        noise = rng.lognormal(0, 0.5, size=f.loc[future].shape)
        f.loc[future] = f.loc[future].to_numpy() * noise
        setattr(c, name, f)
    d = m.dividends.copy()
    d.loc[future] = rng.uniform(0, 5, size=d.loc[future].shape)
    c.dividends = d
    cutoff = np.datetime64(decision_time(t))
    c.series = {}
    for name, df in m.series.items():
        df = df.copy()
        fut = df["known_at"].to_numpy() > cutoff
        df.loc[fut, "value"] = df.loc[fut, "value"].to_numpy() * rng.lognormal(0, 0.5, size=int(fut.sum()))
        c.series[name] = df
    return c


def check_no_lookahead(strategy_factory, market: Market, n_dates: int = 20, seed: int = 0,
                       portfolio: dict | None = None) -> list[dict]:
    """Devuelve la lista de fechas donde la decisión cambió (vacía = sin fuga)."""
    rng = np.random.default_rng(seed)
    pf = portfolio or {"equity": 1.0, "cash": 1.0, "holdings": {}, "weights": {}}
    candidates = market.dates[len(market.dates) // 10: -1]
    dates = sorted(rng.choice(candidates, size=min(n_dates, len(candidates)), replace=False))
    problems = []
    for t in dates:
        t = pd.Timestamp(t)
        real = strategy_factory().target_weights(market.view(decision_time(t)), pf)
        fake_m = _corrupt_after(market, t, rng)
        fake = strategy_factory().target_weights(fake_m.view(decision_time(t)), pf)
        if not _same(real, fake):
            problems.append({"date": t, "real": real, "with_fake_future": fake})
    return problems


def _same(a, b, tol=1e-12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    keys = set(a) | set(b)
    return all(abs(a.get(k, 0.0) - b.get(k, 0.0)) <= tol for k in keys)
