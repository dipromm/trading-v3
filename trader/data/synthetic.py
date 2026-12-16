"""Datos sintéticos para tests (la nube no llega a Yahoo)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.store import bar_known_at


def make_prices(symbols=("SPY", "MTUM", "QUAL"), start="2015-01-01", end="2016-12-31", seed=0,
                drift=0.0003, vol=0.01, div_every=63, div_yield=0.004):
    """Paseo aleatorio con aperturas, cierres y dividendos trimestrales."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    rows, acts = [], []
    for k, sym in enumerate(symbols):
        px = 100.0 + 10 * k
        for i, d in enumerate(dates):
            gap = rng.normal(0, vol / 3)
            o = px * (1 + gap)
            c = o * (1 + rng.normal(drift, vol))
            div = 0.0
            if div_every and i > 0 and i % div_every == 0:
                div = round(px * div_yield, 4)
                acts.append({"symbol": sym, "date": d, "kind": "dividend", "value": div})
                o -= div
                c -= div
            rows.append({"symbol": sym, "date": d, "open": o, "high": max(o, c) * 1.002,
                         "low": min(o, c) * 0.998, "close": c, "volume": 1e6})
            px = c
    prices = pd.DataFrame(rows)
    prices["known_at"] = prices["date"].map(bar_known_at)
    actions = pd.DataFrame(acts, columns=["symbol", "date", "kind", "value"])
    if len(actions):
        actions["known_at"] = actions["date"] + pd.Timedelta(hours=13)
    else:
        actions["known_at"] = pd.Series(dtype="datetime64[ns]")
    return prices, actions


def make_series(start="2015-01-01", end="2016-12-31", seed=1):
    """VIX, VIX3M, letras del Tesoro y diferencial de crédito inventados."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    vix = np.clip(18 + np.cumsum(rng.normal(0, 0.8, n)) * 0.3, 9, 80)
    vix3m = vix + rng.normal(1.0, 1.5, n)
    irx = np.clip(2 + np.cumsum(rng.normal(0, 0.02, n)), 0, 8)
    baa = np.clip(2.5 + np.cumsum(rng.normal(0, 0.02, n)), 1, 7)
    rows = []
    for name, vals, lag in (("^VIX", vix, 0), ("^VIX3M", vix3m, 0), ("^IRX", irx, 0), ("BAA10Y", baa, 1)):
        for d, v in zip(dates, vals):
            known = (d + pd.offsets.BDay(lag)) if lag else d
            rows.append({"name": name, "date": d, "value": float(v),
                         "known_at": bar_known_at(known)})
    return pd.DataFrame(rows)
