"""Señales de la fase 2. Cada una: panel -> DataFrame (fechas x símbolos), donde un valor
más alto significa "mejor para comprar". Solo ventanas hacia atrás.

Primera tanda (solo precios, datos gratis):
- mom_12_1: momentum de 12 meses saltando el último (Jegadeesh y Titman).
- mom_fip: momentum "a poquitos" (Da, Gurun y Warachka): momentum + continuidad de la subida.
- mom_risk_adj: momentum dividido por su volatilidad (versión transversal del momentum
  escalado por volatilidad).
- high_52w: cercanía al máximo de 52 semanas (George y Hwang).
- rev_1m: reversión del último mes (Jegadeesh 1990).
- seasonality: rentabilidad media del mismo mes en los años 2 a 5 anteriores (Heston y Sadka).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.research.panel import Panel

M = 21  # días de mercado por mes


def mom_12_1(p: Panel) -> pd.DataFrame:
    return p.tri.shift(M) / p.tri.shift(12 * M) - 1.0


def _zscore_cs(df: pd.DataFrame) -> pd.DataFrame:
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)


def mom_fip(p: Panel) -> pd.DataFrame:
    """ID = signo(momentum) x (% días negativos - % días positivos) en la ventana 12-1.
    ID bajo = subida hecha a poquitos. Señal = z(momentum) + z(-ID)."""
    mom = mom_12_1(p)
    pos = (p.ret > 0).astype(float).where(p.ret.notna())
    neg = (p.ret < 0).astype(float).where(p.ret.notna())
    win = 11 * M
    pct_pos = pos.shift(M).rolling(win, min_periods=win // 2).mean()
    pct_neg = neg.shift(M).rolling(win, min_periods=win // 2).mean()
    id_ = np.sign(mom) * (pct_neg - pct_pos)
    return _zscore_cs(mom) + _zscore_cs(-id_)


def mom_risk_adj(p: Panel) -> pd.DataFrame:
    vol = p.ret.shift(M).rolling(11 * M, min_periods=5 * M).std()
    return mom_12_1(p) / vol


def high_52w(p: Panel) -> pd.DataFrame:
    return p.close / p.close.rolling(252, min_periods=200).max()


def rev_1m(p: Panel) -> pd.DataFrame:
    return -(p.tri / p.tri.shift(M) - 1.0)


def seasonality(p: Panel) -> pd.DataFrame:
    """Media de la rentabilidad del mes siguiente en los años 2 a 5 anteriores.
    En la fecha t (fin de mes m) mira los meses m+1 de hace 2..5 años: es decir, la
    rentabilidad entre t-k·252+... aproximada con desplazamientos de 252 días."""
    fwd_month = p.tri.shift(-M) / p.tri - 1.0  # rentabilidad del mes que empieza en cada día
    lags = [fwd_month.shift(k * 252) for k in range(2, 6)]
    # shift(k*252) con k>=2 solo usa datos de hace más de un año: sin fuga
    return sum(lags) / len(lags)


REGISTRY = {
    "mom_12_1": mom_12_1,
    "mom_fip": mom_fip,
    "mom_risk_adj": mom_risk_adj,
    "high_52w": high_52w,
    "rev_1m": rev_1m,
    "seasonality": seasonality,
}
