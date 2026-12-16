"""Examen de una señal (criterios de la fase 2 del plan v3).

En cada fin de mes t, dentro del universo negociable de ese día:
- rentabilidad futura = del cierre de t+1 al cierre de t+1+h (h = 21 días): se deja
  un día para ejecutar, así nunca se usa el cierre del propio día de la decisión;
- IC = correlación de rangos (Spearman) entre la señal y esa rentabilidad.

Pasa si: IC medio > 0,02 con t > 3; el quintil alto bate al bajo en al menos 2 de cada
3 años y en las dos mitades; sigue positivo con el doble de costes; y correlación con
las señales ya aceptadas < 0,5. Además se mide una cartera de 10 acciones (poco capital).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from trader.research.panel import Panel


def month_ends(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(dates, index=dates)
    return pd.DatetimeIndex(s.groupby(dates.to_period("M")).max().values)


def forward_returns(p: Panel, h: int = 21) -> pd.DataFrame:
    return p.tri.shift(-(h + 1)) / p.tri.shift(-1) - 1.0


def evaluate(signal: pd.DataFrame, p: Panel, start=None, end=None, h: int = 21,
             cost_bps: float = 10.0, top_n: int = 10, min_names: int = 50) -> dict:
    fwd = forward_returns(p, h)
    dates = month_ends(p.dates)
    if start:
        dates = dates[dates >= pd.Timestamp(start)]
    if end:
        dates = dates[dates <= pd.Timestamp(end)]
    dates = dates[dates <= p.dates[-(h + 2)]]  # que exista la rentabilidad futura
    rows, prev_q5, prev_top = [], set(), set()
    for t in dates:
        u = p.universe.loc[t]
        s = signal.loc[t][u].dropna()
        f = fwd.loc[t][s.index]
        ok = f.notna()
        s, f = s[ok], f[ok]
        if len(s) < min_names:
            continue
        ic = s.rank().corr(f.rank())
        q = pd.qcut(s.rank(method="first"), 5, labels=False)
        q5 = set(s.index[q == 4])
        top = set(s.sort_values(ascending=False).index[:top_n])
        turn_q5 = 1.0 - len(q5 & prev_q5) / len(q5) if prev_q5 else 1.0
        turn_top = 1.0 - len(top & prev_top) / len(top) if prev_top else 1.0
        prev_q5, prev_top = q5, top
        rows.append({
            "date": t, "n": len(s), "ic": ic,
            "q1": f[q == 0].mean(), "q5": f[q == 4].mean(), "all": f.mean(),
            "top": f[list(top)].mean(), "turn_q5": turn_q5, "turn_top": turn_top,
        })
    if not rows:
        raise ValueError(f"Ninguna fecha con al menos {min_names} acciones en el universo")
    df = pd.DataFrame(rows).set_index("date")
    c = cost_bps / 1e4
    df["spread"] = df["q5"] - df["q1"]
    # coste de rotar el quintil alto (compra + venta de lo que cambia), y el doble
    df["q5_net"] = df["q5"] - df["turn_q5"] * 2 * c
    df["q5_net_2x"] = df["q5"] - df["turn_q5"] * 4 * c
    df["top_excess_net"] = df["top"] - df["all"] - df["turn_top"] * 2 * c

    n = len(df)
    ic_mean, ic_sd = df["ic"].mean(), df["ic"].std(ddof=1)
    by_year = df.groupby(df.index.year)["spread"].mean()
    half = df.index[n // 2]
    first, second = df.loc[:half, "spread"].mean(), df.loc[half:, "spread"].mean()

    def ann(x: pd.Series) -> float:
        return float((1 + x).prod() ** (12 / len(x)) - 1) if len(x) else float("nan")

    out = {
        "months": n, "avg_names": float(df["n"].mean()),
        "ic_mean": float(ic_mean), "ic_t": float(ic_mean / ic_sd * math.sqrt(n)) if ic_sd > 1e-12 else math.copysign(math.inf, ic_mean),
        "spread_ann": ann(df["spread"]),
        "years_q5_beats_q1": float((by_year > 0).mean()),
        "spread_first_half": float(first), "spread_second_half": float(second),
        "q5_net_ann": ann(df["q5_net"]), "q5_net_2x_ann": ann(df["q5_net_2x"]),
        "universe_ann": ann(df["all"]),
        "top10_excess_net_ann": float(df["top_excess_net"].mean() * 12),
        "turnover_q5_month": float(df["turn_q5"].iloc[1:].mean()),
        "turnover_top10_month": float(df["turn_top"].iloc[1:].mean()),
    }
    out["pass_ic"] = out["ic_mean"] > 0.02 and out["ic_t"] > 3
    out["pass_years"] = out["years_q5_beats_q1"] >= 2 / 3 and first > 0 and second > 0
    out["pass_costs"] = out["q5_net_2x_ann"] > out["universe_ann"]
    out["detail"] = df
    return out


def signal_correlation(a: pd.DataFrame, b: pd.DataFrame, p: Panel, dates=None, min_names: int = 50) -> float:
    """Correlación de rangos media, por fecha, entre dos señales dentro del universo."""
    dates = dates if dates is not None else month_ends(p.dates)[12:]
    cs = []
    for t in dates:
        u = p.universe.loc[t]
        x, y = a.loc[t][u], b.loc[t][u]
        ok = x.notna() & y.notna()
        if ok.sum() >= min_names:
            cs.append(x[ok].rank().corr(y[ok].rank()))
    return float(np.nanmean(cs)) if cs else float("nan")
