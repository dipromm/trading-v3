"""Radar de sucesos, versión mínima: noticias del mundo (GDELT) -> países y materias primas.

Hipótesis fijadas ANTES de ver resultados:
1. Países: cuando las noticias de un país mejoran de golpe (más cooperación y menos
   conflicto que en su último año), su bolsa va mejor el mes siguiente que la de los
   países cuyas noticias empeoran. El mercado tarda en digerir sucesos lejanos (atención
   limitada; Hong, Torous y Valkanov 2007 sobre difusión lenta entre mercados).
   puntuación_país = z(Goldstein 30 días) - z(cuota de conflicto 30 días), cada z frente
   a los 12 meses anteriores (días 31 a 395 hacia atrás) del propio país.
2. Petróleo: más conflicto de lo normal en los grandes productores (riesgo de suministro)
   -> USO, XLE y XOP mejor el mes siguiente.
3. Oro: más conflicto de lo normal en el mundo -> GLD mejor el mes siguiente.

Todo se calcula con filas cuyo `known_at` es anterior al cierre del día de decisión.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# país GDELT (FIPS) -> ETF de su bolsa
COUNTRY_ETF = {
    "AS": "EWA", "CA": "EWC", "GM": "EWG", "HK": "EWH", "JA": "EWJ", "MX": "EWW", "UK": "EWU", "SN": "EWS",
    "SP": "EWP", "IT": "EWI", "FR": "EWQ", "SZ": "EWL", "NL": "EWN", "SW": "EWD", "TW": "EWT", "KS": "EWY",
    "BR": "EWZ", "SF": "EZA", "CH": "FXI", "IN": "INDA", "ID": "EIDO", "TU": "TUR", "TH": "THD", "PL": "EPOL",
    "CI": "ECH", "RP": "EPHE", "MY": "EWM", "US": "SPY",
}
OIL_PRODUCERS = ["SA", "IR", "IZ", "KU", "AE", "LY", "NI", "VE", "RS", "QA", "AG", "MU"]
OIL_ETFS = ["USO", "XLE", "XOP"]
GOLD_ETFS = ["GLD"]
WINDOW, BASE_FROM, BASE_TO = 30, 31, 395
CLOSE_UTC = pd.Timedelta(hours=21, minutes=30)


def daily_matrix(raw: pd.DataFrame, field: str, until: pd.Timestamp | None = None) -> pd.DataFrame:
    """Matriz día x país de una columna, solo con lo conocido al cierre de cada día.

    Como cada fila se conoce como mucho 2,5 días después de su fecha, se indexa por el día
    de cierre en que ya era conocida (known_at <= día + 21:30 UTC)."""
    df = raw.copy()
    df["avail"] = (df["known_at"] - CLOSE_UTC).dt.ceil("D")
    if until is not None:
        df = df[df["avail"] <= until]
    return df.pivot_table(index="avail", columns="country", values=field, aggfunc="sum")


def country_scores(raw: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Puntuación diaria por país (fechas = `dates`). Usa solo datos conocidos cada día."""
    if raw.empty:
        return pd.DataFrame(index=dates)
    raw = raw.assign(gw_sum=raw["goldstein_w"] * raw["mentions"])
    days = pd.date_range(min(raw["date"].min(), dates.min()), dates.max(), freq="D")
    m = daily_matrix(raw, "mentions").reindex(days).fillna(0.0)
    c = daily_matrix(raw, "conflict_mentions").reindex(days).fillna(0.0)
    g = daily_matrix(raw, "gw_sum").reindex(days).fillna(0.0)
    m30, c30, g30 = (x.rolling(WINDOW, min_periods=WINDOW).sum() for x in (m, c, g))
    enough = m30 >= 200  # al menos 200 menciones en 30 días para fiarse
    gold = (g30 / m30).where(enough)
    conf = (c30 / m30).where(enough)

    def z(x):
        base = x.shift(BASE_FROM)
        roll = base.rolling(BASE_TO - BASE_FROM, min_periods=250)
        return (x - roll.mean()) / roll.std()

    score = (z(gold) - z(conf)).clip(-5, 5)
    conf_z = z(conf).clip(-5, 5)
    world_conf = (c30.sum(axis=1) / m30.sum(axis=1))
    wb = world_conf.shift(BASE_FROM).rolling(BASE_TO - BASE_FROM, min_periods=250)
    world_z = ((world_conf - wb.mean()) / wb.std()).clip(-5, 5)
    oil = conf_z.reindex(columns=OIL_PRODUCERS).mean(axis=1)
    out = score.copy()
    out["__oil_conflict__"] = oil
    out["__world_conflict__"] = world_z
    return out.reindex(dates, method="ffill", limit=5)


def etf_tilt(scores: pd.DataFrame) -> pd.DataFrame:
    """De la puntuación por país al empujón por ETF (unidades z, recortado a +-3)."""
    cols = {}
    for ctry, etf in COUNTRY_ETF.items():
        if ctry in scores:
            cols[etf] = scores[ctry]
    if "__oil_conflict__" in scores:
        for e in OIL_ETFS:
            cols[e] = scores["__oil_conflict__"]
    if "__world_conflict__" in scores:
        for e in GOLD_ETFS:
            cols[e] = scores["__world_conflict__"]
    return pd.DataFrame(cols, index=scores.index).clip(-3, 3)


def monthly_ic(signal: pd.DataFrame, tri: pd.DataFrame, month_ends: pd.DatetimeIndex) -> pd.Series:
    """IC de Spearman entre la señal a fin de mes y la rentabilidad total del mes siguiente."""
    fwd = tri.reindex(month_ends).pct_change().shift(-1)
    out = {}
    for d in month_ends[:-1]:
        s, r = signal.loc[d], fwd.loc[d]
        ok = s.notna() & r.notna()
        if ok.sum() >= 8:
            out[d] = s[ok].rank().corr(r[ok].rank())
    return pd.Series(out, dtype=float)


def placebo_p(signal: pd.DataFrame, tri: pd.DataFrame, month_ends: pd.DatetimeIndex, n: int = 200,
              seed: int = 0) -> float:
    """Probabilidad de sacar un IC medio igual o mejor barajando qué país es cuál."""
    real = monthly_ic(signal, tri, month_ends).mean()
    rng = np.random.default_rng(seed)
    cols = list(signal.columns)
    hits = 0
    for _ in range(n):
        perm = signal.copy()
        perm.columns = list(rng.permutation(cols))
        perm = perm[cols]
        if monthly_ic(perm, tri, month_ends).mean() >= real:
            hits += 1
    return (hits + 1) / (n + 1)
