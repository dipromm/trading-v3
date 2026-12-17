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


# ============================================================================ segunda tanda
def _event_matrix(p: Panel, events: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Coloca cada evento en el primer día de mercado en que ya era público y suma por
    (día, símbolo). Devuelve fechas x símbolos con 0 donde no hay eventos."""
    out = pd.DataFrame(0.0, index=p.dates, columns=p.close.columns)
    if events.empty:
        return out
    ev = events[events["symbol"].isin(out.columns) & events["known_at"].notna()].copy()
    # día efectivo: primer día del panel cuya decisión (22:00 UTC) es posterior a known_at
    eff_day = ev["known_at"].dt.normalize()
    late = ev["known_at"] > eff_day + pd.Timedelta(hours=22)
    eff_day = eff_day + pd.to_timedelta(late.astype(int), unit="D")
    pos = p.dates.searchsorted(eff_day.values, side="left")
    ev = ev.assign(_pos=pos)
    ev = ev[ev["_pos"] < len(p.dates)]
    agg = ev.groupby(["_pos", "symbol"])[value_col].sum()
    for (i, sym), v in agg.items():
        out.iat[i, out.columns.get_loc(sym)] += v
    return out


def _from_first_event(p: Panel, events: pd.DataFrame, sig: pd.DataFrame) -> pd.DataFrame:
    """NaN antes de que exista ningún evento publicado: sin datos no es lo mismo que 0
    (y así la señal no depende de si el futuro trae datos)."""
    k = events["known_at"].dropna()
    if k.empty:
        return sig * np.nan
    first = k.min()
    decision = p.dates + pd.Timedelta(hours=22)
    return sig.where(pd.Series(decision >= first, index=p.dates), axis=0)


def mark_routine(trades: pd.DataFrame) -> pd.Series:
    """Cohen, Malloy y Pomorski (2012): un directivo es "rutinario" si operó en el mismo
    mes natural en cada uno de los 3 años anteriores. Solo cuenta operaciones pasadas que
    ya eran públicas cuando se publicó esta (hay presentaciones con años de retraso)."""
    t = trades[["owner_cik", "trans_date"]].copy()
    t["ym"] = t["trans_date"].dt.year * 12 + t["trans_date"].dt.month
    known = trades["known_at"] if "known_at" in trades else pd.Series(pd.Timestamp.min, index=trades.index)
    t["known_at"] = known
    first = t.groupby(["owner_cik", "ym"])["known_at"].min().to_dict()
    out = []
    for o, ym, k in zip(t["owner_cik"], t["ym"], t["known_at"]):
        ok = True
        for j in (1, 2, 3):
            f = first.get((o, ym - 12 * j))
            if f is None or pd.isna(f) or (pd.notna(k) and f > k):
                ok = False
                break
        out.append(ok)
    return pd.Series(out, index=trades.index)


def insider_buys(p: Panel, window: int = 63, min_value: float = 10_000) -> pd.DataFrame:
    """Compradores distintos en mercado abierto (no rutinarios) en los últimos 3 meses.
    Un directivo ejecutivo (officer) cuenta 1,5."""
    ins = p.extras.get("insiders")
    if ins is None or ins.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    routine = mark_routine(ins)
    buys = ins[(ins["code"] == "P") & (ins["value"] >= min_value) & ~routine].copy()
    # un comprador por (símbolo, día de presentación)
    buys = buys.drop_duplicates(["symbol", "owner_cik", "filing_date"])
    buys["w"] = np.where(buys["is_officer"], 1.5, 1.0)
    daily = _event_matrix(p, buys, "w")
    # redondeo: la suma móvil arrastra restos de coma flotante que dependen de la historia
    score = daily.rolling(window, min_periods=1).sum().round(6)
    return _from_first_event(p, ins, score.where(p.close.notna()))


def insider_net(p: Panel, window: int = 126) -> pd.DataFrame:
    """Compras menos ventas (en dólares, escala log) en 6 meses: para la lista negra."""
    ins = p.extras.get("insiders")
    if ins is None or ins.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    t = ins.copy()
    t["signed"] = np.where(t["code"] == "P", 1.0, -1.0) * t["value"].abs().fillna(0.0)
    daily = _event_matrix(p, t, "signed")
    net = daily.rolling(window, min_periods=1).sum().round(0)  # a dólares: ver insider_buys
    return _from_first_event(p, ins, (np.sign(net) * np.log1p(net.abs())).where(p.close.notna()))


REGISTRY["insider_buys"] = insider_buys
REGISTRY["insider_net"] = insider_net


def compute_sue(eps: pd.DataFrame, min_hist: int = 4, hist: int = 8) -> pd.DataFrame:
    """Sorpresa estandarizada de resultados sin analistas (paseo aleatorio estacional):
    SUE = (EPS del trimestre - EPS del mismo trimestre del año anterior) / desviación de
    esas diferencias en los 8 trimestres previos. Una fila por trimestre, con su known_at."""
    rows = []
    for sym, g in eps.sort_values("period_end").groupby("symbol"):
        g = g.reset_index(drop=True)
        diffs = []
        for i, r in g.iterrows():
            prev = g[(g["period_end"] <= r["period_end"] - pd.Timedelta(days=340)) &
                     (g["period_end"] >= r["period_end"] - pd.Timedelta(days=390))]
            if prev.empty:
                continue
            d = r["value"] - prev["value"].iloc[-1]
            past = diffs[-hist:]
            if len(past) >= min_hist:
                sd = float(np.std(past, ddof=1))
                if sd > 0:
                    rows.append({"symbol": sym, "period_end": r["period_end"], "sue": d / sd,
                                 "known_at": r["known_at"]})
            diffs.append(d)
    return pd.DataFrame(rows, columns=["symbol", "period_end", "sue", "known_at"])


def pead(p: Panel, hold: int = 63) -> pd.DataFrame:
    """Deriva tras la sorpresa de resultados: la última SUE publicada, válida 3 meses."""
    sue = p.extras.get("sue")
    if sue is None or sue.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    ev = sue.assign(sue=sue["sue"].clip(-10, 10))
    placed = _event_matrix(p, ev.assign(one=1.0), "one")
    vals = _event_matrix(p, ev, "sue")
    # si en un día hay dos trimestres (raro), media
    daily = (vals / placed).where(placed > 0)
    return daily.ffill(limit=hold).where(p.close.notna())


REGISTRY["pead"] = pead


# ============================================================================ tercera tanda
def div_month(p: Panel) -> pd.DataFrame:
    """Prima del mes de dividendo (Hartzmark y Solomon, 2013): las acciones que se espera
    que paguen dividendo en el próximo mes suben más. La "espera" sale de cuándo pagaron
    hace 3, 6, 9 y 12 meses: cuenta cuántos de esos trimestres hubo una fecha ex-dividendo
    en la ventana equivalente al próximo mes (días t+1..t+21 desplazados hacia atrás).
    Solo mira el pasado: el desplazamiento mínimo es 63-21 = 42 días."""
    paid = (p.dividends.reindex_like(p.close).fillna(0.0) > 0).astype(float)
    win = paid.rolling(M, min_periods=1).sum()  # ex-dividendos en (s-20 .. s)
    score = sum((win.shift(L - M) > 0).astype(float) for L in (63, 126, 189, 252))
    return score.where(p.close.notna())


REGISTRY["div_month"] = div_month


def compute_issuance(shares: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Emisión neta de acciones (Pontiff y Woodgate, 2008): log del cambio en acciones en
    circulación frente al dato de hace ~1 año (300-430 días), corregido por splits.
    Negativo = recompras. Cada fila usa solo datos y splits ya públicos cuando se presentó."""
    if shares is None or shares.empty:
        return pd.DataFrame(columns=["symbol", "known_at", "iss"])
    spl = {}
    if splits is not None and len(splits):
        for sym, g in splits.groupby("symbol"):
            spl[sym] = g[["date", "value", "known_at"]].to_numpy()
    rows = []
    for sym, g in shares.sort_values("period_end").groupby("symbol"):
        ends, vals, kn = g["period_end"].to_numpy(), g["value"].to_numpy(), g["known_at"].to_numpy()
        sp = spl.get(sym)
        for i in range(len(g)):
            lo, hi = ends[i] - np.timedelta64(430, "D"), ends[i] - np.timedelta64(300, "D")
            ok = (ends >= lo) & (ends <= hi) & (kn <= kn[i])
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[-1]
            factor = 1.0
            if sp is not None:
                for d, v, k in sp:
                    if ends[j] < np.datetime64(d) <= ends[i] and np.datetime64(k) <= kn[i] and v > 0:
                        factor *= float(v)
            rows.append((sym, kn[i], float(np.log(vals[i] / (vals[j] * factor)))))
    out = pd.DataFrame(rows, columns=["symbol", "known_at", "iss"])
    out["known_at"] = pd.to_datetime(out["known_at"])
    return out


def net_issuance(p: Panel, hold: int = 252) -> pd.DataFrame:
    """Más alto = más recompras (menos acciones que hace un año)."""
    iss = compute_issuance(p.extras.get("shares"), p.extras.get("splits"))
    if iss.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    ev = iss.assign(neg=-iss["iss"].clip(-1, 1), one=1.0)
    placed = _event_matrix(p, ev, "one")
    vals = _event_matrix(p, ev, "neg")
    daily = (vals / placed).where(placed > 0)
    return daily.ffill(limit=hold).where(p.close.notna())


REGISTRY["net_issuance"] = net_issuance


# ============================================================================ cuarta tanda: balance
def _yoy_log_change(facts: pd.DataFrame) -> pd.DataFrame:
    """log(valor / valor de hace ~1 año), cada fila solo con datos ya públicos al presentarse."""
    return compute_issuance(facts, None).rename(columns={"iss": "chg"})


def asset_growth(p: Panel, hold: int = 252) -> pd.DataFrame:
    """Crecimiento de activos (Cooper, Gulen y Schill, 2008): las empresas que menos crecen
    su balance rinden más. Más alto = menos crecimiento."""
    chg = _yoy_log_change(p.extras.get("assets"))
    if chg.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    ev = chg.assign(neg=-chg["chg"].clip(-2, 2), one=1.0)
    daily = (_event_matrix(p, ev, "neg") / _event_matrix(p, ev, "one")).where(_event_matrix(p, ev, "one") > 0)
    return daily.ffill(limit=hold).where(p.close.notna())


def gross_profitability(p: Panel, hold: int = 260) -> pd.DataFrame:
    """Rentabilidad bruta (Novy-Marx, 2013): beneficio bruto de 12 meses / activos más
    recientes publicados. Los 12 meses salen del dato anual (10-K) o, entre medias, de 4
    trimestres publicados. Más alto = mejor."""
    gp, at = p.extras.get("gross_profit"), p.extras.get("assets")
    gpa = p.extras.get("gross_profit_annual")
    if gp is None:
        gp = pd.DataFrame(columns=["symbol", "period_end", "value", "known_at"])
    if (gp.empty and (gpa is None or gpa.empty)) or at is None or at.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    rows = []
    for sym, g in gp.sort_values("period_end").groupby("symbol"):
        a = at[at["symbol"] == sym].sort_values(["known_at", "period_end"], kind="mergesort")  # empates: el periodo más reciente
        if a.empty:
            continue
        ends, vals, kn = g["period_end"].to_numpy(), g["value"].to_numpy(), g["known_at"].to_numpy()
        ak, av = a["known_at"].to_numpy(), a["value"].to_numpy()
        for i in range(len(g)):
            # 4 trimestres distintos dentro del último año y ya publicados
            ok = (ends <= ends[i]) & (ends > ends[i] - np.timedelta64(330, "D")) & (kn <= kn[i])
            if ok.sum() != 4:
                continue
            j = np.searchsorted(ak, kn[i], side="right") - 1
            if j < 0 or av[j] <= 0:
                continue
            rows.append((sym, kn[i], float(vals[ok].sum() / av[j])))
    if gpa is not None and len(gpa):
        for sym, g in gpa.groupby("symbol"):
            a = at[at["symbol"] == sym].sort_values(["known_at", "period_end"], kind="mergesort")  # empates: el periodo más reciente
            ak, av = a["known_at"].to_numpy(), a["value"].to_numpy()
            for k, v in zip(g["known_at"].to_numpy(), g["value"].to_numpy()):
                j = np.searchsorted(ak, k, side="right") - 1
                if j >= 0 and av[j] > 0:
                    rows.append((sym, k, float(v / av[j])))
    ev = pd.DataFrame(rows, columns=["symbol", "known_at", "gpa"])
    if ev.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    ev["known_at"] = pd.to_datetime(ev["known_at"])
    ev = ev.assign(v=ev["gpa"].clip(-2, 5), one=1.0)
    placed = _event_matrix(p, ev, "one")
    daily = (_event_matrix(p, ev, "v") / placed).where(placed > 0)
    return daily.ffill(limit=hold).where(p.close.notna())


REGISTRY["asset_growth"] = asset_growth
REGISTRY["gross_profitability"] = gross_profitability


# ============================================================================ quinta tanda: riesgo
def low_vol(p: Panel, days: int = 252) -> pd.DataFrame:
    """Anomalía de baja volatilidad (Ang et al. 2006; Frazzini y Pedersen 2014): las
    acciones menos volátiles rinden igual o más con menos riesgo. Más alto = menos volátil."""
    return -p.ret.rolling(days, min_periods=days // 2).std()


def low_ivol(p: Panel, days: int = 63) -> pd.DataFrame:
    """Volatilidad idiosincrática baja: desviación de la rentabilidad de cada acción menos
    la media del universo ese día (aproximación sin regresión). Más alto = menos ivol."""
    mkt = p.ret.where(p.universe).mean(axis=1)
    resid = p.ret.sub(mkt, axis=0)
    return -resid.rolling(days, min_periods=days // 2).std()


REGISTRY["low_vol"] = low_vol
REGISTRY["low_ivol"] = low_ivol


def make_combo(parts: list[str]):
    """Señal compuesta: media de las puntuaciones z de cada parte en cada fecha (pesos
    iguales, plan v3). Una acción sin dato en alguna parte usa la media de las que tiene."""
    fns = [REGISTRY[n] for n in parts]

    def combo(p: Panel) -> pd.DataFrame:
        zs = [_zscore_cs(f(p).where(p.universe)) for f in fns]
        total = sum(z.fillna(0.0) for z in zs)
        count = sum(z.notna().astype(float) for z in zs)
        return (total / count).where(count > 0)

    combo.__name__ = "combo_" + "+".join(parts)
    return combo


def _ml_gbm(p: Panel) -> pd.DataFrame:
    from trader.research.ml import ml_gbm

    return ml_gbm(p)


def _ml_gbm_s3(p: Panel) -> pd.DataFrame:
    from trader.research.ml import ml_gbm_s3

    return ml_gbm_s3(p)


def _ml_v2(p: Panel) -> pd.DataFrame:
    from trader.research.ml import ml_v2

    return ml_v2(p)


REGISTRY["ml_gbm"] = _ml_gbm
REGISTRY["ml_v2"] = _ml_v2
REGISTRY["ml_gbm_s3"] = _ml_gbm_s3


# ============================================================================ sexta tanda: texto
def lazy_prices(p: Panel, hold: int = 260) -> pd.DataFrame:
    """Parecido (coseno) del último 10-K con el anterior: más alto = cambió menos = mejor
    (Cohen, Malloy y Nguyen, 2020). Solo comparaciones de 10-K separados 300-430 días."""
    ts = p.extras.get("text_sim")
    if ts is None or ts.empty:
        return pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    gap = (ts["filed"] - ts["prev_filed"]).dt.days
    ev = ts[(gap >= 300) & (gap <= 430) & ts["cosine"].notna()].assign(one=1.0)
    placed = _event_matrix(p, ev, "one")
    daily = (_event_matrix(p, ev, "cosine") / placed).where(placed > 0)
    return daily.ffill(limit=hold).where(p.close.notna())


REGISTRY["lazy_prices"] = lazy_prices
