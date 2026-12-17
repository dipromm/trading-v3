"""Rotación entre mercados con ETFs: países, sectores, estilos, bonos, oro y materias primas.

Idea: en vez de elegir acciones sueltas (donde con datos gratis no encontramos ventaja),
moverse cada mes hacia los mercados que están ganando fuerza y salir de los que la pierden.
Es momentum entre clases de activos y de tendencia (Faber 2007, Antonacci "dual momentum",
Moskowitz-Ooi-Pedersen 2012), la anomalía más estudiada y robusta fuera de las acciones
individuales.

Reglas fijadas ANTES de ver resultados:
- Se revisa el último día de mercado de cada mes.
- Candidatos: los ETF de `UNIVERSE` con al menos 13 meses de historia ese día (los que
  aún no existían entran cuando cumplen 13 meses).
- Fuerza = media de la rentabilidad total a 3, 6 y 12 meses. En la variante "va" se divide
  por la volatilidad de 3 meses (fuerza por unidad de riesgo).
- Solo valen los que tienen fuerza > 0 Y están por encima de su media de 10 cierres de mes
  (momentum absoluto + tendencia). Los huecos van al refugio (IEF, bonos a 7-10 años) si el
  refugio pasa el mismo filtro; si no, a caja.
- Se compran los `n` mejores a partes iguales. Para rotar poco (impuestos), uno que ya está
  se queda mientras siga entre los `keep` mejores y pase el filtro, y no se rebalancea
  mientras su peso no se aparte más de la mitad del ideal.
- `overlay` (motor de riesgo c2_votes): escala la parte de renta variable; lo que libera va
  al refugio si pasa el filtro, si no a caja.
- `tilt` (opcional, para el Radar de sucesos): tabla fechas x símbolos que se suma a la
  fuerza estandarizada (z) de cada ETF. Debe estar calculada solo con datos publicados
  antes del cierre de esa fecha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.market import DataView
from trader.strategies.base import drift_exceeds

# grupo -> ETF. Todos cotizan en EE. UU. y Yahoo tiene su historia.
UNIVERSE: dict[str, list[str]] = {
    "eeuu": ["SPY", "QQQ", "IWM", "MDY"],
    "sectores": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "IYR", "IBB", "SMH",
                 "XME", "XOP", "KRE", "ITB", "XHB", "TAN", "ICLN"],
    "paises": ["EWA", "EWC", "EWG", "EWH", "EWJ", "EWW", "EWU", "EWS", "EWP", "EWI", "EWQ", "EWL",
               "EWN", "EWD", "EWT", "EWY", "EWZ", "EZA", "FXI", "EEM", "EFA", "INDA", "EIDO", "TUR",
               "THD", "EPOL", "ECH", "EPHE", "EWM"],
    "bonos": ["TLT", "IEF", "LQD", "HYG", "TIP", "EMB"],
    "reales": ["GLD", "SLV", "DBC", "USO", "DBA", "UNG", "VNQ"],
}
DEFENSIVE = "IEF"
NON_EQUITY = set(UNIVERSE["bonos"]) | {"GLD", "SLV"}
LOOKBACKS = (63, 126, 252)


def all_symbols() -> list[str]:
    return sorted({s for g in UNIVERSE.values() for s in g})


def strength(tri: pd.DataFrame, vol_adjust: bool = False) -> pd.Series:
    """Fuerza al último día de `tri` (índice de rentabilidad total, >= 253 filas)."""
    last = tri.iloc[-1]
    s = sum(last / tri.iloc[-1 - L] - 1.0 for L in LOOKBACKS) / len(LOOKBACKS)
    if vol_adjust:
        vol = tri.iloc[-64:].pct_change().std() * np.sqrt(252)
        s = s / vol.where(vol > 0)
    return s


def trend_ok(tri: pd.DataFrame, months: int = 10) -> pd.Series:
    me = tri.resample("ME").last()
    return tri.iloc[-1] > me.iloc[-months:].mean()


class Rotation:
    def __init__(self, n: int = 5, keep: int = 8, vol_adjust: bool = False, overlay=None,
                 tilt: pd.DataFrame | None = None, tilt_weight: float = 1.0, symbols: list[str] | None = None,
                 label: str = "rot"):
        self.n, self.keep, self.vol_adjust, self.overlay = n, keep, vol_adjust, overlay
        self.tilt, self.tilt_weight = tilt, tilt_weight
        self.symbols = symbols or all_symbols()
        self.name = label
        self.last_signal: dict = {}

    def params(self) -> dict:
        return {"n": self.n, "keep": self.keep, "vol_adjust": self.vol_adjust, "lookbacks": list(LOOKBACKS),
                "defensive": DEFENSIVE, "symbols": self.symbols, "tilt": self.tilt is not None,
                "tilt_weight": self.tilt_weight,
                "overlay": None if self.overlay is None else self.overlay.params()}

    def _exposure(self, view: DataView) -> float | None:
        if self.overlay is None:
            return 1.0
        ind = self.overlay.indicators(view)
        return None if ind is None else self.overlay.exposure(ind)

    def scores(self, view: DataView) -> tuple[pd.Series, pd.Series] | None:
        syms = [s for s in self.symbols if s in view.symbols]
        tri = view.total_return_index(syms, lookback=300)
        close = view.history("close", syms, lookback=300)
        ok_hist = close.notna().sum() >= 280
        ok_hist &= close.iloc[-1].notna()
        tri = tri.loc[:, ok_hist]
        if tri.shape[1] == 0 or len(tri) < 260:
            return None
        s = strength(tri, self.vol_adjust)
        ok = (s > 0) & trend_ok(tri)
        if self.tilt is not None and view.today in self.tilt.index:
            z = (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0
            t = self.tilt.loc[view.today].reindex(s.index).fillna(0.0)
            s = z + self.tilt_weight * t
        return s, ok

    def target_weights(self, view: DataView, portfolio: dict):
        if not view.is_last_trading_day_of_month():
            return None
        x = self._exposure(view)
        sc = self.scores(view)
        if x is None or sc is None:
            return None
        s, ok = sc
        ranked = list(s.sort_values(ascending=False, kind="mergesort").index)
        good = [k for k in ranked if ok[k] and k != DEFENSIVE]
        holdings = set(portfolio.get("holdings", {}))
        held = [k for k in good[: self.keep] if k in holdings][: self.n]
        picks = held + [k for k in good if k not in held][: self.n - len(held)]
        ideal = 1.0 / self.n
        w_now = portfolio.get("weights", {})
        target: dict[str, float] = {}
        for k in picks:
            scale = 1.0 if k in NON_EQUITY else x
            want = ideal * scale
            cur = w_now.get(k, 0.0)
            target[k] = cur if (k in held and want > 0 and abs(cur - want) <= 0.5 * want) else want
        target = {k: v for k, v in target.items() if v > 1e-6}
        if sum(target.values()) > 1.0:  # los que se dejaron sin tocar han crecido: reparto completo
            target = {k: ideal * (1.0 if k in NON_EQUITY else x) for k in picks}
            target = {k: v for k, v in target.items() if v > 1e-6}
        free = max(0.0, 1.0 - sum(target.values()))
        if free > 0.02 and DEFENSIVE in ok.index and ok[DEFENSIVE]:
            cur = w_now.get(DEFENSIVE, 0.0)
            target[DEFENSIVE] = cur if DEFENSIVE in holdings and abs(cur - free) <= 0.5 * free else free
            if sum(target.values()) > 1.0 + 1e-9:
                target[DEFENSIVE] = free
        tot = sum(target.values())
        if tot > 1.0:
            target = {k: v / tot for k, v in target.items()}
        self.last_signal = {"date": view.today, "exposure": x, "picks": picks,
                            "defensive": target.get(DEFENSIVE, 0.0)}
        if set(target) != holdings or drift_exceeds(portfolio, target, 0.5 / self.n):
            return target
        return None


class EqualWeightAvailable:
    """Referencia: todos los ETF disponibles a partes iguales, rebalanceo anual (enero)."""

    def __init__(self, symbols: list[str] | None = None):
        self.symbols = symbols or all_symbols()
        self.name = "rotref_ew"

    def params(self) -> dict:
        return {"symbols": self.symbols}

    def target_weights(self, view: DataView, portfolio: dict):
        if not view.is_last_trading_day_of_month() or (view.today.month != 12 and portfolio.get("holdings")):
            return None
        syms = [s for s in self.symbols if s in view.symbols]
        close = view.history("close", syms, lookback=1).iloc[-1].dropna()
        if close.empty:
            return None
        return {k: 1.0 / len(close) for k in close.index}
