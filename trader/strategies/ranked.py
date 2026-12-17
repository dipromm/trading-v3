"""Cesta de acciones por ranking de una señal, con el Conspiranoico decidiendo cuánto invertir.

La señal llega precalculada (`scores`: fechas x símbolos) desde el panel de investigación,
donde pasó la prueba anti-fuga: el valor de la fila d solo usa lo publicado antes de la
decisión de d. `eligible` dice qué acciones eran del universo ese día (mismo criterio
que el examen de señales).

Reglas (fijadas antes de ver resultados):
- Se revisa el último día de mercado de cada mes.
- Compra las `n` mejores por señal, a partes iguales. Para no rotar de más, una acción
  que ya está en cartera se queda mientras siga entre las `keep` mejores, y no se
  rebalancea mientras su peso no se aparte más de la mitad del peso ideal.
- Si hay `overlay` (Conspiranoico v2 "votes"), el total invertido es su exposición
  (0 % a 100 %) y el resto queda en caja.
"""
from __future__ import annotations

import pandas as pd

from trader.market import DataView
from trader.strategies.base import drift_exceeds


class RankedBasket:
    def __init__(self, scores: pd.DataFrame, eligible: pd.DataFrame, n: int = 25, keep: int = 50,
                 overlay=None, signal_name: str = "signal"):
        self.scores, self.eligible = scores, eligible.reindex_like(scores).fillna(False).astype(bool)
        self.n, self.keep, self.overlay = n, keep, overlay
        self.signal_name = signal_name
        self.name = f"ranked_{signal_name}_{n}" + ("_c2" if overlay is not None else "")
        self.last_signal: dict = {}

    def params(self) -> dict:
        return {"signal": self.signal_name, "n": self.n, "keep": self.keep,
                "overlay": None if self.overlay is None else self.overlay.params()}

    def _exposure(self, view: DataView) -> float | None:
        if self.overlay is None:
            return 1.0
        ind = self.overlay.indicators(view)
        return None if ind is None else self.overlay.exposure(ind)

    def target_weights(self, view: DataView, portfolio: dict):
        if not view.is_last_trading_day_of_month():
            return None
        d = view.today
        if d not in self.scores.index:
            return None
        x = self._exposure(view)
        if x is None:
            return None
        s = self.scores.loc[d].where(self.eligible.loc[d]).dropna()
        if len(s) < self.n:
            return None
        ranked = list(s.sort_values(ascending=False, kind="mergesort").index)
        held = [k for k in portfolio.get("holdings", {}) if k in set(ranked[: self.keep])]
        held = sorted(held, key=ranked.index)[: self.n]
        picks = held + [k for k in ranked if k not in held][: self.n - len(held)]
        if x <= 0:
            target = {}
        else:
            # menos rotación: las que siguen y no se han desviado más de la mitad de su peso
            # ideal se quedan como están; las nuevas reparten lo que sobra
            ideal = x / self.n
            w = portfolio.get("weights", {})
            kept = {k: w[k] for k in held if k in w and abs(w[k] - ideal) <= 0.5 * ideal}
            new = [k for k in picks if k not in kept]
            room = x - sum(kept.values())
            if new and room / len(new) < 0.5 * ideal:  # no cabe: reparto completo
                target = {k: ideal for k in picks}
            else:
                target = {**kept, **{k: room / len(new) for k in new}} if new else kept
        self.last_signal = {"date": d, "exposure": x, "picks": picks}
        if set(target) != set(portfolio.get("holdings", {})) or drift_exceeds(portfolio, target, 0.5 / self.n):
            return target
        return None
