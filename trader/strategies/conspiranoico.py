"""Conspiranoico v2: decide qué parte del dinero va a SPY (0 % a 100 %) cada día.

Reglas escritas ANTES de ver resultados (plan v3, fase 1). Cuatro indicadores:

1. Tendencia (voto principal, peso 0,5): la rentabilidad total de SPY está por encima
   de su media de los últimos 10 cierres de mes (Faber; momentum de serie temporal).
2. Pánico (peso 0,25): VIX a 1 mes por encima del VIX a 3 meses (curva invertida).
   Antes de 2006 no hay VIX a 3 meses y el voto se da como "sin pánico".
3. Crédito (peso 0,25): el diferencial Baa-Tesoro está por encima de su media de un
   año Y subiendo en los últimos 3 meses.
4. Volatilidad (escala, no vota): exposición x min(1, 15 % / volatilidad de 21 días)
   (Moreira y Muir).

exposición = (0,5·tendencia + 0,25·sin_pánico + 0,25·crédito_tranquilo) × escala_vol,
redondeada a escalones del 10 %. Solo se opera si cambia al menos `band` (por defecto
20 puntos) o si pasa a 0, para no pagar comisiones e impuestos por ruido.

Las variantes (`mode`) existen para el examen: cada una queda en el registro de pruebas.
"""
from __future__ import annotations

import math

import numpy as np

from trader.market import DataView


class ConspiranoicoV2:
    def __init__(self, symbol: str = "SPY", mode: str = "full", months: int = 10,
                 target_vol: float = 0.15, vol_days: int = 21, band: float = 0.20, step: float = 0.10):
        assert mode in ("full", "trend", "vol", "votes")
        self.symbol, self.mode, self.months = symbol, mode, months
        self.target_vol, self.vol_days, self.band, self.step = target_vol, vol_days, band, step
        self.name = f"conspiranoico_v2_{mode}"
        self.last_signal: dict = {}

    def params(self) -> dict:
        return {"symbol": self.symbol, "mode": self.mode, "months": self.months, "target_vol": self.target_vol,
                "vol_days": self.vol_days, "band": self.band, "step": self.step}

    # ------------------------------------------------------------------ indicadores
    def indicators(self, view: DataView) -> dict | None:
        lookback = (self.months + 2) * 23 + 40  # suficiente para 10 meses cerrados + vol
        tri = view.total_return_index([self.symbol], lookback=max(lookback, 280))[self.symbol].dropna()
        if len(tri) < 260:
            return None
        today = tri.index[-1]
        month_end = tri.resample("ME").last()
        month_end = month_end[month_end.index < today.to_period("M").to_timestamp()]  # solo meses cerrados
        if len(month_end) < self.months:
            return None
        trend = float(tri.iloc[-1] > month_end.iloc[-self.months:].mean())

        rets = tri.pct_change().dropna().iloc[-self.vol_days:]
        vol = float(rets.std(ddof=1) * math.sqrt(252))
        vol_scale = min(1.0, self.target_vol / vol) if vol > 0 else 1.0

        vix, vix3m = view.series("^VIX"), view.series("^VIX3M")
        panic = 0.0
        if len(vix) and len(vix3m) and vix3m.index[-1] >= today - np.timedelta64(5, "D"):
            panic = float(vix.iloc[-1] > vix3m.iloc[-1])

        spread = view.series("BAA10Y")
        credit_stress = 0.0
        if len(spread) >= 260:
            s_now = spread.iloc[-1]
            credit_stress = float(s_now > spread.iloc[-252:].mean() and s_now > spread.iloc[-64])
        return {"trend": trend, "panic": panic, "credit_stress": credit_stress,
                "vol": vol, "vol_scale": vol_scale}

    def exposure(self, ind: dict) -> float:
        votes = 0.5 * ind["trend"] + 0.25 * (1 - ind["panic"]) + 0.25 * (1 - ind["credit_stress"])
        if self.mode == "trend":
            x = ind["trend"]
        elif self.mode == "vol":
            x = ind["vol_scale"]
        elif self.mode == "votes":
            x = votes
        else:
            x = votes * ind["vol_scale"]
        return math.floor(x / self.step + 1e-9) * self.step

    # ------------------------------------------------------------------ contrato
    def target_weights(self, view: DataView, portfolio: dict):
        ind = self.indicators(view)
        if ind is None:
            return None
        x = self.exposure(ind)
        self.last_signal = {"date": view.today, **ind, "exposure": x}
        current = portfolio.get("weights", {}).get(self.symbol, 0.0)
        if abs(x - current) >= self.band or (x == 0 and current > 0.01) or (x >= 0.999 and current < 1 - self.band / 2):
            return {self.symbol: x} if x > 0 else {}
        return None
