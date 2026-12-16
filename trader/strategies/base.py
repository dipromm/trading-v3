"""Contrato de una estrategia.

Una estrategia recibe una `DataView` (solo pasado) y una foto de la cartera, y
devuelve los pesos objetivo {símbolo: peso} (suma <= 1, el resto en caja) o `None`
si ese día no quiere cambiar nada. No guarda estado que dependa del futuro, no
lee archivos ni red: todo lo que necesita sale de la vista.
"""
from __future__ import annotations

from typing import Protocol

from trader.market import DataView


class Strategy(Protocol):
    name: str

    def params(self) -> dict: ...

    def target_weights(self, view: DataView, portfolio: dict) -> dict[str, float] | None: ...


def drift_exceeds(portfolio: dict, target: dict[str, float], tol: float) -> bool:
    w = portfolio.get("weights", {})
    keys = set(w) | set(target)
    return any(abs(w.get(k, 0.0) - target.get(k, 0.0)) > tol for k in keys)
