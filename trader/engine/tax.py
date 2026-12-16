"""Impuestos españoles sobre la cartera (simplificado, en la divisa de la cuenta).

- Ganancias y pérdidas realizadas por lotes FIFO (lo que exige Hacienda para valores homogéneos).
- Neto anual en la base del ahorro, por tramos. Las pérdidas netas se compensan
  en los 4 años siguientes.
- Dividendos: retención en origen del 15 % (W-8BEN) y el resto hasta el tipo español
  en la declaración; la retención es deducible.
- Regla de los dos meses: si se vende con pérdida, la recompra de ese valor queda
  bloqueada durante `wash_rule_days`. (Si hubo compras en los dos meses ANTERIORES
  a la venta, la pérdida tampoco computaría; con rotación semanal por bandas es raro
  y de momento solo se anota, ver TODO en Engine.)

Simplificaciones conocidas, a revisar antes de la fase 5: no se convierte a euros
cada operación (Hacienda lo exige al tipo de cambio del día), y el impuesto se carga
el primer día hábil del año siguiente en vez de en junio.
"""
from __future__ import annotations


def progressive_tax(base: float, brackets: list[list]) -> float:
    if base <= 0:
        return 0.0
    tax, lower = 0.0, 0.0
    for upper, rate in brackets:
        top = float("inf") if upper is None else float(upper)
        if base > lower:
            tax += (min(base, top) - lower) * float(rate)
        lower = top
        if base <= top:
            break
    return tax


def settle_year(realized: float, dividends_gross: float, withheld: float,
                carry: list[list], cfg: dict) -> tuple[float, list[list], dict]:
    """Calcula el impuesto de un año.

    carry: lista de [año_origen, pérdida_pendiente] (pérdidas positivas).
    Devuelve (impuesto a pagar, nuevo carry, detalle).
    """
    t = cfg["tax"]
    carry = [list(x) for x in carry]
    gains = realized
    used = 0.0
    if gains > 0:
        for item in carry:
            take = min(item[1], gains)
            item[1] -= take
            gains -= take
            used += take
            if gains <= 0:
                break
    carry = [x for x in carry if x[1] > 1e-9]
    base = max(gains, 0.0) + dividends_gross
    tax = progressive_tax(base, t["brackets"])
    tax_after_credit = max(tax - withheld, 0.0)
    new_loss = -realized if realized < 0 else 0.0
    detail = {"realized": realized, "loss_used": used, "dividends_gross": dividends_gross,
              "base": base, "tax_gross": tax, "withheld": withheld, "tax_due": tax_after_credit,
              "new_loss": new_loss}
    return tax_after_credit, carry, detail
