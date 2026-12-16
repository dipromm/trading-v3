"""Costes de transacción: comisión de IBKR y deslizamiento."""
from __future__ import annotations


class CostModel:
    def __init__(self, cfg: dict):
        c = cfg["costs"]
        self.per_share = float(c["commission_per_share"])
        self.cmin = float(c["commission_min"])
        self.cmax_pct = float(c["commission_max_pct"])
        self.slip = float(c["slippage_bps"]) / 1e4

    def fill_price(self, ref_price: float, side: int) -> float:
        """side=+1 compra (paga más), -1 venta (recibe menos)."""
        return ref_price * (1.0 + side * self.slip)

    def commission(self, shares: float, price: float) -> float:
        if shares == 0:
            return 0.0
        value = abs(shares) * price
        fee = max(self.cmin, abs(shares) * self.per_share)
        return min(fee, self.cmax_pct * value)

    @classmethod
    def zero(cls) -> "CostModel":
        return cls({"costs": {"commission_per_share": 0, "commission_min": 0,
                              "commission_max_pct": 0, "slippage_bps": 0}})
