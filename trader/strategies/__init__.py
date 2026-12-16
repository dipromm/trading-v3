from trader.strategies.benchmarks import BuyHold, EqualWeight, TrendFilter
from trader.strategies.conspiranoico import ConspiranoicoV2

REGIME_SERIES = ["^VIX", "^VIX3M", "BAA10Y"]

# Nombre corto -> (fábrica, símbolos que necesita)
REGISTRY = {
    "spy": (lambda: BuyHold("SPY"), ["SPY"]),
    "spy_trend": (lambda: TrendFilter("SPY", 10), ["SPY"]),
    "factors": (lambda: EqualWeight(["MTUM", "QUAL"]), ["MTUM", "QUAL"]),
    "c2_trend": (lambda: ConspiranoicoV2(mode="trend"), ["SPY"]),
    "c2_vol": (lambda: ConspiranoicoV2(mode="vol"), ["SPY"]),
    "c2_votes": (lambda: ConspiranoicoV2(mode="votes"), ["SPY"]),
    "c2_full": (lambda: ConspiranoicoV2(mode="full"), ["SPY"]),
}

PHASE1 = ["spy", "spy_trend", "c2_trend", "c2_vol", "c2_votes", "c2_full"]


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Estrategia desconocida: {name}. Opciones: {', '.join(REGISTRY)}")
    return REGISTRY[name]
