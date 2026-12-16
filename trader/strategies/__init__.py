from trader.strategies.benchmarks import BuyHold, EqualWeight, TrendFilter

# Nombre corto -> (fábrica, símbolos que necesita)
REGISTRY = {
    "spy": (lambda: BuyHold("SPY"), ["SPY"]),
    "spy_trend": (lambda: TrendFilter("SPY", 10), ["SPY"]),
    "factors": (lambda: EqualWeight(["MTUM", "QUAL"]), ["MTUM", "QUAL"]),
}


def get(name: str):
    if name not in REGISTRY:
        raise KeyError(f"Estrategia desconocida: {name}. Opciones: {', '.join(REGISTRY)}")
    return REGISTRY[name]
