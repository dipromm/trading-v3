import numpy as np
import pandas as pd

from trader.market import Market
from trader.strategies.ranked import RankedBasket


def _market(n=8):
    dates = pd.bdate_range("2015-01-01", "2015-06-30")
    rows = []
    for i in range(n):
        c = 10.0 + i
        rows.append(pd.DataFrame({"symbol": f"A{i}", "date": dates, "open": c, "high": c, "low": c, "close": c,
                                  "volume": 1e6, "known_at": dates + pd.Timedelta(hours=21, minutes=30)}))
    return Market(pd.concat(rows)), dates


def test_ranked_basket_buys_the_top_and_keeps_holders_inside_the_band():
    m, dates = _market()
    syms = [f"A{i}" for i in range(8)]
    scores = pd.DataFrame(np.tile(np.arange(8.0), (len(dates), 1)), index=dates, columns=syms)  # A7 la mejor
    elig = pd.DataFrame(True, index=dates, columns=syms)
    strat = RankedBasket(scores, elig, n=2, keep=4)
    month_end = dates[dates.to_series().groupby(dates.to_period("M")).transform("max") == dates][0]
    view = m.view(month_end + pd.Timedelta(hours=22))
    t = strat.target_weights(view, {"holdings": {}, "weights": {}})
    assert t == {"A7": 0.5, "A6": 0.5}
    # A5 ya está en cartera y sigue entre las 4 mejores: se queda en lugar de A6
    t2 = strat.target_weights(view, {"holdings": {"A5": 1.0, "A7": 1.0}, "weights": {"A5": 0.5, "A7": 0.5}})
    assert t2 is None
    # un día que no es fin de mes no hace nada
    assert strat.target_weights(m.view(dates[3] + pd.Timedelta(hours=22)), {"holdings": {}, "weights": {}}) is None
