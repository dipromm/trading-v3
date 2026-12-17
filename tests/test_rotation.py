import numpy as np
import pandas as pd

from trader.market import Market
from trader.strategies.rotation import DEFENSIVE, Rotation


def _market(drifts: dict[str, float], start="2010-01-01", end="2012-06-30"):
    dates = pd.bdate_range(start, end)
    rows = []
    for k, mu in drifts.items():
        c = 100.0 * np.exp(mu * np.arange(len(dates)))
        rows.append(pd.DataFrame({"symbol": k, "date": dates, "open": c, "high": c, "low": c, "close": c,
                                  "volume": 1e6, "known_at": dates + pd.Timedelta(hours=21, minutes=30)}))
    return Market(pd.concat(rows)), dates


def _month_end(dates, i=-1):
    me = dates[dates.to_series().groupby(dates.to_period("M")).transform("max") == dates]
    return me[i]


def test_rotation_picks_strongest_trending_and_fills_with_defensive():
    m, dates = _market({"A": 0.002, "B": 0.001, "C": -0.001, "D": 0.0015, DEFENSIVE: 0.0002})
    strat = Rotation(n=4, keep=4, symbols=["A", "B", "C", "D", DEFENSIVE])
    view = m.view(_month_end(dates) + pd.Timedelta(hours=22))
    t = strat.target_weights(view, {"holdings": {}, "weights": {}})
    # C baja: no pasa el filtro; su hueco va al refugio
    assert set(t) == {"A", "B", "D", DEFENSIVE}
    assert abs(t[DEFENSIVE] - 0.25) < 1e-9 and abs(sum(t.values()) - 1) < 1e-9


def test_rotation_goes_to_cash_when_nothing_trends():
    m, dates = _market({"A": -0.001, "B": -0.002, DEFENSIVE: -0.0005})
    strat = Rotation(n=2, keep=3, symbols=["A", "B", DEFENSIVE])
    view = m.view(_month_end(dates) + pd.Timedelta(hours=22))
    assert strat.target_weights(view, {"holdings": {"A": 1.0}, "weights": {"A": 1.0}}) == {}


def test_rotation_uses_only_etfs_with_enough_history():
    m, dates = _market({"A": 0.001, DEFENSIVE: 0.0001})
    late, _ = _market({"NEW": 0.01}, start="2012-01-02")
    prices = pd.concat([m.prices_frame if hasattr(m, "prices_frame") else _raw(m, ["A", DEFENSIVE]), _raw(late, ["NEW"])])
    mm = Market(prices)
    strat = Rotation(n=2, keep=2, symbols=["A", "NEW", DEFENSIVE])
    t = strat.target_weights(mm.view(_month_end(dates) + pd.Timedelta(hours=22)), {"holdings": {}, "weights": {}})
    assert "NEW" not in t and "A" in t


def _raw(m, syms):
    rows = []
    for s in syms:
        c = m.close[s].dropna()
        rows.append(pd.DataFrame({"symbol": s, "date": c.index, "open": c.values, "high": c.values, "low": c.values,
                                  "close": c.values, "volume": 1e6,
                                  "known_at": c.index + pd.Timedelta(hours=21, minutes=30)}))
    return pd.concat(rows)
