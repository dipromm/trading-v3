import pandas as pd
import pytest

from trader import strategies
from trader.engine.engine import Engine
from trader.market import Market
from trader.store import MarketStore, decision_time
from trader.strategies.conspiranoico import ConspiranoicoV2
from trader.validation.leakage import check_no_lookahead
from trader.validation.parity import paper_vs_backtest


def test_series_roundtrip_and_view_respects_known_at(cfg, series):
    s = MarketStore.from_config(cfg)
    assert s.write_series(series, "test") == len(series)
    assert s.write_series(series, "test") == 0
    ser = s.load_series(["BAA10Y"])
    from trader.data.synthetic import make_prices

    prices, actions = make_prices()
    m = Market(prices, actions, series=ser)
    d = m.dates[100]
    v = m.view(decision_time(d))
    # el diferencial de crédito del día d se publica al día siguiente
    assert v.series("BAA10Y").index.max() == m.dates[99]


def test_conspiranoico_exposure_in_range_and_steps(synth, series):
    prices, actions = synth
    m = Market(prices, actions, series=series)
    st = ConspiranoicoV2()
    for d in m.dates[300::20]:
        ind = st.indicators(m.view(decision_time(d)))
        x = st.exposure(ind)
        assert 0 <= x <= 1
        assert abs(x * 10 - round(x * 10)) < 1e-9


@pytest.mark.parametrize("name", ["c2_trend", "c2_vol", "c2_votes", "c2_full"])
def test_conspiranoico_no_lookahead(name, synth, series):
    prices, actions = synth
    m = Market(prices, actions, series=series)
    factory, _ = strategies.get(name)
    assert check_no_lookahead(factory, m, n_dates=12) == []


def test_conspiranoico_paper_equals_backtest(cfg, synth, series):
    prices, actions = synth
    p = prices[prices["symbol"] == "SPY"]
    a = actions[actions["symbol"] == "SPY"]
    factory, _ = strategies.get("c2_full")
    res = paper_vs_backtest(cfg, p, a, factory, start=p["date"].unique()[-60], n_days=20, series=series)
    assert res["ok"], res


def test_cash_earns_interest(cfg, synth, series):
    prices, actions = synth

    class Cash:
        name = "cash"

        def params(self):
            return {}

        def target_weights(self, view, pf):
            return None

    m = Market(prices, actions, series=series)
    eng = Engine(cfg, m, Cash())
    eq = eng.run(end=m.dates[251])["equity"]
    irx = series[series["name"] == "^IRX"]["value"].iloc[:252].mean() / 100 - 0.005
    assert eq.iloc[-1] / eq.iloc[0] - 1 == pytest.approx(irx, rel=0.15)
    assert eng.state.totals["interest"] > 0
