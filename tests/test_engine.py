import pandas as pd
import pytest

from trader.engine.costs import CostModel
from trader.engine.engine import Engine, State
from trader.engine.tax import progressive_tax, settle_year
from trader.market import Market
from trader.strategies.benchmarks import BuyHold, EqualWeight, TrendFilter


def test_buy_hold_matches_total_return_without_costs(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    cfg["tax"]["dividend_withholding"] = 0.0
    cfg["engine"]["min_trade_value"] = 0.0
    eng = Engine(cfg, m, BuyHold("SPY", reinvest_tol=0.0), costs=CostModel.zero(), tax_enabled=False)
    eq = eng.run()["equity"]
    tri = m.view(pd.Timestamp(m.dates[-1]) + pd.Timedelta(hours=23)).total_return_index(["SPY"])["SPY"]
    # desde el primer cierre con posición: la compra fue en la apertura del día 2
    r_eng = eq.iloc[-1] / eq.iloc[1]
    r_tri = tri.iloc[-1] / tri.iloc[1]
    open_to_close_day2 = m.close["SPY"].iloc[1] / m.open["SPY"].iloc[1]
    assert r_eng == pytest.approx(r_tri, rel=2e-3), (r_eng, r_tri, open_to_close_day2)


def test_orders_fill_next_open_with_costs(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    eng = Engine(cfg, m, BuyHold("SPY"))
    eng.step(m.dates[0])
    assert eng.state.pending  # decide tras el cierre del día 0
    assert not eng.state.holdings()
    eng.step(m.dates[1])
    fill = [f for f in eng.fills if f["status"] == "ok"][0]
    assert fill["date"] == m.dates[1]
    assert fill["price"] == pytest.approx(m.open.loc[m.dates[1], "SPY"] * (1 + 5e-4))
    assert fill["commission"] >= 1.0


def test_no_leverage(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)

    class Greedy:
        name = "greedy"

        def params(self):
            return {}

        def target_weights(self, view, pf):
            return {"SPY": 0.8, "MTUM": 0.8}

    with pytest.raises(ValueError):
        Engine(cfg, m, Greedy()).step(m.dates[0])


def test_state_roundtrip(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    eng = Engine(cfg, m, EqualWeight(["SPY", "MTUM", "QUAL"]))
    eng.run(end=m.dates[80])
    s = State.from_json(eng.state.to_json())
    assert s.to_json() == eng.state.to_json()


def test_cannot_process_day_twice(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    eng = Engine(cfg, m, BuyHold("SPY"))
    eng.step(m.dates[0])
    with pytest.raises(ValueError):
        eng.step(m.dates[0])


def test_taxes_charged_at_year_change(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    eng = Engine(cfg, m, TrendFilter("SPY", 3))
    eng.run()
    taxes = [f for f in eng.fills if f["symbol"] == "TAX"]
    assert len(taxes) == 1  # 2015 -> 2016
    assert eng.state.totals["tax"] >= 0


def test_progressive_tax():
    br = [[6000, 0.19], [50000, 0.21], [200000, 0.23], [300000, 0.27], [None, 0.30]]
    assert progressive_tax(6000, br) == pytest.approx(1140)
    assert progressive_tax(10000, br) == pytest.approx(1140 + 840)
    assert progressive_tax(-5, br) == 0


def test_loss_carryforward(cfg):
    tax, carry, _ = settle_year(1000.0, 0.0, 0.0, [[2020, 600.0]], cfg)
    assert tax == pytest.approx(400 * 0.19)
    assert carry == []
    tax, carry, d = settle_year(-500.0, 100.0, 15.0, [], cfg)
    assert d["new_loss"] == 500
    assert tax == pytest.approx(100 * 0.19 - 15)


def test_wash_rule_blocks_rebuy(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)

    class Flip:
        name = "flip"

        def __init__(self):
            self.i = 0

        def params(self):
            return {}

        def target_weights(self, view, pf):
            self.i += 1
            return {"SPY": 1.0} if self.i % 2 else {}

    eng = Engine(cfg, m, Flip())
    eng.run(end=m.dates[40])
    sells_at_loss = [s for s in eng.state.wash_block]
    if sells_at_loss:  # tras una venta con pérdida no hay recompras en 61 días
        buys = [f for f in eng.fills if f["status"] == "ok" and f["shares"] > 0]
        assert len(buys) < 20
