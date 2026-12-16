import numpy as np
import pandas as pd

from trader import strategies
from trader.market import Market
from trader.validation.leakage import check_no_lookahead
from trader.validation.parity import paper_vs_backtest
from trader.validation.stats import deflated_sharpe, purged_walk_forward


def test_benchmarks_have_no_lookahead(synth):
    prices, actions = synth
    m = Market(prices, actions)
    for name in strategies.REGISTRY:
        factory, _ = strategies.get(name)
        assert check_no_lookahead(factory, m, n_dates=15) == [], name


def test_leak_detector_catches_a_cheater(synth):
    prices, actions = synth
    m = Market(prices, actions)

    class Cheater:
        name = "cheater"

        def params(self):
            return {}

        def target_weights(self, view, pf):
            # mira el precio de mañana saltándose la vista
            d = view.today
            i = view._m.dates.get_loc(d)
            nxt = view._m.close["SPY"].iloc[min(i + 1, len(view._m.dates) - 1)]
            return {"SPY": 1.0} if nxt > view._m.close["SPY"].iloc[i] else {}

    assert check_no_lookahead(Cheater, m, n_dates=15)


def test_paper_equals_backtest(cfg, synth):
    prices, actions = synth
    for name in strategies.REGISTRY:
        factory, syms = strategies.get(name)
        p = prices[prices["symbol"].isin(syms)]
        a = actions[actions["symbol"].isin(syms)]
        res = paper_vs_backtest(cfg, p, a, factory, start=p["date"].sort_values().unique()[-60], n_days=20)
        assert res["ok"], (name, res)


def test_purged_walk_forward_has_gap():
    dates = pd.bdate_range("2000-01-01", periods=3000)
    for train, test in purged_walk_forward(dates, n_splits=4, min_train=1000, horizon=20, embargo=5):
        assert train.max() < test.min() - 19


def test_deflated_sharpe_penalizes_many_trials():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0004, 0.01, 2500))
    one = deflated_sharpe(r, n_trials=1)
    many = deflated_sharpe(r, n_trials=500)
    assert many["dsr"] < one["dsr"]
    assert one["dsr"] == one["psr"]
