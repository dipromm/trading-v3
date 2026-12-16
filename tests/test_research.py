import numpy as np
import pandas as pd
import pytest

from trader.research import signals as S
from trader.research.evaluate import evaluate, forward_returns, month_ends, signal_correlation
from trader.research.panel import Panel, check_signal_no_lookahead
from trader.universe import load_membership, membership_matrix


@pytest.fixture(scope="module")
def panel():
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2005-01-01", "2010-12-31")
    syms = [f"S{i:03d}" for i in range(120)]
    r = rng.normal(0.0003, 0.02, size=(len(dates), len(syms)))
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=dates, columns=syms)
    volume = pd.DataFrame(1e6, index=dates, columns=syms)
    divs = pd.DataFrame(0.0, index=dates, columns=syms)
    members = pd.DataFrame(True, index=dates, columns=syms)
    return Panel(close, volume, divs, members)


@pytest.mark.parametrize("name", list(S.REGISTRY))
def test_signals_have_no_lookahead(name, panel):
    assert check_signal_no_lookahead(S.REGISTRY[name], panel, n_dates=3) == []


def test_lookahead_detector_catches_future_signal(panel):
    cheat = lambda p: p.tri.shift(-5) / p.tri - 1  # noqa: E731
    assert check_signal_no_lookahead(cheat, panel, n_dates=3)


def test_random_signal_has_no_edge_and_future_signal_does(panel):
    rng = np.random.default_rng(0)
    noise = pd.DataFrame(rng.normal(size=panel.close.shape), index=panel.dates, columns=panel.close.columns)
    r = evaluate(noise, panel)
    assert abs(r["ic_mean"]) < 0.03 and not r["pass_ic"]
    oracle = forward_returns(panel)
    r2 = evaluate(oracle, panel)
    assert r2["ic_mean"] > 0.9 and r2["pass_ic"]


def test_signal_correlation_self_is_one(panel):
    m = S.mom_12_1(panel)
    assert signal_correlation(m, m, panel) == pytest.approx(1.0)


def test_month_ends():
    d = pd.bdate_range("2020-01-01", "2020-03-31")
    me = month_ends(d)
    assert list(me.strftime("%m-%d")) == ["01-31", "02-28", "03-31"]


def test_membership_real_file():
    m = load_membership()
    assert len(m) > 1000
    assert "BRK-B" in set(m["ticker"]) or "BRK.B" not in set(m["ticker"])
    dates = pd.bdate_range("2010-01-01", "2010-01-10")
    mm = membership_matrix(dates, ["AAPL", "ZZZZ"])
    assert mm["AAPL"].all() and not mm["ZZZZ"].any()
