import pandas as pd
import pytest

from trader.market import Market
from trader.store import HoldoutError, MarketStore, decision_time


def test_write_is_idempotent_and_keeps_revisions(cfg, synth):
    prices, actions = synth
    s = MarketStore.from_config(cfg)
    p = prices.drop(columns="known_at")
    assert s.write_prices(p, "test") == len(p)
    assert s.write_prices(p, "test") == 0  # misma descarga otra vez: nada nuevo
    # corrección de un dato: se añade versión, no se pisa
    fix = p.iloc[[5]].copy()
    fix["close"] *= 1.01
    assert s.write_prices(fix, "test", ingested_at=pd.Timestamp("2030-01-01")) == 1
    latest = s.load_prices(["SPY"])
    assert latest.loc[latest["date"] == fix["date"].iloc[0], "close"].iloc[0] == pytest.approx(fix["close"].iloc[0])
    old = s.load_prices(["SPY"], recorded_as_of=pd.Timestamp("2029-01-01"))
    assert old.loc[old["date"] == fix["date"].iloc[0], "close"].iloc[0] == pytest.approx(p.iloc[5]["close"])
    assert s.write_actions(actions.drop(columns="known_at"), "test") == len(actions)
    assert s.write_actions(actions.drop(columns="known_at"), "test") == 0


def test_research_mode_never_loads_holdout(cfg):
    from trader.data.synthetic import make_prices

    prices, actions = make_prices(start="2022-06-01", end="2023-06-30")
    s = MarketStore.from_config(cfg)
    s.write_prices(prices.drop(columns="known_at"), "test")
    m = Market.from_store(s, ["SPY"], mode="research", holdout_start="2023-01-01")
    assert m.dates.max() < pd.Timestamp("2023-01-01")
    m2 = Market.from_store(s, ["SPY"], mode="paper", holdout_start="2023-01-01")
    assert m2.dates.max() > pd.Timestamp("2023-01-01")


def test_view_hides_future_and_unpublished_bar(synth):
    prices, actions = synth
    m = Market(prices, actions)
    d = m.dates[100]
    v = m.view(decision_time(d))
    assert v.today == d
    assert v.history().index.max() == d
    # a mediodía del día d la barra de d aún no es pública
    v_noon = m.view(pd.Timestamp(d) + pd.Timedelta(hours=12))
    assert v_noon.today == m.dates[99]


def test_holdout_error_exists():
    assert issubclass(HoldoutError, RuntimeError)
