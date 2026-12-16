import pandas as pd
import pytest

from trader.engine.engine import Engine
from trader.market import Market
from trader.news.archive import NewsArchive, _id
from trader.runs import RunStore
from trader.strategies.benchmarks import BuyHold


def test_news_archive_dedup_keeps_first_received(tmp_path):
    a = NewsArchive(tmp_path / "news.duckdb")
    item = {"id": _id("sec", "x"), "source": "sec", "title": "8-K - ACME (0001) (Filer)",
            "published_at": pd.Timestamp("2026-12-16 10:00")}
    assert a.add([item]) == 1
    first = a.con.execute("SELECT received_at FROM news").fetchone()[0]
    assert a.add([item, item]) == 0
    assert a.con.execute("SELECT received_at FROM news").fetchone()[0] == first
    assert a.known_ids([item["id"], "nope"]) == {item["id"]}


def test_run_registry_and_holdout_lock(cfg, synth):
    prices, actions = synth
    m = Market(prices, actions)
    rs = RunStore.from_config(cfg)
    strat = BuyHold("SPY")
    eng = Engine(cfg, m, strat)
    eng.run()
    rid = rs.new_run("backtest", strat, cfg)
    rs.finish_run(rid, eng, {"start": "2015-01-01", "end": "2016-12-30"})
    assert rs.n_trials() == 1
    assert rs.con.execute("SELECT count(*) FROM equity WHERE run_id = ?", [rid]).fetchone()[0] == len(m.dates)
    rs.unlock_holdout("Mario", "examen fase 3")
    with pytest.raises(RuntimeError):
        rs.unlock_holdout("Mario", "otra vez")


def test_errors_never_keep_api_keys():
    from trader.news.archive import _scrub

    msg = "401 Client Error: Unauthorized for url: https://finnhub.io/api/v1/news?category=general&token=abc123"
    assert "abc123" not in _scrub(msg)
