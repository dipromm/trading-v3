"""Llena un almacén con datos sintéticos para probar los comandos sin internet.

    python scripts/seed_synthetic.py --data-dir /tmp/trader-demo
    python -m trader --config <yaml con paths.data_dir> benchmarks
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trader.data.synthetic import make_prices, make_series  # noqa: E402
from trader.store import MarketStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--end", default="2026-12-15")
    a = ap.parse_args()
    Path(a.data_dir).mkdir(parents=True, exist_ok=True)
    s = MarketStore(Path(a.data_dir) / "market.duckdb")
    prices, actions = make_prices(start="1999-01-01", end=a.end)
    s.write_prices(prices.drop(columns="known_at"), "synthetic")
    s.write_actions(actions.drop(columns="known_at"), "synthetic")
    s.write_series(make_series(start="1999-01-01", end=a.end), "synthetic")
    # "adj close" de referencia: rentabilidad total exacta
    import pandas as pd

    from trader.market import Market

    m = Market(prices, actions)
    tri = m.view(m.dates[-1] + pd.Timedelta(hours=23)).total_return_index(["SPY"])["SPY"]
    adj = pd.DataFrame({"symbol": "SPY", "date": tri.index, "adj_close": tri.values * 100})
    s.con.execute("CREATE TABLE IF NOT EXISTS yahoo_adj_close (symbol VARCHAR, date DATE, adj_close DOUBLE)")
    s.con.register("adj", adj)
    s.con.execute("INSERT INTO yahoo_adj_close SELECT * FROM adj")
    s.close()
    print("ok", len(prices), "barras")


if __name__ == "__main__":
    main()
