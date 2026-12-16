"""Línea de comandos.

    python -m trader data update                 # baja precios de Yahoo (PC de Mario)
    python -m trader backtest spy_trend          # un backtest, queda en el registro de pruebas
    python -m trader benchmarks                  # listones 1 a 3 (2000-2022)
    python -m trader validate                    # exámenes de la fase 0
    python -m trader paper step spy_trend        # procesa los días nuevos en paper
    python -m trader news collect --every 10     # archivo de noticias, cada 10 minutos
    python -m trader news stats
"""
from __future__ import annotations

import argparse
import json
import logging
import sys

import pandas as pd

from trader import metrics, strategies
from trader.config import ROOT, load_config


def _cfg(args):
    local = ROOT / "config" / "local.yaml"
    path = args.config or (local if local.exists() else None)
    return load_config(path)


def _fmt(d: dict) -> str:
    def f(v):
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)
    return "\n".join(f"  {k:<22} {f(v)}" for k, v in d.items())


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "".join("| " + " | ".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |\n"
                   for r in df.itertuples(index=False))
    return head + body


# ============================================================================ datos
def cmd_data_update(args, cfg):
    from trader.data.yahoo import ingest
    from trader.store import MarketStore

    from trader.data import fred
    from trader.data.yahoo import ingest_series

    syms = args.symbols or sorted({cfg["benchmarks"]["spy"], *cfg["benchmarks"]["factor_etfs"]})
    store = MarketStore.from_config(cfg)
    res = ingest(store, syms, start=args.start)
    if not args.symbols:
        res.update(ingest_series(store, cfg["series"]["yahoo"]))
        res.update(fred.ingest(store, cfg["series"]["fred"]))
    store.close()
    print(json.dumps(res, indent=2))


# ============================================================================ backtest
def _market(cfg, symbols, start=None, end=None, mode="research"):
    from trader.market import Market
    from trader.store import MarketStore

    names = list(dict.fromkeys([*strategies.REGIME_SERIES, cfg["engine"].get("cash_rate_series") or ""]))
    store = MarketStore.from_config(cfg, read_only=True)
    try:
        return Market.from_store(store, symbols, start, end, mode=mode, holdout_start=cfg["holdout"]["start"],
                                 series=[n for n in names if n])
    finally:
        store.close()


def run_backtest(cfg, name, start=None, end=None, note=""):
    from trader.engine.engine import Engine
    from trader.runs import RunStore

    factory, syms = strategies.get(name)
    m = _market(cfg, syms, start, end)
    strat = factory()
    eng = Engine(cfg, m, strat)
    eq = eng.run(start, end)
    summ = metrics.summary(eq["equity"], eng.state.totals)
    rs = RunStore.from_config(cfg)
    run_id = rs.new_run("backtest", strat, cfg, note=note)
    rs.finish_run(run_id, eng, summ)
    rs.close()
    return run_id, eq, summ


def cmd_backtest(args, cfg):
    run_id, eq, summ = run_backtest(cfg, args.strategy, args.start, args.end)
    print(f"Ejecución {run_id}\n{_fmt(summ)}")


def cmd_benchmarks(args, cfg):
    """Listones 1 a 3 en el mismo periodo (el común a todos, o el pedido)."""
    rows, curves = [], {}
    for name in ("spy", "spy_trend", "factors"):
        try:
            run_id, eq, summ = run_backtest(cfg, name, args.start, args.end, note="liston")
        except ValueError as e:
            print(f"{name}: sin datos ({e})")
            continue
        curves[name] = eq["equity"]
        rows.append({"estrategia": name, **{k: summ[k] for k in ("start", "end", "cagr", "vol", "sharpe",
                                                                     "max_drawdown", "turnover_per_year", "tax")}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if "spy" in curves:
        for k, c in curves.items():
            if k != "spy":
                print(k, "vs spy (periodo común):", _fmt(metrics.compare(c, curves["spy"])))
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "benchmarks.md").write_text("# Listones 1 a 3\n\n" + _md(df) + "\n", encoding="utf-8")


# ============================================================================ validación
def cmd_validate(args, cfg):
    from trader.store import MarketStore
    from trader.validation.leakage import check_no_lookahead
    from trader.validation.parity import paper_vs_backtest
    from trader.validation.replication import replicate

    report = ["# Exámenes de la fase 0", "", f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}", ""]
    ok_all = True

    # 1) réplica de SPY
    m = _market(cfg, ["SPY"], args.start, args.end)
    store = MarketStore.from_config(cfg, read_only=True)
    ref = store.con.execute("SELECT date, adj_close FROM yahoo_adj_close WHERE symbol='SPY' ORDER BY date").df()
    prices = store.load_prices(["SPY", "MTUM", "QUAL"], args.start, m.dates.max())
    actions = store.load_actions(["SPY", "MTUM", "QUAL"], args.start, m.dates.max())
    series = store.load_series([*strategies.REGIME_SERIES, "^IRX"], args.start, m.dates.max())
    store.close()
    ref = ref.set_index(pd.to_datetime(ref["date"]))["adj_close"]
    rep = replicate(cfg, m, ref)
    ok_all &= rep["ok"]
    report += ["## 1. Réplica de SPY (error < 0,5 % al año)", "", "```", _fmt(rep), "```", ""]

    # 2) anti-fuga
    report += ["## 2. Test anti-fuga", ""]
    for name in strategies.REGISTRY:
        factory, syms = strategies.get(name)
        try:
            mk = _market(cfg, syms, args.start, args.end)
        except ValueError:
            report.append(f"- {name}: sin datos, no se prueba")
            continue
        probs = check_no_lookahead(factory, mk, n_dates=30)
        ok_all &= not probs
        report.append(f"- {name}: {'OK' if not probs else f'FUGA en {len(probs)} fechas'}")
    report.append("")

    # 3) paper == backtest, 20 días
    report += ["## 3. Paper simulado 20 días = backtest", ""]
    for name in strategies.REGISTRY:
        factory, syms = strategies.get(name)
        p = prices[prices["symbol"].isin(syms)]
        a = actions[actions["symbol"].isin(syms)]
        if p.empty:
            continue
        dates = sorted(p["date"].unique())
        par = paper_vs_backtest(cfg, p, a, factory, start=dates[-60], n_days=20, series=series)
        ok_all &= par["ok"]
        report.append(f"- {name}: {'OK' if par['ok'] else 'DISTINTO'} ({_fmt(par).strip()})")
    report += ["", f"**Resultado: {'TODO EN VERDE' if ok_all else 'HAY FALLOS'}**", ""]
    text = "\n".join(report)
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "phase0_validation.md").write_text(text, encoding="utf-8")
    sys.exit(0 if ok_all else 1)


# ============================================================================ fase 1
def cmd_phase1(args, cfg):
    """Examen de la fase 1: Conspiranoico v2 sobre SPY, 2000-2022.

    Pasa si, frente a comprar SPY y con costes e impuestos: caída máxima <= 60 % de la
    de SPY, Sharpe igual o mejor, y no más de 1,5 puntos al año por debajo. Además se
    mira si bate al listón 2 (filtro de tendencia simple)."""
    from trader.runs import RunStore
    from trader.validation.stats import deflated_sharpe

    warm = args.warmup
    curves, rows = {}, []
    for name in strategies.PHASE1:
        run_id, eq, summ = run_backtest(cfg, name, warm, args.end, note="fase1")
        curves[name] = eq["equity"]
    rs = RunStore.from_config(cfg)
    n_trials = max(rs.n_trials("conspiranoico"), 1)
    rs.close()
    periods = [("2000-2022", args.start, args.end), ("2000-2011", args.start, "2011-12-31"),
               ("2012-2022", "2012-01-01", args.end)]
    for label, a, b in periods:
        for name, c in curves.items():
            c = c.loc[pd.Timestamp(a): pd.Timestamp(b) if b else None]
            sm = metrics.summary(c / c.iloc[0])
            rows.append({"periodo": label, "estrategia": name, "cagr": sm["cagr"], "vol": sm["vol"],
                         "sharpe": sm["sharpe"], "max_drawdown": sm["max_drawdown"]})
    df = pd.DataFrame(rows)
    full = df[df["periodo"] == "2000-2022"].set_index("estrategia")
    spy = full.loc["spy"]
    exam = []
    for name in strategies.PHASE1:
        if name == "spy":
            continue
        r = full.loc[name]
        crit = {
            "caida_ok": r["max_drawdown"] >= 0.6 * spy["max_drawdown"],
            "sharpe_ok": r["sharpe"] >= spy["sharpe"],
            "rentab_ok": r["cagr"] >= spy["cagr"] - 0.015,
        }
        beats_trend = name != "spy_trend" and r["sharpe"] > full.loc["spy_trend", "sharpe"] and \
            r["max_drawdown"] >= full.loc["spy_trend", "max_drawdown"] - 0.02
        c = curves[name].loc[pd.Timestamp(args.start):]
        dsr = deflated_sharpe(c.pct_change().dropna(), n_trials=n_trials)["dsr"] if name.startswith("c2") else float("nan")
        exam.append({"estrategia": name, **crit, "pasa": all(crit.values()),
                     "bate_liston_2": beats_trend if name != "spy_trend" else "-", "dsr": dsr})
    ex = pd.DataFrame(exam)
    text = "\n".join([
        "# Examen de la fase 1: Conspiranoico v2 sobre SPY", "",
        f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}. Con costes, impuestos e intereses de la caja.",
        f"Pruebas registradas de la familia conspiranoico: {n_trials}.", "",
        "## Resultados", "", _md(df), "",
        "## Examen (2000-2022 frente a SPY)", "",
        "Pasa si: caída máxima <= 60 % de la de SPY, Sharpe >= SPY y rentabilidad >= SPY - 1,5 puntos.", "",
        _md(ex), ""])
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "phase1.md").write_text(text, encoding="utf-8")


# ============================================================================ paper
def cmd_paper_step(args, cfg):
    from trader.engine.engine import Engine, State
    from trader.runs import RunStore

    factory, syms = strategies.get(args.strategy)
    name = args.name or args.strategy
    rs = RunStore.from_config(cfg)
    run_id, state_json = rs.load_paper(name)
    strat = factory()
    if state_json is None:
        run_id = rs.new_run("paper", strat, cfg, note=f"paper:{name}")
        state = State(cash=float(cfg["engine"]["initial_cash"]))
        first = pd.Timestamp(args.start or pd.Timestamp.now().normalize())
    else:
        state = State.from_json(state_json)
        first = pd.Timestamp(state.last_date) + pd.Timedelta(days=1)
    m = _market(cfg, syms, start=first - pd.DateOffset(years=2), mode="paper")
    eng = Engine(cfg, m, strat, state=state)
    days = [d for d in m.dates if d >= first]
    for d in days:
        eng.step(d)
    if days:
        summ = metrics.summary(eng.equity_frame()["equity"]) if len(days) > 1 else {}
        rs.finish_run(run_id, eng, summ or {"start": str(days[0].date()), "end": str(days[-1].date())})
        rs.save_paper(name, run_id, eng.state.to_json())
    rs.close()
    print(f"Paper '{name}': {len(days)} días nuevos procesados. Último: {eng.state.last_date}")
    if eng.state.pending:
        print("Órdenes propuestas para la próxima apertura:")
        for s, q in eng.state.pending.items():
            print(f"  {'COMPRA' if q > 0 else 'VENTA '} {abs(q):.4f} {s}")


# ============================================================================ noticias
def cmd_news(args, cfg):
    from trader.news.archive import NewsArchive, collect_forever, collect_once

    if args.action == "collect":
        if args.every:
            collect_forever(cfg, args.every)
        else:
            a = NewsArchive.from_config(cfg)
            print(collect_once(cfg, a))
            a.close()
    else:
        a = NewsArchive.from_config(cfg)
        print(a.stats().to_string(index=False))
        a.close()


def main(argv=None):
    p = argparse.ArgumentParser(prog="trader")
    p.add_argument("--config")
    p.add_argument("-v", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("data")
    d.add_argument("action", choices=["update"])
    d.add_argument("--symbols", nargs="*")
    d.add_argument("--start", default="1993-01-01")

    b = sub.add_parser("backtest")
    b.add_argument("strategy")
    b.add_argument("--start")
    b.add_argument("--end")

    bm = sub.add_parser("benchmarks")
    bm.add_argument("--start", default="2000-01-01")
    bm.add_argument("--end")

    v = sub.add_parser("validate")
    v.add_argument("--start", default="2000-01-01")
    v.add_argument("--end")

    f1 = sub.add_parser("phase1")
    f1.add_argument("--warmup", default="1998-01-01", help="inicio del backtest (calentamiento)")
    f1.add_argument("--start", default="2000-01-01", help="inicio de la evaluación")
    f1.add_argument("--end", default=None)

    pp = sub.add_parser("paper")
    pp.add_argument("action", choices=["step"])
    pp.add_argument("strategy")
    pp.add_argument("--name")
    pp.add_argument("--start", help="primer día del paper (solo la primera vez)")

    n = sub.add_parser("news")
    n.add_argument("action", choices=["collect", "stats"])
    n.add_argument("--every", type=float, help="minutos entre recogidas (bucle infinito)")

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.v or args.cmd == "news" else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(message)s")
    cfg = _cfg(args)
    {"data": cmd_data_update, "backtest": cmd_backtest, "benchmarks": cmd_benchmarks,
     "validate": cmd_validate, "phase1": cmd_phase1, "paper": cmd_paper_step, "news": cmd_news}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
