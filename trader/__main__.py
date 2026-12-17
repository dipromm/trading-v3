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
import os
import sys

import numpy as np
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


# ============================================================================ fase 2
def cmd_universe(args, cfg):
    """Descarga de Yahoo todos los tickers que han estado en el S&P 500 desde 1998 y
    mide cuántos faltan (los que faltan son sobre todo empresas desaparecidas)."""
    from trader.data.yahoo import ingest
    from trader.store import MarketStore
    from trader.universe import all_tickers, load_membership

    store = MarketStore.from_config(cfg)
    if args.broad:
        from trader.universe import broad_tickers

        tickers = broad_tickers(store)
    else:
        tickers = all_tickers(since=args.since)
    have = set(store.symbols())
    todo = tickers if args.refresh else [t for t in tickers if t not in have]
    print(f"{len(tickers)} tickers en la lista histórica; {len(todo)} por descargar")
    res = ingest(store, todo, start=args.since) if todo else {}
    have = set(store.symbols())
    store.close()
    if args.broad:
        cov = {"candidatos_form4": len(tickers), "con_precios": sum(t in have for t in tickers),
               "fallidos_ahora": sum(1 for v in res.values() if v == -1)}
        print(json.dumps(cov, indent=2, ensure_ascii=False))
        return
    m = load_membership()
    m = m[m["end_date"] >= pd.Timestamp(args.since)]
    current = m[m["end_date"] > pd.Timestamp.now()]
    gone = m[m["end_date"] <= pd.Timestamp.now()]
    cov = {
        "tickers_total": len(tickers),
        "con_precios": sum(t in have for t in tickers),
        "miembros_actuales_con_precios": f"{current['ticker'].isin(have).mean():.1%}",
        "salidos_del_indice_con_precios": f"{gone['ticker'].isin(have).mean():.1%}",
        "fallidos_ahora": sum(1 for v in res.values() if v == -1),
    }
    print(json.dumps(cov, indent=2, ensure_ascii=False))
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "universe_coverage.json").write_text(json.dumps(cov, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_insiders(args, cfg):
    from trader.data import sec_insiders
    from trader.store import MarketStore

    store = MarketStore.from_config(cfg)
    ua = os.environ.get("SEC_USER_AGENT") or cfg["news"]["sec_user_agent"]
    res = sec_insiders.ingest(store, start_year=args.start_year, user_agent=ua)
    n = store.con.execute("SELECT count(*), count(DISTINCT symbol) FROM insider_trades").fetchall()[0]
    store.close()
    print(json.dumps(res, indent=1))
    print(f"Total: {n[0]} operaciones de {n[1]} símbolos")


def cmd_earnings(args, cfg):
    from trader.data import sec_xbrl
    from trader.store import MarketStore
    from trader.universe import all_tickers

    store = MarketStore.from_config(cfg)
    have = set(store.symbols())
    if args.broad:
        from trader.universe import broad_tickers

        syms = [t for t in broad_tickers(store) if t in have]
    else:
        syms = [t for t in all_tickers(since="2008-01-01") if t in have]
    ua = os.environ.get("SEC_USER_AGENT") or cfg["news"]["sec_user_agent"]
    for kind, fn, table in (("BPA", sec_xbrl.ingest, "eps_facts"), ("acciones", sec_xbrl.ingest_shares, "shares_facts")):
        res = fn(store, syms, user_agent=ua)
        n = store.con.execute(f"SELECT count(*), count(DISTINCT symbol) FROM {table}").fetchall()[0]
        print(f"{kind}: empresas nuevas {len(res)}; sin CIK: {sum(v == -2 for v in res.values())}; "
              f"errores: {sum(v == -1 for v in res.values())}. Total: {n[0]} datos de {n[1]} empresas")
    store.close()


def _load_extras(store, panel, names, cfg, load_from):
    """Carga en el panel los datos de eventos que piden las señales `names`, cortados
    antes del periodo bloqueado."""
    hs = pd.Timestamp(cfg["holdout"]["start"])
    tables = {r[0] for r in store.con.execute("SELECT table_name FROM information_schema.tables").fetchall()}

    def cut(df):
        return df[df["known_at"] < hs]

    want = set(names)
    if want & {"ml_gbm", "ml_gbm_s3", "ml_v2"}:
        from trader.research.ml import V2_SIGNALS

        want |= set(V2_SIGNALS)
    if want & {"insider_buys", "insider_net"}:
        if "insider_trades" in tables:
            from trader.data import sec_insiders

            panel.extras["insiders"] = cut(sec_insiders.load(store))
        else:
            print("Aviso: no hay datos de Form 4; ejecuta antes `python -m trader insiders update`")
    from trader.data import sec_xbrl

    if "pead" in want:
        if "eps_facts" in tables:
            from trader.research.signals import compute_sue

            panel.extras["sue"] = cut(compute_sue(sec_xbrl.quarterly_eps(store)))
        else:
            print("Aviso: no hay datos de resultados; ejecuta antes `python -m trader earnings update`")
    if "net_issuance" in want:
        if "shares_facts" in tables:
            panel.extras["shares"] = cut(sec_xbrl.shares_outstanding(store))
            acts = store.load_actions(list(panel.close.columns), load_from, None)
            panel.extras["splits"] = acts[(acts["kind"] == "split") & (acts["date"] < hs)]
        else:
            print("Aviso: no hay acciones en circulación; ejecuta antes `python -m trader earnings update`")
    if "lazy_prices" in want:
        from trader.data import sec_text

        if "text_sim" in tables:
            panel.extras["text_sim"] = cut(sec_text.load(store))
        else:
            print("Aviso: no hay parecidos de 10-K; ejecuta antes `python -m trader text update`")
    if want & {"asset_growth", "gross_profitability"}:
        if "xbrl_facts" in tables:
            panel.extras["assets"] = cut(sec_xbrl.concept_facts(store, "Assets"))
            panel.extras["gross_profit"] = cut(sec_xbrl.concept_facts(store, "GrossProfit", instant=False))
            panel.extras["gross_profit_annual"] = cut(sec_xbrl.concept_facts(store, "GrossProfit", instant=False,
                                                                             annual=True))
        else:
            print("Aviso: no hay datos de balance; ejecuta antes `python -m trader fundamentals update`")


def cmd_fundamentals(args, cfg):
    from trader.data import sec_xbrl
    from trader.store import MarketStore
    from trader.universe import all_tickers, broad_tickers

    store = MarketStore.from_config(cfg)
    have = set(store.symbols())
    syms = [t for t in (broad_tickers(store) if args.broad else all_tickers(since="2008-01-01")) if t in have]
    ua = os.environ.get("SEC_USER_AGENT") or cfg["news"]["sec_user_agent"]
    for concept in args.concepts:
        res = sec_xbrl.ingest_concept(store, syms, concept, user_agent=ua)
        n = store.con.execute("SELECT count(*), count(DISTINCT symbol) FROM xbrl_facts WHERE concept = ?",
                              [concept]).fetchall()[0]
        print(f"{concept}: empresas nuevas {len(res)}; errores {sum(v == -1 for v in res.values())}; "
              f"total {n[0]} datos de {n[1]} empresas")
    store.close()


def cmd_text(args, cfg):
    from trader.data import sec_text
    from trader.store import MarketStore
    from trader.universe import all_tickers, broad_tickers

    store = MarketStore.from_config(cfg)
    have = set(store.symbols())
    syms = [t for t in (broad_tickers(store) if args.broad else all_tickers(since="2008-01-01")) if t in have]
    if args.limit:
        syms = syms[: args.limit]
    ua = os.environ.get("SEC_USER_AGENT") or cfg["news"]["sec_user_agent"]
    res = sec_text.ingest(store, syms, user_agent=ua)
    n = store.con.execute("SELECT count(*), count(DISTINCT symbol) FROM text_sim").fetchall()[0]
    store.close()
    print(f"10-K: empresas nuevas {len(res)}; sin CIK {sum(v == -2 for v in res.values())}; "
          f"errores {sum(v == -1 for v in res.values())}; total {n[0]} comparaciones de {n[1]} empresas")


def cmd_signals(args, cfg):
    from trader.research import signals as S
    from trader.research.evaluate import evaluate, signal_correlation
    from trader.research.panel import Panel, check_signal_no_lookahead
    from trader.runs import RunStore
    from trader.store import MarketStore
    from trader.universe import all_tickers

    names = args.names or list(S.REGISTRY)
    if args.combo:
        cname = "combo_" + "+".join(args.combo)
        S.REGISTRY[cname] = S.make_combo(args.combo)
        names = list(dict.fromkeys([*args.combo, cname] if args.names == [] else [*names, cname]))
    store = MarketStore.from_config(cfg, read_only=True)
    if args.universe == "broad":
        # solo los que alguna vez tuvieron un año líquido antes del periodo bloqueado (ahorra memoria;
        # quién entra cada día lo decide después el ranking con datos hasta ese día)
        syms = [r[0] for r in store.con.execute(
            """SELECT symbol FROM prices WHERE date >= ? AND date < ? AND close >= 5 AND close * volume >= 1e6
               GROUP BY symbol HAVING count(*) >= 250""",
            [args.load_from, cfg["holdout"]["start"]]).fetchall()]
    else:
        syms = [t for t in all_tickers(since=args.load_from) if t in set(store.symbols())]
    panel = Panel.from_store(store, syms, args.load_from, args.end, cfg["holdout"]["start"], universe=args.universe)
    _load_extras(store, panel, [*names, *(args.combo or [])], cfg, args.load_from)
    store.close()
    print(f"Panel: {panel.close.shape[1]} acciones, {panel.close.shape[0]} días")
    rs = RunStore.from_config(cfg)
    results, sigs = {}, {}
    for name in names:
        fn = S.REGISTRY[name]
        leaks = check_signal_no_lookahead(fn, panel, n_dates=4)
        sig = fn(panel)
        if leaks:  # diagnóstico: qué acciones cambian si se recorta el futuro
            t = leaks[0]
            a, b = sig.loc[t], fn(panel.truncate(t)).loc[t]
            diff = (a - b).abs().where(a.notna() & b.notna(), np.inf).where(a.notna() | b.notna(), 0.0)
            top = diff[diff > 0].sort_values(ascending=False).head(5)
            print(f"FUGA en {name} el {t.date()} ({int((diff > 0).sum())} acciones distintas):")
            for sym in top.index:
                print(f"   {sym}: completo={a[sym]!r} recortado={b[sym]!r}")
        sigs[name] = sig
        r = evaluate(sig, panel, start=args.start, cost_bps=args.cost_bps, min_names=args.min_names)
        r["leak_free"] = not leaks
        results[name] = r

        class _S:  # para el registro de pruebas
            pass
        shim = _S()
        shim.name, shim.params = f"signal_{name}", (lambda: {"h": 21, "cost_bps": args.cost_bps})
        rid = rs.new_run("signal", shim, cfg, family=f"signal_{name}", note="fase2")
        rs.con.execute("UPDATE runs SET summary = ? WHERE run_id = ?",
                       [json.dumps({k: v for k, v in r.items() if k != "detail"}, default=float), rid])
        print(f"{name}: IC {r['ic_mean']:.4f} (t {r['ic_t']:.2f}), top10 neto {r['top10_excess_net_ann']:.2%}/año")
    rs.close()
    cols = ["ic_mean", "ic_t", "spread_ann", "years_q5_beats_q1", "spread_first_half", "spread_second_half",
            "q5_net_2x_ann", "universe_ann", "top10_excess_net_ann", "turnover_top10_month",
            "leak_free", "pass_ic", "pass_years", "pass_costs"]
    table = pd.DataFrame([{"señal": n, **{c: results[n][c] for c in cols}} for n in names])
    corr = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        for b in names:
            corr.loc[a, b] = 1.0 if a == b else signal_correlation(sigs[a], sigs[b], panel, min_names=args.min_names)
    corr = corr.reset_index().rename(columns={"index": "señal"})
    text = "\n".join([
        "# Fase 2: examen de señales (datos gratis)", "",
        f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}. Evaluación desde {args.start}, mensual, "
        f"rentabilidad a 21 días, coste {args.cost_bps} pb por lado.",
        (f"Universo: miembros históricos del S&P 500 con precios en Yahoo ({panel.close.shape[1]} acciones)."
         if args.universe == "sp500" else
         f"Universo amplio: puestos 501-2000 por volumen en dólares cada día (medianas y pequeñas), entre"
         f" {panel.close.shape[1]} acciones con precios en Yahoo. El sesgo de supervivencia aquí es mayor que en el S&P 500."),
        "", "**Aviso: Yahoo no tiene casi ninguna empresa desaparecida, así que estos números son"
        " probablemente optimistas.**", "",
        "## Resultados", "", _md(table), "",
        "Pasa si: IC > 0,02 con t > 3 (pass_ic), el quintil alto gana en >= 2/3 de los años y en las"
        " dos mitades (pass_years), sigue batiendo al universo con el doble de costes (pass_costs),"
        " y correlación < 0,5 con las señales ya aceptadas (tabla de abajo).", "",
        "## Correlación entre señales", "", _md(corr), ""])
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    fname = "phase2_signals.md" if args.universe == "sp500" else f"phase2_signals_{args.universe}.md"
    (out / fname).write_text(text, encoding="utf-8")


# ============================================================================ fase 3: carteras
def cmd_portfolio(args, cfg):
    """Backtest con costes e impuestos de una cesta por ranking (señal ya aprobada en el
    examen) contra SPY y contra el motor de riesgo solo."""
    from trader.engine.engine import Engine
    from trader.research import signals as S
    from trader.research.panel import Panel
    from trader.runs import RunStore
    from trader.store import MarketStore
    from trader.strategies.benchmarks import BuyHold
    from trader.strategies.conspiranoico import ConspiranoicoV2
    from trader.strategies.ranked import RankedBasket

    hs = pd.Timestamp(cfg["holdout"]["start"])
    store = MarketStore.from_config(cfg, read_only=True)
    syms = [r[0] for r in store.con.execute(
        """SELECT symbol FROM prices WHERE date >= ? AND date < ? AND close >= 5 AND close * volume >= 1e6
           GROUP BY symbol HAVING count(*) >= 250""", [args.load_from, hs]).fetchall()]
    panel = Panel.from_store(store, syms, args.load_from, args.end, cfg["holdout"]["start"], universe=args.universe)
    parts = args.signal.split("+")
    _load_extras(store, panel, parts, cfg, args.load_from)
    store.close()
    scores = (S.make_combo(parts) if len(parts) > 1 else S.REGISTRY[args.signal])(panel)
    eligible = panel.universe & scores.notna()
    ever = list(eligible.columns[eligible.any()])
    print(f"Panel: {panel.close.shape[1]} acciones; alguna vez elegibles: {len(ever)}")
    scores, eligible = scores[ever], eligible[ever]
    # la señal no existe antes de que haya datos (XBRL empieza en 2009-2011): el examen
    # empieza el primer fin de mes con al menos 4n acciones elegibles con señal
    covered = eligible.sum(axis=1)
    first = covered[covered >= 4 * args.n].index.min()
    start = max(pd.Timestamp(args.start), (first + pd.offsets.MonthBegin(1)) if pd.notna(first) else pd.Timestamp(args.start))
    print(f"Primer mes con señal suficiente: {first.date() if pd.notna(first) else '-'}; empiezo el {start.date()}")
    # referencia: el universo a partes iguales (sin costes ni impuestos), con miembros del día anterior
    uni_ret = panel.ret.where(panel.universe.shift(1, fill_value=False)).mean(axis=1).fillna(0.0)
    universe_curve = (1 + uni_ret.loc[start:]).cumprod()
    del panel
    m = _market(cfg, sorted(set(ever) | {"SPY"}), args.load_from, args.end)
    strats = {
        "spy": BuyHold("SPY"),
        "c2_votes": ConspiranoicoV2(mode="votes"),
        f"{args.signal}_{args.n}": RankedBasket(scores, eligible, n=args.n, keep=2 * args.n, signal_name=args.signal),
        f"{args.signal}_{args.n}_c2": RankedBasket(scores, eligible, n=args.n, keep=2 * args.n,
                                                    overlay=ConspiranoicoV2(mode="votes"), signal_name=args.signal),
    }
    rows, curves = [], {}
    rs = RunStore.from_config(cfg)
    for label, strat in strats.items():
        eng = Engine(cfg, m, strat)
        eq = eng.run(start, args.end)
        summ = metrics.summary(eq["equity"], eng.state.totals)
        run_id = rs.new_run("backtest", strat, cfg, note=f"fase3:{args.signal}")
        rs.finish_run(run_id, eng, summ)
        curves[label] = eq["equity"]
        fills = pd.DataFrame(eng.fills)
        n_trades = int((fills["shares"] != 0).sum()) if len(fills) else 0
        rows.append({"estrategia": label, "cagr": summ["cagr"], "vol": summ["vol"], "sharpe": summ["sharpe"],
                     "max_drawdown": summ["max_drawdown"], "operaciones": n_trades,
                     **{k: v for k, v in eng.state.totals.items() if k in ("commission", "tax", "traded_value")}})
        print(f"{label}: {summ['cagr']:.2%} al año, Sharpe {summ['sharpe']:.2f}, caída máx {summ['max_drawdown']:.1%}")
    rs.close()
    sm = metrics.summary(universe_curve)
    rows.append({"estrategia": "universo_igual_peso_sin_costes", "cagr": sm["cagr"], "vol": sm["vol"],
                 "sharpe": sm["sharpe"], "max_drawdown": sm["max_drawdown"]})
    curves["universo_igual_peso_sin_costes"] = universe_curve
    halves = []
    mid = start + (pd.Timestamp(args.end) - start) / 2
    for label, c in curves.items():
        for name, part in (("1ª mitad", c.loc[:mid]), ("2ª mitad", c.loc[mid:])):
            sm = metrics.summary(part / part.iloc[0])
            halves.append({"estrategia": label, "periodo": name, "cagr": sm["cagr"], "sharpe": sm["sharpe"],
                           "max_drawdown": sm["max_drawdown"]})
    text = "\n".join([
        f"# Fase 3: cartera por {args.signal}", "",
        f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}. {start.date()} a {args.end}, con costes IBKR, impuestos"
        f" españoles e intereses de la caja. Universo {args.universe}; {args.n} acciones a partes iguales,"
        f" revisión mensual, se mantienen mientras sigan entre las {2 * args.n} mejores.",
        "", "**Aviso: Yahoo casi no tiene empresas desaparecidas: resultado probablemente optimista.**", "",
        "## Resultados", "", _md(pd.DataFrame(rows)), "", "## Por mitades", "", _md(pd.DataFrame(halves)), ""])
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / f"phase3_{args.signal}.md").write_text(text, encoding="utf-8")


# ============================================================================ rotación
def cmd_rotation_update(args, cfg):
    from trader.data.yahoo import ingest
    from trader.store import MarketStore
    from trader.strategies.rotation import all_symbols

    store = MarketStore.from_config(cfg)
    res = ingest(store, all_symbols(), start="1993-01-01")
    store.close()
    print(json.dumps(res, indent=2))


def cmd_rotation_test(args, cfg):
    """Examen de la rotación con ETFs frente a SPY y al motor de riesgo solo (c2_votes).

    Pasa si, con costes e impuestos, en todo el periodo: Sharpe >= SPY y >= c2_votes,
    rentabilidad >= SPY - 1,5 puntos, caída máxima <= 60 % de la de SPY; Sharpe >= SPY en
    las dos mitades; y Sharpe deflactado >= 0,9 contando todas las pruebas de la familia."""
    from trader.engine.engine import Engine
    from trader.runs import RunStore
    from trader.strategies.benchmarks import BuyHold
    from trader.strategies.conspiranoico import ConspiranoicoV2
    from trader.strategies.rotation import EqualWeightAvailable, Rotation, all_symbols
    from trader.validation.stats import deflated_sharpe

    syms = all_symbols()
    m = _market(cfg, syms, args.load_from, args.end)
    have = [s for s in syms if s in m.symbols]
    print(f"ETF con datos: {len(have)}/{len(syms)}; faltan: {sorted(set(syms) - set(have))}")
    strats = {
        "spy": BuyHold("SPY"),
        "c2_votes": ConspiranoicoV2(mode="votes"),
        "todos_igual_peso": EqualWeightAvailable(have),
        "rot5": Rotation(n=5, keep=8, symbols=have, label="rot5"),
        "rot5_va": Rotation(n=5, keep=8, vol_adjust=True, symbols=have, label="rot5_va"),
        "rot5_c2": Rotation(n=5, keep=8, overlay=ConspiranoicoV2(mode="votes"), symbols=have, label="rot5_c2"),
    }
    rows, curves = [], {}
    rs = RunStore.from_config(cfg)
    for label, strat in strats.items():
        eng = Engine(cfg, m, strat)
        eq = eng.run(args.start, args.end)
        summ = metrics.summary(eq["equity"], eng.state.totals)
        fam = "rotation" if label.startswith("rot") else None
        rs.finish_run(rs.new_run("backtest", strat, cfg, family=fam, note="rotacion"), eng, summ)
        curves[label] = eq["equity"]
        fills = pd.DataFrame(eng.fills)
        rows.append({"estrategia": label, "cagr": summ["cagr"], "vol": summ["vol"], "sharpe": summ["sharpe"],
                     "max_drawdown": summ["max_drawdown"],
                     "operaciones": int((fills["shares"] != 0).sum()) if len(fills) else 0,
                     **{k: v for k, v in eng.state.totals.items() if k in ("commission", "tax", "traded_value")}})
        print(f"{label}: {summ['cagr']:.2%} al año, Sharpe {summ['sharpe']:.2f}, caída máx {summ['max_drawdown']:.1%}")
    n_trials = max(rs.n_trials("rotation"), 1)
    rs.close()
    full = pd.DataFrame(rows).set_index("estrategia")
    start = curves["spy"].index[0]
    mid = start + (curves["spy"].index[-1] - start) / 2
    halves, half_sh = [], {}
    for label, c in curves.items():
        for name, part in (("1ª mitad", c.loc[:mid]), ("2ª mitad", c.loc[mid:])):
            sm = metrics.summary(part / part.iloc[0])
            half_sh[(label, name)] = sm["sharpe"]
            halves.append({"estrategia": label, "periodo": name, "cagr": sm["cagr"], "sharpe": sm["sharpe"],
                           "max_drawdown": sm["max_drawdown"]})
    spy, c2 = full.loc["spy"], full.loc["c2_votes"]
    exam = []
    for label in [k for k in strats if k.startswith("rot")]:
        r = full.loc[label]
        crit = {
            "sharpe_ok": r["sharpe"] >= spy["sharpe"] and r["sharpe"] >= c2["sharpe"],
            "rentab_ok": r["cagr"] >= spy["cagr"] - 0.015,
            "caida_ok": r["max_drawdown"] >= 0.6 * spy["max_drawdown"],
            "mitades_ok": all(half_sh[(label, h)] >= half_sh[("spy", h)] for h in ("1ª mitad", "2ª mitad")),
        }
        dsr = deflated_sharpe(curves[label].pct_change().dropna(), n_trials=n_trials)["dsr"]
        crit["dsr_ok"] = dsr >= 0.9
        exam.append({"estrategia": label, **crit, "dsr": dsr, "pasa": all(crit.values())})
    text = "\n".join([
        "# Rotación entre mercados con ETFs", "",
        f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}. {args.start} a {args.end}, con costes IBKR, impuestos"
        f" españoles e intereses de la caja. ETF con datos: {len(have)}. Pruebas de la familia rotación: {n_trials}.",
        "", "## Resultados", "", _md(pd.DataFrame(rows)), "", "## Por mitades", "", _md(pd.DataFrame(halves)), "",
        "## Examen", "",
        "Pasa si: Sharpe >= SPY y >= c2_votes, rentabilidad >= SPY - 1,5 puntos, caída máxima <= 60 % de la"
        " de SPY, Sharpe >= SPY en las dos mitades y Sharpe deflactado >= 0,9.", "", _md(pd.DataFrame(exam)), ""])
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "rotation.md").write_text(text, encoding="utf-8")


# ============================================================================ radar de sucesos
def cmd_radar_update(args, cfg):
    from trader.data import gdelt

    con = gdelt.connect(cfg)
    end = min(pd.Timestamp(args.end), pd.Timestamp(cfg["holdout"]["start"]) - pd.Timedelta(days=1))
    res = gdelt.ingest(con, args.start, f"{end:%Y-%m-%d}")
    n = con.execute("SELECT count(*), min(date), max(date) FROM gdelt_country_day").fetchall()[0]
    con.close()
    print(json.dumps({**res, "rows": n[0], "first": str(n[1]), "last": str(n[2])}, indent=2))


def cmd_radar_test(args, cfg):
    """Examen del Radar de sucesos (GDELT -> países y materias primas)."""
    from trader.data import gdelt
    from trader.engine.engine import Engine
    from trader.research import radar as R
    from trader.runs import RunStore
    from trader.strategies.benchmarks import BuyHold
    from trader.strategies.rotation import Rotation, all_symbols

    con = gdelt.connect(cfg, read_only=True)
    raw = gdelt.load(con)
    con.close()
    raw = raw[raw["date"] < pd.Timestamp(cfg["holdout"]["start"])]
    if raw.empty:
        raise SystemExit("No hay datos de GDELT: ejecuta antes `radar update`")
    print(f"GDELT: {len(raw)} filas país-día, {raw['date'].min().date()} a {raw['date'].max().date()}")
    syms = all_symbols()
    m = _market(cfg, syms, args.load_from, args.end)
    have = [s for s in syms if s in m.symbols]
    view = m.view(m.dates[-1] + pd.Timedelta(hours=23))
    tri = view.total_return_index(have)
    dates = tri.index
    scores = R.country_scores(raw, dates)
    tilt = R.etf_tilt(scores)
    me = dates[(dates + pd.offsets.BDay(1)).month != dates.month]
    me = me[(me >= pd.Timestamp(args.start)) & (me <= pd.Timestamp(args.end))]
    # 1) países
    cty = [e for e in R.COUNTRY_ETF.values() if e in have and e in tilt]
    sig = tilt[cty]
    ic = R.monthly_ic(sig, tri[cty], me)
    yrs = ic.groupby(ic.index.year).mean()
    half = ic.index[len(ic) // 2] if len(ic) else None
    p = R.placebo_p(sig, tri[cty], me, n=args.placebo) if len(ic) else float("nan")
    ic_t = ic.mean() / ic.std(ddof=1) * np.sqrt(len(ic)) if len(ic) > 2 else float("nan")
    countries = {"meses": len(ic), "etf_paises": len(cty), "ic_mean": ic.mean(), "ic_t": ic_t,
                 "anos_ic_positivo": (yrs > 0).mean(), "ic_1a_mitad": ic.loc[:half].mean(),
                 "ic_2a_mitad": ic.loc[half:].mean(), "placebo_p": p}
    countries["pasa"] = bool(countries["ic_mean"] > 0.02 and ic_t > 3 and countries["anos_ic_positivo"] >= 2 / 3
                             and countries["ic_1a_mitad"] > 0 and countries["ic_2a_mitad"] > 0 and p < 0.05)
    # 2) y 3) materias primas: serie temporal
    ts_rows = []
    fwd = tri.reindex(me).pct_change().shift(-1)
    for label, col, etfs in (("petroleo", "__oil_conflict__", R.OIL_ETFS), ("oro", "__world_conflict__", R.GOLD_ETFS)):
        x = scores[col].reindex(me) if col in scores else pd.Series(dtype=float)
        for e in [e for e in etfs if e in have]:
            d = pd.concat([x, fwd[e]], axis=1, keys=["x", "r"]).dropna()
            if len(d) < 24:
                continue
            corr = d["x"].corr(d["r"])
            t = corr * np.sqrt((len(d) - 2) / max(1e-12, 1 - corr ** 2))
            hi, lo = d.loc[d["x"] > 1, "r"], d.loc[d["x"] <= 1, "r"]
            ts_rows.append({"hipotesis": label, "etf": e, "meses": len(d), "corr": corr, "t": t,
                            "ret_mes_alerta": hi.mean(), "meses_alerta": len(hi), "ret_mes_normal": lo.mean(),
                            "pasa": bool(corr > 0 and t > 3)})
    # 4) rotación con y sin el empujón del radar
    start = me[0] + pd.offsets.BDay(1)
    strats = {"spy": BuyHold("SPY"), "rot5": Rotation(n=5, keep=8, symbols=have, label="rot5"),
              "rot5_radar": Rotation(n=5, keep=8, symbols=have, tilt=tilt, tilt_weight=0.5, label="rot5_radar")}
    rows = []
    rs = RunStore.from_config(cfg)
    for label, strat in strats.items():
        eng = Engine(cfg, m, strat)
        eq = eng.run(start, args.end)
        summ = metrics.summary(eq["equity"], eng.state.totals)
        rs.finish_run(rs.new_run("backtest", strat, cfg, family="rotation" if label != "spy" else None,
                                 note="radar"), eng, summ)
        rows.append({"estrategia": label, "cagr": summ["cagr"], "vol": summ["vol"], "sharpe": summ["sharpe"],
                     "max_drawdown": summ["max_drawdown"], "tax": eng.state.totals.get("tax")})
        print(f"{label}: {summ['cagr']:.2%} al año, Sharpe {summ['sharpe']:.2f}")
    rs.close()
    text = "\n".join([
        "# Radar de sucesos (GDELT)", "",
        f"Fecha: {pd.Timestamp.now():%Y-%m-%d %H:%M}. Meses {me[0].date()} a {me[-1].date()}."
        " Antes de 2013-04 GDELT es un archivo reconstruido (fecha de conocimiento aproximada).", "",
        "## 1. Países: noticias que mejoran -> bolsa que mejora el mes siguiente", "",
        "Pasa si IC > 0,02, t > 3, IC positivo en >= 2/3 de los años y en las dos mitades, y placebo"
        " (barajando países) p < 0,05.", "", _md(pd.DataFrame([countries])), "",
        "IC medio por año:", "", _md(yrs.rename("ic").reset_index().rename(columns={"index": "año"})), "",
        "## 2-3. Conflicto -> petróleo y oro (mes siguiente)", "", _md(pd.DataFrame(ts_rows)), "",
        "## 4. Rotación con el empujón del radar (peso 0,5 z)", "", _md(pd.DataFrame(rows)), ""])
    print(text)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "radar.md").write_text(text, encoding="utf-8")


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
        first = pd.Timestamp(args.start) if args.start else None
    else:
        state = State.from_json(state_json)
        first = pd.Timestamp(state.last_date) + pd.Timedelta(days=1)
    anchor = first if first is not None else pd.Timestamp.now().normalize()
    m = _market(cfg, syms, start=anchor - pd.DateOffset(years=2), mode="paper")
    if first is None:  # paper nuevo: empieza en la última barra ya cerrada
        first = m.dates[-1]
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

    un = sub.add_parser("universe")
    un.add_argument("action", choices=["update"])
    un.add_argument("--since", default="1998-01-01")
    un.add_argument("--refresh", action="store_true", help="volver a bajar también los que ya están")
    un.add_argument("--broad", action="store_true",
                    help="universo amplio: todos los emisores con Form 4 (hace falta `insiders update` antes)")

    ip = sub.add_parser("insiders")
    ip.add_argument("action", choices=["update"])
    ip.add_argument("--start-year", type=int, default=2006)  # la SEC no tiene ZIP anteriores

    ea = sub.add_parser("earnings")
    ea.add_argument("action", choices=["update"])
    ea.add_argument("--broad", action="store_true", help="también medianas y pequeñas (universo amplio)")

    sg = sub.add_parser("signals")
    sg.add_argument("action", choices=["test"])
    sg.add_argument("names", nargs="*")
    sg.add_argument("--load-from", default="1998-01-01")
    sg.add_argument("--start", default="2000-01-01")
    sg.add_argument("--end")
    sg.add_argument("--cost-bps", type=float, default=10.0)
    sg.add_argument("--min-names", type=int, default=50, help="mínimo de acciones por fecha")
    sg.add_argument("--universe", choices=["sp500", "broad"], default="sp500")
    sg.add_argument("--combo", nargs="+", help="evalúa también la media de z de estas señales")

    fu = sub.add_parser("fundamentals")
    fu.add_argument("action", choices=["update"])
    fu.add_argument("--broad", action="store_true")
    fu.add_argument("--concepts", nargs="+", default=["Assets", "GrossProfit"])

    tx = sub.add_parser("text")
    tx.add_argument("action", choices=["update"])
    tx.add_argument("--broad", action="store_true")
    tx.add_argument("--limit", type=int, help="solo las primeras N empresas (prueba)")

    pf = sub.add_parser("portfolio")
    pf.add_argument("action", choices=["test"])
    pf.add_argument("--signal", default="net_issuance")
    pf.add_argument("--universe", choices=["sp500", "broad"], default="broad")
    pf.add_argument("--n", type=int, default=25)
    pf.add_argument("--load-from", default="2004-01-01")
    pf.add_argument("--start", default="2006-01-01")
    pf.add_argument("--end", default="2022-12-31")

    ro = sub.add_parser("rotation")
    ro_sub = ro.add_subparsers(dest="action", required=True)
    ro_sub.add_parser("update").set_defaults(func=cmd_rotation_update)
    rt = ro_sub.add_parser("test")
    rt.add_argument("--load-from", default="1998-01-01")
    rt.add_argument("--start", default="2004-01-01")
    rt.add_argument("--end", default="2022-12-31")
    rt.set_defaults(func=cmd_rotation_test)

    ra = sub.add_parser("radar")
    ra_sub = ra.add_subparsers(dest="action", required=True)
    ru = ra_sub.add_parser("update")
    ru.add_argument("--start", default="2006-01-01")
    ru.add_argument("--end", default="2022-12-31")
    ru.set_defaults(func=cmd_radar_update)
    rr = ra_sub.add_parser("test")
    rr.add_argument("--load-from", default="2005-01-01")
    rr.add_argument("--start", default="2007-01-31")
    rr.add_argument("--end", default="2022-12-31")
    rr.add_argument("--placebo", type=int, default=200)
    rr.set_defaults(func=cmd_radar_test)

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
     "validate": cmd_validate, "phase1": cmd_phase1, "universe": cmd_universe, "signals": cmd_signals, "portfolio": cmd_portfolio, "fundamentals": cmd_fundamentals, "text": cmd_text,
     "insiders": cmd_insiders, "earnings": cmd_earnings, "rotation": lambda a, c: a.func(a, c), "radar": lambda a, c: a.func(a, c),
     "paper": cmd_paper_step, "news": cmd_news}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
