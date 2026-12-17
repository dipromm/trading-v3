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


def _fake_insiders(panel, rng):
    rows = []
    for i in range(400):
        d = panel.dates[rng.integers(300, len(panel.dates) - 30)]
        rows.append({"symbol": panel.close.columns[rng.integers(0, 120)], "owner_cik": str(rng.integers(0, 60)),
                     "code": "P" if rng.random() < 0.4 else "S", "value": float(rng.uniform(5e3, 5e5)),
                     "is_officer": bool(rng.random() < 0.5), "trans_date": d - pd.Timedelta(days=2),
                     "filing_date": d, "known_at": d + pd.offsets.BDay(1) + pd.Timedelta(hours=21, minutes=30)})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("name", ["insider_buys", "insider_net"])
def test_insider_signals_no_lookahead(name, panel):
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members,
              {"insiders": _fake_insiders(panel, np.random.default_rng(1))})
    sig = S.REGISTRY[name](p)
    assert (sig.fillna(0) != 0).any().any()
    assert check_signal_no_lookahead(S.REGISTRY[name], p, n_dates=5) == []


def test_insider_event_lands_the_day_after_filing(panel):
    d = panel.dates[400]
    ev = pd.DataFrame([{"symbol": "S001", "owner_cik": "1", "code": "P", "value": 1e5, "is_officer": False,
                        "trans_date": d, "filing_date": d,
                        "known_at": panel.dates[401] + pd.Timedelta(hours=21, minutes=30)}])
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"insiders": ev})
    sig = S.insider_buys(p)["S001"]
    assert np.isnan(sig.loc[panel.dates[400]]) and sig.loc[panel.dates[401]] == 1  # antes: sin datos aún


def test_routine_insider_is_flagged():
    from trader.research.signals import mark_routine

    dates = pd.to_datetime(["2010-03-05", "2011-03-07", "2012-03-06", "2013-03-04", "2013-07-01"])
    t = pd.DataFrame({"owner_cik": "9", "trans_date": dates})
    assert list(mark_routine(t)) == [False, False, False, True, False]


def test_parse_sec_form345_zip():
    import io
    import zipfile

    from trader.data.sec_insiders import parse_quarter_zip

    sub = "ACCESSION_NUMBER\tFILING_DATE\tPERIOD_OF_REPORT\tDOCUMENT_TYPE\tISSUERCIK\tISSUERNAME\tISSUERTRADINGSYMBOL\n" \
          "A1\t05-MAR-2015\t03-MAR-2015\t4\t320193\tAPPLE INC\taapl\n" \
          "A2\t05-MAR-2015\t03-MAR-2015\t3\t320193\tAPPLE INC\taapl\n"
    own = "ACCESSION_NUMBER\tRPTOWNERCIK\tRPTOWNERNAME\tRPTOWNER_RELATIONSHIP\tRPTOWNER_TITLE\n" \
          "A1\t111\tDOE JOHN\tDirector,Officer\tCFO\n"
    tr = "ACCESSION_NUMBER\tNONDERIV_TRANS_SK\tTRANS_DATE\tTRANS_CODE\tTRANS_SHARES\tTRANS_PRICEPERSHARE\n" \
         "A1\t1\t03-MAR-2015\tP\t1000\t120.5\nA1\t2\t03-MAR-2015\tM\t50\t10\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("SUBMISSION.tsv", sub)
        z.writestr("REPORTINGOWNER.tsv", own)
        z.writestr("NONDERIV_TRANS.tsv", tr)
    df = parse_quarter_zip(buf.getvalue(), "2015q1")
    assert len(df) == 1
    r = df.iloc[0]
    assert r["symbol"] == "AAPL" and r["code"] == "P" and r["is_officer"] and r["is_director"]
    assert r["value"] == pytest.approx(120500)
    assert r["known_at"] == pd.Timestamp("2015-03-06 21:30")


def test_sue_and_pead(panel):
    from trader.research.signals import compute_sue, pead

    rows = []
    rng = np.random.default_rng(2)
    for sym in panel.close.columns[:60]:
        for k, q in enumerate(pd.date_range("2005-03-31", "2010-06-30", freq="QE")):
            filed = q + pd.Timedelta(days=35)
            rows.append({"symbol": sym, "period_end": q, "value": 1 + 0.02 * k + rng.normal(0, 0.1),
                         "filed": filed, "known_at": filed + pd.offsets.BDay(1) + pd.Timedelta(hours=21, minutes=30)})
    eps = pd.DataFrame(rows)
    sue = compute_sue(eps)
    assert len(sue) > 0 and sue["sue"].notna().all()
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"sue": sue})
    sig = pead(p)
    assert sig.notna().any().any()
    assert check_signal_no_lookahead(pead, p, n_dates=5) == []


def test_sec_loaders_work_on_read_only_store_without_tables(tmp_path):
    from trader.store import MarketStore
    from trader.data import sec_insiders, sec_xbrl
    p = tmp_path / "m.duckdb"
    MarketStore(p).con.close()
    ro = MarketStore(p, read_only=True)
    assert sec_insiders.load(ro).empty
    assert sec_xbrl.quarterly_eps(ro).empty


@pytest.mark.parametrize("name", ["insider_buys", "insider_net"])
def test_insider_signals_no_lookahead_with_messy_real_world_rows(name, panel):
    """Como en la SEC: importes enormes, presentaciones con años de retraso, fechas vacías
    y directivos que operan cada año en el mismo mes."""
    rng = np.random.default_rng(7)
    df = _fake_insiders(panel, rng)
    df["value"] = np.exp(rng.uniform(8, 21, len(df)))
    late = rng.random(len(df)) < 0.15
    df.loc[late, "trans_date"] = df.loc[late, "trans_date"] - pd.to_timedelta(rng.integers(300, 1200, late.sum()), unit="D")
    df.loc[rng.random(len(df)) < 0.02, "known_at"] = pd.NaT
    yearly = []
    for y in range(6):  # un directivo rutinario que compra cada marzo
        d = panel.dates[min(300 + 252 * y, len(panel.dates) - 40)]
        yearly.append({**df.iloc[0].to_dict(), "owner_cik": "R", "code": "P", "trans_date": d,
                       "filing_date": d, "known_at": d + pd.offsets.BDay(1) + pd.Timedelta(hours=21, minutes=30)})
    df = pd.concat([df, pd.DataFrame(yearly)], ignore_index=True)
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"insiders": df})
    assert check_signal_no_lookahead(S.REGISTRY[name], p, n_dates=12) == []


def test_routine_flag_ignores_past_trades_published_later():
    """Una compra de hace un año que se presentó tarde (después de hoy) no puede hacer
    "rutinario" a un directivo hoy: entonces aún no se sabía."""
    def row(td, known):
        return {"owner_cik": "X", "trans_date": pd.Timestamp(td), "known_at": pd.Timestamp(known)}
    tr = pd.DataFrame([row("2010-03-10", "2010-03-12"), row("2011-03-10", "2011-03-12"),
                       row("2012-03-10", "2014-01-01"),  # presentada con retraso
                       row("2013-03-10", "2013-03-12")])
    assert not S.mark_routine(tr).iloc[3]
    tr.loc[2, "known_at"] = pd.Timestamp("2012-03-12")
    assert S.mark_routine(tr).iloc[3]


@pytest.mark.parametrize("name", ["insider_buys", "insider_net"])
def test_insider_signals_no_lookahead_when_data_starts_late(name, panel):
    """Los datos de la SEC empiezan en 2006 y el panel antes: recortar antes del primer
    evento no puede cambiar la señal (NaN en ambos casos)."""
    df = _fake_insiders(panel, np.random.default_rng(3))
    df = df[df["known_at"] > panel.dates[600]]
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"insiders": df})
    sig = S.REGISTRY[name](p)
    assert sig.loc[: panel.dates[590]].isna().all().all()
    for t in (panel.dates[400], panel.dates[700]):
        part = S.REGISTRY[name](p.truncate(t)).loc[t]
        assert part.isna().equals(sig.loc[t].isna())


def test_dollar_volume_band_excludes_the_biggest_and_uses_only_the_past():
    from trader.universe import dollar_volume_band
    idx = pd.bdate_range("2010-01-01", periods=100)
    close = pd.DataFrame(10.0, index=idx, columns=[f"S{i}" for i in range(10)])
    vol = pd.DataFrame({f"S{i}": float(1000 * (10 - i)) for i in range(10)}, index=idx)  # S0 el mayor
    band = dollar_volume_band(close, vol, lo=2, hi=6, window=10)
    assert list(band.columns[band.iloc[-1]]) == ["S2", "S3", "S4", "S5"]
    vol2 = vol.copy()
    vol2.iloc[-1, -1] = 1e9  # el último día S9 se dispara
    early = dollar_volume_band(close.iloc[:-1], vol2.iloc[:-1], lo=2, hi=6, window=10)
    assert early.equals(dollar_volume_band(close, vol2, lo=2, hi=6, window=10).iloc[:-1])


def test_div_month_flags_the_month_before_a_quarterly_dividend(panel):
    divs = panel.dividends.copy()
    ex = list(range(20, len(panel.dates), 63))
    divs.iloc[ex, 0] = 0.5  # S000 paga cada trimestre
    p = Panel(panel.close, panel.volume, divs, panel.members)
    sig = S.div_month(p)
    t = ex[6] - 5  # 5 días antes de su próximo ex-dividendo
    assert sig.iat[t, 0] == 4 and sig.iat[t, 1] == 0
    assert sig.iat[ex[6] + 30, 0] == 0  # justo después de pagar, no espera otro en 21 días


def _fake_shares(panel, split_sym="S001"):
    rows = []
    for k, sym in enumerate(panel.close.columns[:40]):
        n = 1e8
        for q in range(0, 24):
            end = panel.dates[0] + pd.Timedelta(days=91 * q)
            n *= 0.99 if k % 2 else 1.02
            rows.append({"symbol": sym, "period_end": end, "value": n, "filed": end + pd.Timedelta(days=35),
                         "known_at": end + pd.Timedelta(days=36, hours=21, minutes=30)})
    df = pd.DataFrame(rows)
    split_day = panel.dates[700]
    df.loc[(df["symbol"] == split_sym) & (df["period_end"] > split_day), "value"] *= 2
    splits = pd.DataFrame([{"symbol": split_sym, "date": split_day, "kind": "split", "value": 2.0,
                            "known_at": split_day + pd.Timedelta(hours=13)}])
    return df, splits


def test_net_issuance_rewards_buybacks_and_ignores_splits(panel):
    sh, spl = _fake_shares(panel)
    iss = S.compute_issuance(sh, spl)
    s1 = iss[iss["symbol"] == "S001"]["iss"]  # recompra 1 % por trimestre + split 2:1
    assert np.allclose(s1, 4 * np.log(0.99), atol=1e-9)
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"shares": sh, "splits": spl})
    sig = S.net_issuance(p).iloc[-1]
    assert sig["S001"] > 0 > sig["S000"]
    assert check_signal_no_lookahead(S.net_issuance, p, n_dates=6) == []


def test_balance_sheet_signals_have_no_lookahead_and_sensible_direction(panel):
    at, _ = _fake_shares(panel, split_sym="NONE")  # S000 crece 2 %/trim., S001 encoge 1 %
    gp = at.assign(value=at["value"] * np.where(at["symbol"] == "S000", 0.05, 0.10))
    gp["period_start"] = gp["period_end"] - pd.Timedelta(days=90)
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members,
              {"assets": at, "gross_profit": gp, "gross_profit_annual": gp.iloc[:0]})
    ag, gpa = S.asset_growth(p).iloc[-1], S.gross_profitability(p).iloc[-1]
    assert ag["S001"] > ag["S000"] and gpa["S001"] > gpa["S000"]
    for name in ("asset_growth", "gross_profitability"):
        assert check_signal_no_lookahead(S.REGISTRY[name], p, n_dates=5) == []


def test_gross_profitability_ties_in_assets_publication_do_not_depend_on_history(panel):
    """Una empresa publica dos balances a la vez (el del año y el comparativo anterior):
    debe usar siempre el más reciente, con todo el histórico o recortado."""
    at, _ = _fake_shares(panel, split_sym="NONE")
    at = at[at["symbol"] == "S000"].copy()
    dup = at.copy()
    dup["period_end"] = dup["period_end"] - pd.Timedelta(days=365)
    dup["value"] = dup["value"] * 3
    at = pd.concat([dup, at]).sample(frac=1.0, random_state=1)  # desordenado
    gp = at[at["value"] < 2e8].drop_duplicates("known_at").assign(value=lambda d: d["value"] * 0.1)
    gp["period_start"] = gp["period_end"] - pd.Timedelta(days=90)
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members,
              {"assets": at, "gross_profit": gp.iloc[:0], "gross_profit_annual": gp})
    assert check_signal_no_lookahead(S.gross_profitability, p, n_dates=12) == []


def test_ml_gbm_walk_forward_has_no_lookahead(panel):
    from trader.research.ml import ml_gbm

    sig = ml_gbm(panel)
    assert sig.loc["2008-03-31":].notna().any().any()  # predice tras 3 años
    assert sig.loc[:"2007-12-31"].isna().all().all()
    assert check_signal_no_lookahead(ml_gbm, panel, n_dates=3) == []


def test_lazy_prices_text_similarity_and_no_lookahead(panel):
    from trader.data.sec_text import cosine, words

    a = words("<p>The company sells widgets and gadgets.</p>")
    assert abs(cosine(a, a) - 1) < 1e-12 and cosine(a, words("risk factors litigation")) == 0
    rows = []
    for k, sym in enumerate(panel.close.columns[:30]):
        for y in range(2005, 2011):
            f = pd.Timestamp(f"{y}-03-01") + pd.Timedelta(days=k)
            rows.append({"symbol": sym, "filed": f, "prev_filed": f - pd.Timedelta(days=365),
                         "cosine": 0.5 + k / 100, "n_words": 1000,
                         "known_at": f + pd.offsets.BDay(1) + pd.Timedelta(hours=21, minutes=30)})
    p = Panel(panel.close, panel.volume, panel.dividends, panel.members, {"text_sim": pd.DataFrame(rows)})
    sig = S.lazy_prices(p).iloc[-1]
    assert sig["S029"] > sig["S000"]
    assert check_signal_no_lookahead(S.lazy_prices, p, n_dates=5) == []
