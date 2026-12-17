import numpy as np
import pandas as pd

from trader.market import Market
from trader.strategies.rotation import DEFENSIVE, Rotation


def _market(drifts: dict[str, float], start="2010-01-01", end="2012-06-30"):
    dates = pd.bdate_range(start, end)
    rows = []
    for k, mu in drifts.items():
        c = 100.0 * np.exp(mu * np.arange(len(dates)))
        rows.append(pd.DataFrame({"symbol": k, "date": dates, "open": c, "high": c, "low": c, "close": c,
                                  "volume": 1e6, "known_at": dates + pd.Timedelta(hours=21, minutes=30)}))
    return Market(pd.concat(rows)), dates


def _month_end(dates, i=-1):
    me = dates[dates.to_series().groupby(dates.to_period("M")).transform("max") == dates]
    return me[i]


def test_rotation_picks_strongest_trending_and_fills_with_defensive():
    m, dates = _market({"A": 0.002, "B": 0.001, "C": -0.001, "D": 0.0015, DEFENSIVE: 0.0002})
    strat = Rotation(n=4, keep=4, symbols=["A", "B", "C", "D", DEFENSIVE])
    view = m.view(_month_end(dates) + pd.Timedelta(hours=22))
    t = strat.target_weights(view, {"holdings": {}, "weights": {}})
    # C baja: no pasa el filtro; su hueco va al refugio
    assert set(t) == {"A", "B", "D", DEFENSIVE}
    assert abs(t[DEFENSIVE] - 0.25) < 1e-9 and abs(sum(t.values()) - 1) < 1e-9


def test_rotation_goes_to_cash_when_nothing_trends():
    m, dates = _market({"A": -0.001, "B": -0.002, DEFENSIVE: -0.0005})
    strat = Rotation(n=2, keep=3, symbols=["A", "B", DEFENSIVE])
    view = m.view(_month_end(dates) + pd.Timedelta(hours=22))
    assert strat.target_weights(view, {"holdings": {"A": 1.0}, "weights": {"A": 1.0}}) == {}


def test_rotation_uses_only_etfs_with_enough_history():
    m, dates = _market({"A": 0.001, DEFENSIVE: 0.0001})
    late, _ = _market({"NEW": 0.01}, start="2012-01-02")
    prices = pd.concat([m.prices_frame if hasattr(m, "prices_frame") else _raw(m, ["A", DEFENSIVE]), _raw(late, ["NEW"])])
    mm = Market(prices)
    strat = Rotation(n=2, keep=2, symbols=["A", "NEW", DEFENSIVE])
    t = strat.target_weights(mm.view(_month_end(dates) + pd.Timedelta(hours=22)), {"holdings": {}, "weights": {}})
    assert "NEW" not in t and "A" in t


def _raw(m, syms):
    rows = []
    for s in syms:
        c = m.close[s].dropna()
        rows.append(pd.DataFrame({"symbol": s, "date": c.index, "open": c.values, "high": c.values, "low": c.values,
                                  "close": c.values, "volume": 1e6,
                                  "known_at": c.index + pd.Timedelta(hours=21, minutes=30)}))
    return pd.concat(rows)


# ------------------------------------------------------------------ radar (GDELT)
import io
import zipfile

from trader.data import gdelt
from trader.research import radar as R


def _zip(lines, name="x.CSV"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, "\n".join(lines))
    return buf.getvalue()


def _row(ncols, sqldate, country, quad, gold, ment, tone):
    r = [""] * ncols
    r[gdelt.C_SQLDATE], r[gdelt.C_ROOT], r[gdelt.C_QUAD] = str(sqldate), "19", str(quad)
    r[gdelt.C_GOLD], r[gdelt.C_MENT], r[gdelt.C_TONE], r[gdelt.C_GEO] = str(gold), str(ment), str(tone), country
    return "\t".join(r)


def test_gdelt_parse_daily_groups_by_file_day_and_weights_by_mentions():
    raw = _zip([_row(58, 20150101, "SP", 1, 4.0, 3, 2.0), _row(58, 20141220, "SP", 4, -10.0, 1, -6.0),
                _row(58, 20150102, "", 1, 1.0, 1, 1.0)])
    g = gdelt.parse(raw, "daily", "20150102.export.CSV.zip")
    assert len(g) == 1
    r = g.iloc[0]
    assert r["date"] == pd.Timestamp("2015-01-02") and r["country"] == "SP"
    assert r["mentions"] == 4 and r["conflict_mentions"] == 1 and r["material_conflict_mentions"] == 1
    assert abs(r["goldstein_w"] - (4 * 3 - 10) / 4) < 1e-12
    assert r["known_at"] == pd.Timestamp("2015-01-03 12:00")


def test_gdelt_parse_monthly_uses_event_date_inside_the_month():
    raw = _zip([_row(57, 20100105, "JA", 3, -2.0, 2, -1.0), _row(57, 20091231, "JA", 1, 1.0, 2, 1.0)])
    g = gdelt.parse(raw, "monthly", "201001.zip")
    assert list(g["date"]) == [pd.Timestamp("2010-01-05")] and g.iloc[0]["known_at"] == pd.Timestamp("2010-01-07 12:00")


def test_radar_scores_use_only_known_rows():
    rng = np.random.default_rng(0)
    days = pd.date_range("2008-01-01", "2010-12-31", freq="D")
    rows = []
    for c in ["SP", "JA", "SA", "IR"]:
        rows.append(pd.DataFrame({"date": days, "country": c, "n_events": 50, "mentions": 100.0,
                                  "conflict_mentions": rng.uniform(10, 40, len(days)),
                                  "material_conflict_mentions": 5.0, "goldstein_w": rng.normal(0, 2, len(days)),
                                  "tone_w": 0.0, "known_at": days + pd.Timedelta(days=1, hours=12), "source": "daily"}))
    raw = pd.concat(rows)
    dates = pd.bdate_range("2009-06-01", "2010-12-31")
    full = R.country_scores(raw, dates)
    for t in [pd.Timestamp("2010-03-31"), pd.Timestamp("2010-07-15")]:
        known = raw[raw["known_at"] <= t + pd.Timedelta(hours=21, minutes=30)]
        part = R.country_scores(known, dates[dates <= t])
        a, b = full.loc[t], part.loc[t]
        assert a.notna().any()
        assert np.allclose(a.reindex(b.index).astype(float), b.astype(float), equal_nan=True)
    tilt = R.etf_tilt(full)
    assert {"EWP", "EWJ", "USO", "GLD"} <= set(tilt.columns)
