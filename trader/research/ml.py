"""Ranking de acciones con aprendizaje automático (árboles potenciados), fase 3b.

Idea: en vez de promediar las señales a mano, un modelo aprende cómo combinarlas para
ordenar las acciones del mes siguiente. Se examina igual que cualquier otra señal y
tiene que batir a la media simple de las mismas señales (`make_combo`).

Reglas fijadas antes de ver resultados:
- Muestras: cada fin de mes, acciones del universo ese día. Variables: el percentil de
  cada señal dentro del universo (y tamaño = volumen en dólares). Objetivo: percentil
  de la rentabilidad de los 21 días siguientes (de t+1 a t+22).
- Walk-forward por años con purga: para predecir el año Y solo se entrena con meses
  cuyo objetivo ya había terminado antes del 1 de enero de Y (margen de 35 días). Se
  empieza a predecir cuando hay 3 años de entrenamiento.
- Modelo fijo: HistGradientBoostingRegressor de scikit-learn, 200 árboles, tasa 0,05,
  15 hojas, mínimo 200 muestras por hoja, L2 = 1, sin parada temprana, semilla 0
  (determinista: la prueba anti-fuga exige que el mismo pasado dé la misma predicción).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from trader.research.panel import Panel

ML_FEATURES = ["mom_12_1", "mom_fip", "high_52w", "rev_1m", "seasonality", "low_vol", "low_ivol", "div_month",
               "net_issuance", "gross_profitability", "asset_growth", "pead", "insider_buys", "insider_net"]
H = 21
MIN_TRAIN_YEARS = 3
PURGE_DAYS = 35


def _cs_pct(df: pd.DataFrame, mask: pd.DataFrame) -> pd.DataFrame:
    return df.where(mask).rank(axis=1, pct=True) - 0.5


def build_dataset(p: Panel, features: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    from trader.research.signals import REGISTRY

    uni = p.universe
    # fin de mes según el calendario (el siguiente día laborable cae en otro mes), no según
    # los datos: así un panel recortado a mitad de mes no inventa un "fin de mes"
    is_me = (p.dates + pd.offsets.BDay(1)).month != p.dates.month
    sample = [d for d in p.dates[is_me] if uni.loc[d].sum() >= 100]
    cols = {}
    for name in features:
        cols[name] = _cs_pct(REGISTRY[name](p), uni).loc[sample]
    size = np.log((p.close * p.volume).rolling(63, min_periods=20).mean())
    cols["size"] = _cs_pct(size, uni).loc[sample]
    fwd = p.tri.shift(-(H + 1)) / p.tri.shift(-1) - 1.0
    y = _cs_pct(fwd, uni).loc[sample]
    X = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
    keep = uni.loc[sample].stack(future_stack=True)
    X = X[keep.reindex(X.index).fillna(False).to_numpy(bool)]
    X.index.names = ["date", "symbol"]
    return X, y.stack(future_stack=True).reindex(X.index)


def walk_forward_predict(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    from sklearn.ensemble import HistGradientBoostingRegressor

    dates = X.index.get_level_values("date")
    years = sorted(set(dates.year))
    out = []
    for Y in years[MIN_TRAIN_YEARS:]:
        cut = pd.Timestamp(year=Y, month=1, day=1) - pd.Timedelta(days=PURGE_DAYS)
        tr = (dates < cut) & y.notna().to_numpy()
        te = dates.year == Y
        if tr.sum() < 5000 or not te.any():
            continue
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=200, l2_regularization=1.0,
                                              early_stopping=False, random_state=0)
        model.fit(X[tr].to_numpy(), y[tr].to_numpy())
        out.append(pd.Series(model.predict(X[te].to_numpy()), index=X.index[te]))
    return pd.concat(out) if out else pd.Series(dtype=float)


def ml_gbm(p: Panel, smooth: int = 1) -> pd.DataFrame:
    """smooth > 1: media de las predicciones de los últimos `smooth` meses (menos rotación)."""
    X, y = build_dataset(p, ML_FEATURES)
    pred = walk_forward_predict(X, y)
    sig = pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    if len(pred):
        wide = pred.unstack("symbol").reindex(columns=p.close.columns)
        if smooth > 1:
            wide = wide.rolling(smooth, min_periods=1).mean().where(wide.notna())
        sig.loc[wide.index] = wide.to_numpy()
    return sig.ffill(limit=25).where(p.close.notna())


def ml_gbm_s3(p: Panel) -> pd.DataFrame:
    """ml_gbm suavizado: media de las predicciones de los 3 últimos fines de mes."""
    return ml_gbm(p, smooth=3)


# ============================================================================ ML v2
# Versión "todo dentro" (petición de Mario: lo más potente posible). Reglas fijadas antes
# de ver resultados; queda registrada como UNA prueba más (ml_v2) en el registro.
#  - Más variables: las 14 señales + Lazy Prices si hay datos + ~16 rasgos técnicos y de
#    liquidez propios + 6 variables del estado del mercado (iguales para todas las acciones
#    ese mes, para que los árboles aprendan CUÁNDO funciona cada señal).
#  - Objetivo a 3 meses (63 días) en vez de 1: casa con mantener la cartera y rota menos.
#    Purga de 100 días naturales.
#  - Conjunto: 3 árboles potenciados con hojas y semillas distintas + una regresión ridge
#    sobre percentiles; se promedia el percentil de cada predicción.
#  - Ventana de entrenamiento: todo el pasado, con más peso a los años recientes
#    (vida media 4 años).
V2_SIGNALS = ML_FEATURES + ["lazy_prices"]
V2_H = 63
V2_PURGE_DAYS = 100


def _tech_features(p: Panel) -> dict[str, pd.DataFrame]:
    r, tri, c, v = p.ret, p.tri, p.close, p.volume
    dv = c * v
    f = {
        "ret_1w": tri / tri.shift(5) - 1, "ret_3m": tri / tri.shift(63) - 1, "ret_6m": tri.shift(21) / tri.shift(126) - 1,
        "ret_24m": tri.shift(252) / tri.shift(504) - 1,
        "vol_1m": r.rolling(21, min_periods=10).std(), "vol_ratio": r.rolling(21, min_periods=10).std()
        / r.rolling(252, min_periods=100).std(),
        "max_1m": r.rolling(21, min_periods=10).max(), "min_1m": r.rolling(21, min_periods=10).min(),
        "skew_6m": r.rolling(126, min_periods=60).skew(),
        "turnover_chg": dv.rolling(21, min_periods=10).mean() / dv.rolling(252, min_periods=100).mean(),
        "amihud": (r.abs() / dv).rolling(63, min_periods=30).mean(),
        "dist_52w_low": c / c.rolling(252, min_periods=200).min(),
        "price_level": np.log(c),
        "div_yield": p.dividends.reindex_like(c).fillna(0).rolling(252, min_periods=200).sum() / c,
        "up_days_3m": (r > 0).astype(float).where(r.notna()).rolling(63, min_periods=30).mean(),
    }
    mkt = r.where(p.universe).mean(axis=1)
    beta_num = r.rolling(252, min_periods=120).cov(mkt)
    f["beta"] = beta_num.div(mkt.rolling(252, min_periods=120).var(), axis=0)
    return f


def _market_state(p: Panel) -> pd.DataFrame:
    """Estado del mercado (una fila por día), calculado con el propio universo."""
    r = p.ret.where(p.universe)
    mkt = r.mean(axis=1).fillna(0.0)
    idx = (1 + mkt).cumprod()
    mom12 = p.tri.shift(21) / p.tri.shift(252) - 1
    return pd.DataFrame({
        "mkt_ret_12m": idx / idx.shift(252) - 1, "mkt_ret_1m": idx / idx.shift(21) - 1,
        "mkt_vol_1m": mkt.rolling(21, min_periods=10).std() * np.sqrt(252),
        "dispersion": r.std(axis=1).rolling(21, min_periods=10).mean(),
        "mom_spread": mom12.where(p.universe).quantile(0.9, axis=1) - mom12.where(p.universe).quantile(0.1, axis=1),
        "breadth": (p.close > p.close.rolling(200, min_periods=150).mean()).where(p.universe).mean(axis=1),
    })


def build_dataset_v2(p: Panel) -> tuple[pd.DataFrame, pd.Series]:
    from trader.research.signals import REGISTRY

    uni = p.universe
    is_me = (p.dates + pd.offsets.BDay(1)).month != p.dates.month
    sample = [d for d in p.dates[is_me] if uni.loc[d].sum() >= 100]
    cols = {}
    for name in V2_SIGNALS:
        # siempre la misma lista de columnas: si la señal aún no existe, queda vacía (NaN)
        # (decidir por los datos disponibles era una fuga: el panel completo veía columnas que
        # el recortado no tenía)
        cols[name] = _cs_pct(REGISTRY[name](p), uni).loc[sample]
    for name, df in _tech_features(p).items():
        cols[name] = _cs_pct(df, uni).loc[sample]
    size = np.log((p.close * p.volume).rolling(63, min_periods=20).mean())
    cols["size"] = _cs_pct(size, uni).loc[sample]
    fwd = p.tri.shift(-(V2_H + 1)) / p.tri.shift(-1) - 1.0
    y = _cs_pct(fwd, uni).loc[sample]
    X = pd.concat({k: v.stack(future_stack=True) for k, v in cols.items()}, axis=1)
    keep = uni.loc[sample].stack(future_stack=True)
    X = X[keep.reindex(X.index).fillna(False).to_numpy(bool)]
    X.index.names = ["date", "symbol"]
    state = _market_state(p).loc[sample]
    for c in state.columns:
        X[c] = state[c].reindex(X.index.get_level_values("date")).to_numpy()
    return X, y.stack(future_stack=True).reindex(X.index)


def walk_forward_v2(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    dates = X.index.get_level_values("date")
    years = sorted(set(dates.year))
    rank_cols = [c for c in X.columns if not c.startswith(("mkt_", "dispersion", "mom_spread", "breadth"))]
    out = []
    for Y in years[MIN_TRAIN_YEARS:]:
        cut = pd.Timestamp(year=Y, month=1, day=1) - pd.Timedelta(days=V2_PURGE_DAYS)
        tr = (dates < cut) & y.notna().to_numpy()
        te = dates.year == Y
        if tr.sum() < 5000 or not te.any():
            continue
        age = (pd.Timestamp(year=Y, month=1, day=1) - dates[tr]).days / 365.25
        w = 0.5 ** (age / 4.0)
        Xtr, ytr, Xte = X[tr], y[tr].to_numpy(), X[te]
        preds = []
        for leaves, seed in ((15, 0), (31, 1), (7, 2)):
            m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_leaf_nodes=leaves,
                                              min_samples_leaf=300, l2_regularization=1.0, max_features=0.7,
                                              early_stopping=False, random_state=seed)
            m.fit(Xtr.to_numpy(), ytr, sample_weight=np.asarray(w))
            preds.append(m.predict(Xte.to_numpy()))
        lin = Ridge(alpha=10.0).fit(Xtr[rank_cols].fillna(0.5).to_numpy(), ytr, sample_weight=np.asarray(w))
        preds.append(lin.predict(Xte[rank_cols].fillna(0.5).to_numpy()))
        # media de percentiles dentro de cada fecha
        dfp = pd.DataFrame(np.column_stack(preds), index=Xte.index)
        ranked = dfp.groupby(level="date").rank(pct=True)
        out.append(ranked.mean(axis=1))
    return pd.concat(out) if out else pd.Series(dtype=float)


def ml_v2(p: Panel) -> pd.DataFrame:
    X, y = build_dataset_v2(p)
    pred = walk_forward_v2(X, y)
    sig = pd.DataFrame(np.nan, index=p.dates, columns=p.close.columns)
    if len(pred):
        wide = pred.unstack("symbol").reindex(columns=p.close.columns)
        sig.loc[wide.index] = wide.to_numpy()
    return sig.ffill(limit=25).where(p.close.notna())
