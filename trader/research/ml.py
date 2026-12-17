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
