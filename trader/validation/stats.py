"""Estadística para no engañarse: walk-forward purgado y Deflated Sharpe.

- `purged_walk_forward`: particiones de entrenamiento/prueba en el tiempo, con un
  hueco (purga) antes de cada prueba del tamaño del horizonte de la etiqueta, y un
  embargo después, para que ninguna etiqueta de entrenamiento solape la prueba.
- `deflated_sharpe`: probabilidad de que el Sharpe observado sea real teniendo en
  cuenta cuántas variantes se probaron (Bailey y López de Prado, 2014).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649015329


def purged_walk_forward(dates: pd.DatetimeIndex, n_splits: int = 5, min_train: int = 252 * 3,
                        test_size: int | None = None, horizon: int = 20, embargo: int = 5,
                        expanding: bool = True):
    """Genera (train_idx, test_idx) como arrays de posiciones."""
    n = len(dates)
    test_size = test_size or (n - min_train) // n_splits
    for k in range(n_splits):
        t0 = min_train + k * test_size
        t1 = min(t0 + test_size, n)
        if t0 >= n:
            break
        train_end = t0 - horizon  # purga: la última etiqueta de train acaba antes de t0
        train_start = 0 if expanding else max(0, train_end - min_train)
        train = np.arange(train_start, max(train_end, train_start))
        test = np.arange(t0, max(t1 - embargo, t0)) if k < n_splits - 1 else np.arange(t0, t1)
        yield train, test


def probabilistic_sharpe(sr: float, n: int, skew: float, kurt: float, sr_benchmark: float = 0.0) -> float:
    """sr y sr_benchmark en la misma frecuencia que los datos (no anualizados)."""
    denom = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-12))
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def expected_max_sharpe(n_trials: int, var_trials: float) -> float:
    """Sharpe máximo esperado por pura suerte tras n_trials pruebas."""
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(var_trials) * ((1 - EULER) * z1 + EULER * z2)


def deflated_sharpe(returns: pd.Series, n_trials: int, var_trials_sr: float | None = None) -> dict:
    """returns: diarios. var_trials_sr: varianza de los Sharpe (diarios) de todas las pruebas;
    si no se sabe, se usa 1/n (Sharpe de pruebas independientes sin señal)."""
    r = returns.dropna()
    n = len(r)
    sr = r.mean() / r.std(ddof=1)
    skew = float(stats.skew(r))
    kurt = float(stats.kurtosis(r, fisher=False))
    var = var_trials_sr if var_trials_sr is not None else 1.0 / n
    sr0 = expected_max_sharpe(n_trials, var)
    return {"sharpe_daily": float(sr), "sharpe_annual": float(sr * math.sqrt(252)),
            "sr0_daily": sr0, "n_trials": n_trials,
            "psr": probabilistic_sharpe(sr, n, skew, kurt, 0.0),
            "dsr": probabilistic_sharpe(sr, n, skew, kurt, sr0)}
