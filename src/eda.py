"""Разведочный анализ: пространственная (Moran's I) и временная (ACF) автокорреляция."""
from __future__ import annotations

import numpy as np
import pandas as pd


def morans_i(x: np.ndarray, W: np.ndarray, n_perm: int = 999,
             random_state: int = 42) -> dict:
    """Глобальный индекс Морана с перестановочным тестом.

    I = n / S0 * (z' W z) / (z' z), z = x - mean(x), S0 = сумма весов.
    Псевдо p-value (односторонний, положительная автокорреляция) = (#{I_perm >= I} + 1) / (n_perm + 1).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    s0 = W.sum()

    def _i(zz):  # zz: (..., n)
        num = np.einsum("...i,ij,...j->...", zz, W, zz)
        den = np.einsum("...i,...i->...", zz, zz)
        return n / s0 * num / den

    z = x - x.mean()
    I = float(_i(z))
    rng = np.random.default_rng(random_state)
    perms = np.array([rng.permutation(z) for _ in range(n_perm)])
    I_perm = _i(perms)
    p = (np.sum(I_perm >= I) + 1) / (n_perm + 1)
    return {"I": I, "E[I]": -1 / (n - 1), "perm_mean": float(I_perm.mean()),
            "perm_std": float(I_perm.std()), "z_score": float((I - I_perm.mean()) / I_perm.std()),
            "p_value": float(p), "n": n, "n_perm": n_perm}


def acf(series: np.ndarray, lags) -> pd.Series:
    """Выборочная автокорреляционная функция на заданных лагах."""
    x = np.asarray(series, dtype=float)
    x = x - x.mean()
    den = np.dot(x, x)
    return pd.Series({lag: float(np.dot(x[lag:], x[:-lag]) / den) for lag in lags}, name="acf")


def mean_cell_acf(panel: pd.DataFrame, lags) -> pd.Series:
    """Средняя по ячейкам ACF ряда target (временная автокорреляция внутри ячейки)."""
    mat = panel.pivot(index="slot", columns="cell", values="target").to_numpy(float)
    res = {}
    for lag in lags:
        vals = [acf(mat[:, j], [lag]).iloc[0] for j in range(mat.shape[1]) if mat[:, j].std() > 0]
        res[lag] = float(np.mean(vals))
    return pd.Series(res, name="mean_cell_acf")
