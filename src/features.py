"""Признаки: дистанционные (Хаверсин), календарные (sin/cos), лаги ячейки и соседей по H3.

Все динамические признаки считаются ТОЛЬКО по прошлому: значение в момент t строится
из target в моменты t-1, t-2, ... той же ячейки (или её соседей). Признаки «за весь год» запрещены.
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from .grid import N_SLOTS, adjacency_matrix

EARTH_RADIUS_KM = 6371.0088
WARMUP_SLOTS = 56  # неделя: прогрев самого длинного лага/окна

# Группы признаков (используются в моделях и в абляции)
STATIC_FEATURES = ["lat", "lng", "dist_loop_km", "dist_police_km", "dist_l_station_km"]
CALENDAR_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
                     "is_weekend", "is_holiday"]
CELL_LAG_FEATURES = ["lag_1", "lag_2", "lag_8", "lag_56",
                     "roll_mean_8", "roll_std_8", "roll_mean_56", "roll_std_56"]
NEIGHBOR_FEATURES = ["nb1_mean_lag1", "nb1_sum_lag1", "nb2_mean_lag1", "nb2_sum_lag1",
                     "nb1_roll_mean_8"]
ALL_FEATURES = STATIC_FEATURES + CALENDAR_FEATURES + CELL_LAG_FEATURES + NEIGHBOR_FEATURES


# ---------- дистанционные признаки ----------

def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по большой окружности (формула Хаверсина), км. Аргументы в градусах."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def nearest_poi_km(lat, lng, poi: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Расстояние до ближайшей точки интереса: BallTree(haversine) ищет индекс, своя формула считает км."""
    tree = BallTree(np.radians(poi[["latitude", "longitude"]].to_numpy()), metric="haversine")
    dist_rad, ind = tree.query(np.radians(np.column_stack([lat, lng])), k=1)
    ind = ind[:, 0]
    d_own = haversine_km(lat, lng, poi["latitude"].to_numpy()[ind], poi["longitude"].to_numpy()[ind])
    # Контроль: BallTree и собственная формула должны совпадать
    assert np.allclose(d_own, dist_rad[:, 0] * EARTH_RADIUS_KM, atol=1e-6)
    return d_own, ind


def static_features(cells: pd.DataFrame, pois: dict) -> pd.DataFrame:
    out = cells.copy()
    loop = pois["loop"].iloc[0]
    out["dist_loop_km"] = haversine_km(out["lat"], out["lng"], loop["latitude"], loop["longitude"])
    out["dist_police_km"], _ = nearest_poi_km(out["lat"], out["lng"], pois["police"])
    out["dist_l_station_km"], _ = nearest_poi_km(out["lat"], out["lng"], pois["l_stations"])
    return out


# ---------- календарные признаки ----------

def calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    t = df["time"]
    hour = t.dt.hour            # час начала слота: 0, 3, ..., 21
    dow = t.dt.day_of_week        # 0 = понедельник
    month = t.dt.month
    df["hour"], df["dow"], df["month"] = hour, dow, month
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["dow_sin"], df["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    df["month_sin"], df["month_cos"] = (np.sin(2 * np.pi * (month - 1) / 12),
                                        np.cos(2 * np.pi * (month - 1) / 12))
    df["is_weekend"] = (dow >= 5).astype(np.int8)
    us_hol = holidays.US(years=2024)
    df["is_holiday"] = t.dt.date.map(lambda d: d in us_hol).astype(np.int8)
    return df


# ---------- лаги (матричная форма: строки = слоты, столбцы = ячейки) ----------

def _shift(mat: np.ndarray, k: int) -> np.ndarray:
    """Сдвиг вниз на k слотов: значение в строке t = mat[t-k]; первые k строк — NaN."""
    out = np.full_like(mat, np.nan, dtype=float)
    out[k:] = mat[:-k]
    return out


def _rolling(mat: np.ndarray, window: int, how: str) -> np.ndarray:
    r = pd.DataFrame(mat).rolling(window, min_periods=window)
    return (r.mean() if how == "mean" else r.std()).to_numpy()


def _to_long(mat: np.ndarray) -> np.ndarray:
    """(слоты × ячейки) -> вектор в порядке (cell, slot), как отсортирована панель."""
    return mat.T.ravel()


def lag_features(panel: pd.DataFrame, cell_order: list[str]) -> pd.DataFrame:
    """Лаги и скользящие статистики ячейки + агрегаты соседей H3 k=1, k=2 за t-1."""
    panel = panel.sort_values(["cell", "slot"]).reset_index(drop=True)
    T = (panel.pivot(index="slot", columns="cell", values="target")
         .reindex(columns=cell_order).to_numpy(dtype=float))
    assert T.shape == (N_SLOTS, len(cell_order))

    # временные лаги ячейки
    for k in (1, 2, 8, 56):
        panel[f"lag_{k}"] = _to_long(_shift(T, k))
    # скользящие статистики по ряду, УЖЕ сдвинутому на 1 (окно заканчивается в t-1)
    T1 = _shift(T, 1)
    for w in (8, 56):
        panel[f"roll_mean_{w}"] = _to_long(_rolling(T1, w, "mean"))
        panel[f"roll_std_{w}"] = _to_long(_rolling(T1, w, "std"))

    # соседи по топологии H3: кольца k=1 и k=2, только ячейки из набора
    for k in (1, 2):
        A = adjacency_matrix(cell_order, k)
        n_nb = A.sum(axis=1)
        nb_sum = T @ A.T                       # (слоты × ячейки): сумма по соседям в момент t
        with np.errstate(invalid="ignore", divide="ignore"):
            nb_mean = np.where(n_nb > 0, nb_sum / n_nb, 0.0)
        panel[f"nb{k}_sum_lag1"] = _to_long(_shift(nb_sum, 1))
        panel[f"nb{k}_mean_lag1"] = _to_long(_shift(nb_mean, 1))
        if k == 1:
            panel["nb1_roll_mean_8"] = _to_long(_rolling(_shift(nb_mean, 1), 8, "mean"))
            panel["n_nb1"] = np.repeat(n_nb, N_SLOTS).astype(np.int8)
    return panel


def build_features(panel: pd.DataFrame, cells: pd.DataFrame, pois: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Полная матрица признаков. Возвращает (features_df, cells_with_static)."""
    cells_st = static_features(cells, pois)
    cell_order = cells_st["cell"].tolist()
    df = lag_features(panel, cell_order)
    df = calendar_features(df)
    df = df.merge(cells_st[["cell", "district"] + STATIC_FEATURES], on="cell", how="left")
    df = df.sort_values(["cell", "slot"]).reset_index(drop=True)
    # прогрев: убираем первые 56 слотов (неделя), где длинные лаги ещё не определены
    df = df[df["slot"] >= WARMUP_SLOTS].reset_index(drop=True)
    return df, cells_st


def check_no_leakage(df: pd.DataFrame, panel: pd.DataFrame, n_checks: int = 5,
                     random_state: int = 42) -> pd.DataFrame:
    """Юнит-проверка: lag_1(t) == target(t-1), lag_56(t) == target(t-56) той же ячейки.

    Значения target берутся из исходной (непрогретой) панели, независимо от расчёта признаков.
    """
    rng = np.random.default_rng(random_state)
    key = panel.set_index(["cell", "slot"])["target"]
    # берём строки с ненулевым lag_1, чтобы проверка не сводилась к сравнению нулей
    pool = df[df["lag_1"] > 0]
    rows = pool.iloc[rng.choice(len(pool), n_checks, replace=False)]
    checks = []
    for _, r in rows.iterrows():
        prev1 = key.get((r["cell"], r["slot"] - 1))
        prev56 = key.get((r["cell"], r["slot"] - 56))
        checks.append({"cell": r["cell"], "slot": r["slot"], "lag_1": r["lag_1"],
                       "target_t-1": prev1, "lag_56": r["lag_56"], "target_t-56": prev56})
    out = pd.DataFrame(checks)
    ok = out.dropna()
    assert (ok["lag_1"] == ok["target_t-1"]).all(), "lag_1 не равен target(t-1)"
    assert (ok["lag_56"] == ok["target_t-56"]).all(), "lag_56 не равен target(t-56)"
    return out
