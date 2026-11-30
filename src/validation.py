"""Три стратегии разбиения: случайная, хронологическая, пространственная (исключение округа)."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

RANDOM_STATE = 42
CHRONO_CUTOFF = pd.Timestamp("2024-10-01")  # train: до 30.09 включительно, test: с 01.10


def random_split(df: pd.DataFrame) -> dict:
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, shuffle=True, random_state=RANDOM_STATE)
    return {"name": "random", "train_idx": np.sort(tr), "test_idx": np.sort(te)}


def chrono_split(df: pd.DataFrame, cutoff: pd.Timestamp = CHRONO_CUTOFF) -> dict:
    is_test = (df["time"] >= cutoff).to_numpy()
    return {"name": "chrono", "train_idx": np.flatnonzero(~is_test),
            "test_idx": np.flatnonzero(is_test), "cutoff": cutoff}


def district_table(crimes: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Число преступлений по полицейским округам и число ячеек H3, отнесённых к округу (по моде)."""
    tab = (crimes.dropna(subset=["district"]).groupby("district").size()
           .rename("n_crimes").to_frame())
    tab["n_cells"] = cells.groupby("district").size().reindex(tab.index).fillna(0).astype(int)
    tab.index = tab.index.astype(int)
    return tab.sort_values("n_crimes")


def choose_median_district(crimes: pd.DataFrame, cells: pd.DataFrame,
                           min_cells: int = 3) -> tuple[int, pd.DataFrame]:
    """Округ с числом преступлений, ближайшим к медиане по всем округам (и с >= min_cells ячейками)."""
    tab = district_table(crimes, cells)
    med = tab["n_crimes"].median()
    tab["abs_dev_from_median"] = (tab["n_crimes"] - med).abs()
    eligible = tab[tab["n_cells"] >= min_cells]
    chosen = int(eligible["abs_dev_from_median"].idxmin())
    return chosen, tab


def buffer_cells(test_cells: set[str], all_cells: set[str], k: int = 1) -> set[str]:
    """Ячейки из набора на расстоянии <= k от тестовой территории (но не сами тестовые)."""
    ring = set()
    for c in test_cells:
        ring.update(h3.grid_disk(c, k))
    return (ring & all_cells) - test_cells


def spatial_split(df: pd.DataFrame, cells: pd.DataFrame, district: int, k_buffer: int = 1) -> dict:
    test_cells = set(cells.loc[cells["district"] == district, "cell"])
    buf = buffer_cells(test_cells, set(cells["cell"]), k_buffer)
    is_test = df["cell"].isin(test_cells).to_numpy()
    is_buf = df["cell"].isin(buf).to_numpy()
    return {"name": "spatial", "train_idx": np.flatnonzero(~is_test & ~is_buf),
            "test_idx": np.flatnonzero(is_test), "district": district,
            "test_cells": sorted(test_cells), "buffer_cells": sorted(buf)}


def group_kfold_splits(df: pd.DataFrame, cells: pd.DataFrame, n_splits: int = 5,
                       k_buffer: int = 1) -> list[dict]:
    """Leave-districts-out: GroupKFold по округам, для каждого фолда — буфер k=1."""
    gkf = GroupKFold(n_splits=n_splits)
    all_cells = set(cells["cell"])
    splits = []
    for fold, (_, te_c) in enumerate(gkf.split(cells, groups=cells["district"])):
        test_cells = set(cells.iloc[te_c]["cell"])
        buf = buffer_cells(test_cells, all_cells, k_buffer)
        is_test = df["cell"].isin(test_cells).to_numpy()
        is_buf = df["cell"].isin(buf).to_numpy()
        splits.append({"name": f"gkf_{fold}", "train_idx": np.flatnonzero(~is_test & ~is_buf),
                       "test_idx": np.flatnonzero(is_test),
                       "districts": sorted(cells.iloc[te_c]["district"].unique().tolist())})
    return splits


def early_stopping_mask(times: pd.Series, days: int = 14) -> np.ndarray:
    """Валидационная часть для early stopping: последние `days` дней обучающей выборки."""
    return (times >= times.max() - pd.Timedelta(days=days)).to_numpy()
