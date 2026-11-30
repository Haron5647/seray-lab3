"""Перевод событий в ячейки H3 (API h3 v4) и построение регулярной сетки «ячейка × 3-часовой слот»."""
from __future__ import annotations

import h3
import numpy as np
import pandas as pd

YEAR_START = pd.Timestamp("2024-01-01 00:00:00")
SLOT_HOURS = 3
N_SLOTS = 366 * 24 // SLOT_HOURS  # 2928 слотов в високосном 2024 году
MIN_EVENTS = 20                   # порог отбора ячеек (событий за год)


def add_h3(df: pd.DataFrame, res: int, col: str | None = None) -> pd.DataFrame:
    col = col or f"h3_r{res}"
    df[col] = [h3.latlng_to_cell(lat, lng, res)
               for lat, lng in zip(df["latitude"].to_numpy(), df["longitude"].to_numpy())]
    return df


def add_slot(df: pd.DataFrame) -> pd.DataFrame:
    """Номер 3-часового слота от начала года (0..2927)."""
    delta_h = (df["date"] - YEAR_START) / pd.Timedelta(hours=1)
    df["slot"] = (delta_h // SLOT_HOURS).astype(int)
    return df


def slot_to_time(slot) -> pd.Series:
    return YEAR_START + pd.to_timedelta(np.asarray(slot) * SLOT_HOURS, unit="h")


def resolution_table(crimes: pd.DataFrame, resolutions=(6, 7, 8),
                     min_events: int = MIN_EVENTS) -> pd.DataFrame:
    """Сравнение разрешений H3: размер ячеек, плотность событий и доля нулей."""
    rows = []
    for res in resolutions:
        cells = crimes[f"h3_r{res}"] if f"h3_r{res}" in crimes else add_h3(crimes.copy(), res)[f"h3_r{res}"]
        counts = cells.value_counts()
        kept = counts[counts >= min_events]
        n_events_kept = int(kept.sum())
        # число непустых пар «ячейка-слот» среди отобранных ячеек
        mask = cells.isin(kept.index)
        nonzero_pairs = crimes.loc[mask].groupby([cells[mask], crimes.loc[mask, "slot"]]).size().shape[0]
        total_pairs = len(kept) * N_SLOTS
        rows.append({
            "res": res,
            "avg_cell_area_km2": round(h3.average_hexagon_area(res, unit="km^2"), 2),
            "avg_edge_km": round(h3.average_hexagon_edge_length(res, unit="km"), 2),
            "cells_with_events": len(counts),
            f"cells_ge_{min_events}": len(kept),
            "share_events_kept": round(n_events_kept / len(crimes), 4),
            "mean_per_cell_slot": round(n_events_kept / total_pairs, 3),
            "zero_share": round(1 - nonzero_pairs / total_pairs, 3),
            "rows_in_grid": total_pairs,
        })
    return pd.DataFrame(rows)


def build_grid(crimes: pd.DataFrame, res: int = 7,
               min_events: int = MIN_EVENTS) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Регулярная сетка: все отобранные ячейки × все 2928 слотов, отсутствие событий = 0.

    Возвращает (panel, cells, stats):
      panel — cell, slot, time, target;
      cells — cell, lat, lng, district (мода по событиям), n_events.
    """
    col = f"h3_r{res}"
    if col not in crimes:
        add_h3(crimes, res)
    counts = crimes[col].value_counts()
    kept = counts[counts >= min_events].index
    ev = crimes[crimes[col].isin(kept)]

    stats = {
        "res": res, "min_events": min_events,
        "cells_total": int(len(counts)), "cells_kept": int(len(kept)),
        "cells_dropped": int(len(counts) - len(kept)),
        "events_dropped": int(len(crimes) - len(ev)),
        "events_kept": int(len(ev)),
    }

    agg = ev.groupby([col, "slot"]).size().rename("target")
    cell_list = np.sort(np.asarray(kept))
    full_idx = pd.MultiIndex.from_product([cell_list, np.arange(N_SLOTS)],
                                          names=[col, "slot"])
    # Пустая пара «ячейка-слот» — это честный ноль (событий не зарегистрировано), а не пропуск
    panel = (agg.reindex(full_idx, fill_value=0).reset_index()
             .rename(columns={col: "cell"}))
    panel["target"] = panel["target"].astype(np.int32)
    panel["time"] = slot_to_time(panel["slot"])

    # Метаданные ячеек: центроид и полицейский округ (мода)
    district_mode = (ev.dropna(subset=["district"])
                     .groupby(col)["district"]
                     .agg(lambda s: int(s.value_counts().idxmax())))
    cells = pd.DataFrame({"cell": cell_list})
    latlng = np.array([h3.cell_to_latlng(c) for c in cell_list])
    cells["lat"], cells["lng"] = latlng[:, 0], latlng[:, 1]
    cells["district"] = cells["cell"].map(district_mode).astype(int)
    cells["n_events"] = cells["cell"].map(counts).astype(int)

    # Проверки целостности сетки
    assert len(panel) == len(cell_list) * N_SLOTS, "число строк != n_cells * 2928"
    assert int(panel["target"].sum()) == len(ev), "сумма target != числу событий"
    assert panel["slot"].min() == 0 and panel["slot"].max() == N_SLOTS - 1
    return panel, cells, stats


def neighbor_map(cells: list[str], k: int, ring: bool = True) -> dict[str, list[str]]:
    """Соседи каждой ячейки на расстоянии k (кольцо grid_ring), только из набора ячеек."""
    cell_set = set(cells)
    out = {}
    for c in cells:
        nb = h3.grid_ring(c, k) if ring else [x for x in h3.grid_disk(c, k) if x != c]
        out[c] = [x for x in nb if x in cell_set]
    return out


def adjacency_matrix(cells: list[str], k: int) -> np.ndarray:
    """Бинарная матрица соседства по кольцу k (n_cells × n_cells)."""
    idx = {c: i for i, c in enumerate(cells)}
    A = np.zeros((len(cells), len(cells)), dtype=np.float64)
    for c, nbs in neighbor_map(cells, k).items():
        for nb in nbs:
            A[idx[c], idx[nb]] = 1.0
    return A


def cell_polygon_lnglat(cell: str) -> list[tuple[float, float]]:
    """Граница гексагона в порядке (lng, lat), как ждут GeoJSON/shapely/folium GeoJson."""
    return [(lng, lat) for lat, lng in h3.cell_to_boundary(cell)]
