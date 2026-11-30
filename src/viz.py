"""Карты (folium html + geopandas png) и графики."""
from __future__ import annotations

from pathlib import Path

import branca.colormap as bcm
import folium
import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

from .download import LOOP_LAT, LOOP_LNG  # noqa: E402
from .grid import cell_polygon_lnglat  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True,
                     "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
MAP_CENTER = (41.84, -87.68)


def hex_gdf(df: pd.DataFrame, cell_col: str = "cell") -> gpd.GeoDataFrame:
    """GeoDataFrame с полигонами гексагонов (порядок вершин lng, lat — как требует GeoJSON)."""
    geoms = [Polygon(cell_polygon_lnglat(c)) for c in df[cell_col]]
    return gpd.GeoDataFrame(df.copy(), geometry=geoms, crs="EPSG:4326")


# ---------------- folium ----------------

def folium_choropleth(gdf: gpd.GeoDataFrame, value_col: str, path: Path, caption: str,
                      tooltip_fields: list[str], tooltip_aliases: list[str],
                      diverging: bool = False, background: gpd.GeoDataFrame | None = None,
                      pois: dict | None = None) -> folium.Map:
    m = folium.Map(location=MAP_CENTER, zoom_start=10, tiles="cartodbpositron")
    vals = gdf[value_col].astype(float)
    if diverging:
        lim = float(np.nanmax(np.abs(vals)))
        cmap = bcm.LinearColormap(["#2166ac", "#f7f7f7", "#b2182b"], vmin=-lim, vmax=lim)
    else:
        cmap = bcm.LinearColormap(["#fff5eb", "#fdae6b", "#e6550d", "#7f2704"],
                                  vmin=float(vals.min()), vmax=float(vals.max()))
    cmap.caption = caption

    if background is not None and len(background):
        folium.GeoJson(background[["geometry"]].__geo_interface__, name="остальные ячейки",
                       style_function=lambda f: {"fillColor": "#bdbdbd", "color": "#969696",
                                                 "weight": 0.5, "fillOpacity": 0.35}).add_to(m)

    data = gdf.copy()
    for c in data.columns:
        if c != "geometry" and pd.api.types.is_float_dtype(data[c]):
            data[c] = data[c].round(3)
    folium.GeoJson(
        data.__geo_interface__, name=caption,
        style_function=lambda f: {"fillColor": cmap(f["properties"][value_col]),
                                  "color": "#555555", "weight": 0.6, "fillOpacity": 0.75},
        tooltip=folium.GeoJsonTooltip(fields=tooltip_fields, aliases=tooltip_aliases),
    ).add_to(m)
    cmap.add_to(m)
    folium.Marker([LOOP_LAT, LOOP_LNG], tooltip="Loop: State St & Madison St",
                  icon=folium.Icon(color="black", icon="star")).add_to(m)
    if pois is not None:
        fg = folium.FeatureGroup(name="полицейские участки", show=False)
        for _, r in pois["police"].iterrows():
            folium.CircleMarker([r["latitude"], r["longitude"]], radius=4, color="#08306b",
                                fill=True, tooltip=f"Участок {r['district']}: {r['district_name']}").add_to(fg)
        fg.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return m


# ---------------- png (geopandas + matplotlib) ----------------

def png_choropleth(gdf: gpd.GeoDataFrame, value_col: str, path: Path, title: str, label: str,
                   diverging: bool = False, background: gpd.GeoDataFrame | None = None,
                   annotate: gpd.GeoDataFrame | None = None, pois: dict | None = None):
    fig, ax = plt.subplots(figsize=(7.5, 9))
    if background is not None and len(background):
        background.plot(ax=ax, color="#d9d9d9", edgecolor="#a0a0a0", linewidth=0.4)
    kw = dict(column=value_col, ax=ax, edgecolor="#4d4d4d", linewidth=0.4, legend=True,
              legend_kwds={"label": label, "shrink": 0.6})
    if diverging:
        lim = float(np.nanmax(np.abs(gdf[value_col])))
        gdf.plot(cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim), **kw)
    else:
        gdf.plot(cmap="OrRd", **kw)
    if pois is not None:
        ax.scatter(pois["police"]["longitude"], pois["police"]["latitude"], s=10, c="#08306b",
                   marker="^", label="полицейские участки", zorder=3)
    ax.scatter([LOOP_LNG], [LOOP_LAT], marker="*", s=180, c="black", zorder=4, label="Loop")
    if annotate is not None:
        for i, (_, r) in enumerate(annotate.iterrows(), start=1):
            p = r.geometry.centroid
            ax.annotate(str(i), (p.x, p.y), ha="center", va="center", fontsize=8,
                        fontweight="bold", color="white",
                        bbox=dict(boxstyle="circle,pad=0.15", fc="black", alpha=0.7))
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("долгота")
    ax.set_ylabel("широта")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect(1 / np.cos(np.radians(41.84)))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


# ---------------- графики ----------------

def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return fig


def plot_eda(crimes: pd.DataFrame, path: Path):
    """Распределение событий по часам, дням недели, месяцам и топ-типов преступлений."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    crimes["date"].dt.hour.value_counts().sort_index().plot.bar(ax=axes[0, 0], color="#3182bd")
    axes[0, 0].set(title="По часам суток", xlabel="час", ylabel="число преступлений")
    dows = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    s = crimes["date"].dt.day_of_week.value_counts().sort_index()
    axes[0, 1].bar(dows, s.values, color="#3182bd")
    axes[0, 1].set(title="По дням недели", ylabel="число преступлений")
    crimes["date"].dt.month.value_counts().sort_index().plot.bar(ax=axes[1, 0], color="#3182bd")
    axes[1, 0].set(title="По месяцам 2024", xlabel="месяц", ylabel="число преступлений")
    crimes["primary_type"].value_counts().head(12).sort_values().plot.barh(ax=axes[1, 1], color="#e6550d")
    axes[1, 1].set(title="Топ-12 типов преступлений", xlabel="число преступлений")
    for ax in axes.flat:
        ax.tick_params(axis="x", rotation=0)
    return save(fig, path)


def plot_acf(series: np.ndarray, path: Path, max_lag: int = 120, marks=(1, 8, 56)):
    x = np.asarray(series, float) - np.mean(series)
    den = np.dot(x, x)
    lags = np.arange(1, max_lag + 1)
    vals = np.array([np.dot(x[k:], x[:-k]) / den for k in lags])
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.bar(lags, vals, width=0.8, color="#9ecae1")
    for k in marks:
        ax.bar([k], [vals[k - 1]], width=0.8, color="#08519c")
        ax.annotate(f"лаг {k}: {vals[k - 1]:.2f}", (k, vals[k - 1]), textcoords="offset points",
                    xytext=(0, 6), ha="center", fontsize=8)
    ax.axhline(1.96 / np.sqrt(len(x)), color="grey", ls="--", lw=0.8)
    ax.axhline(-1.96 / np.sqrt(len(x)), color="grey", ls="--", lw=0.8)
    ax.set(title="ACF суммарного по городу ряда (шаг 3 часа; 8 = сутки, 56 = неделя)",
           xlabel="лаг, слотов по 3 ч", ylabel="автокорреляция")
    return save(fig, path)


def plot_importance(imp: pd.DataFrame, path: Path, top: int = 20, title: str = ""):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    groups = d["group"] if "group" in d else pd.Series("", index=d.index)
    palette = {"статические": "#74c476", "календарь": "#9e9ac8", "лаги ячейки": "#3182bd",
               "соседи H3": "#e6550d", "": "#3182bd"}
    ax.barh(d["feature"], d["gain_share"] * 100, color=[palette.get(g, "#3182bd") for g in groups])
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for g, c in palette.items() if g and g in set(groups)]
    labels = [g for g in palette if g and g in set(groups)]
    if handles:
        ax.legend(handles, labels, loc="lower right", fontsize=8)
    ax.set(xlabel="доля суммарного gain, %", title=title or f"LightGBM: топ-{top} признаков по gain")
    return save(fig, path)


def plot_ridge_coefs(coefs: pd.DataFrame, path: Path, top: int = 20):
    d = coefs.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(d["feature"], d["coef_std"], color=np.where(d["coef_std"] > 0, "#b2182b", "#2166ac"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="стандартизованный коэффициент", title=f"Ridge: топ-{top} коэффициентов по модулю")
    return save(fig, path)


def plot_metrics_bars(metrics_long: pd.DataFrame, path: Path):
    order_s = ["random", "chrono", "spatial"]
    names_s = {"random": "случайное", "chrono": "хронологическое", "spatial": "пространственное"}
    names_m = {"baseline": "бейзлайн lag_56", "ridge": "Ridge", "lgbm": "LightGBM"}
    colors = {"baseline": "#bdbdbd", "ridge": "#6baed6", "lgbm": "#e6550d"}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, metric in zip(axes, ["RMSE", "MAE", "R2"]):
        for j, m in enumerate(["baseline", "ridge", "lgbm"]):
            sel = metrics_long[metrics_long["model"] == m].set_index("strategy")
            vals = [sel.loc[s, metric] for s in order_s]
            ax.bar(np.arange(3) + (j - 1) * 0.27, vals, width=0.27, color=colors[m], label=names_m[m])
        ax.set_xticks(range(3), [names_s[s] for s in order_s])
        ax.set_title(metric if metric != "R2" else "R²")
        if metric == "R2":
            ax.axhline(0, color="black", lw=0.8)
    axes[0].legend(fontsize=8)
    fig.suptitle("Метрики по стратегиям валидации и моделям")
    return save(fig, path)


def plot_ts_example(pred: pd.DataFrame, cell: str, path: Path, days: int = 7):
    d = pred[pred["cell"] == cell].sort_values("time")
    d = d[d["time"] < d["time"].min() + pd.Timedelta(days=days)]
    fig, ax = plt.subplots(figsize=(12, 3.8))
    ax.step(d["time"], d["target"], where="post", color="black", lw=1.2, label="факт")
    ax.plot(d["time"], d["pred_lgbm"], color="#e6550d", lw=1.5, label="LightGBM")
    ax.plot(d["time"], d["pred_ridge"], color="#3182bd", lw=1, ls="--", label="Ridge")
    ax.set(title=f"Ячейка {cell}: первая неделя хронологического теста", ylabel="преступлений за 3 ч")
    ax.legend(fontsize=8)
    return save(fig, path)
