"""Этапы пайплайна ЛР3. Каждый этап — функция; run_all.py и ноутбук вызывают одни и те же функции."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import download, eda, grid, viz
from . import features as F
from . import models as M
from . import validation as V

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MAPS = RESULTS / "maps"
H3_RES = 7

FEATURE_GROUP = {**{f: "статические" for f in F.STATIC_FEATURES},
                 **{f: "календарь" for f in F.CALENDAR_FEATURES},
                 **{f: "лаги ячейки" for f in F.CELL_LAG_FEATURES},
                 **{f: "соседи H3" for f in F.NEIGHBOR_FEATURES}}


def _dirs():
    for d in (RAW, PROCESSED, RESULTS, MAPS):
        d.mkdir(parents=True, exist_ok=True)


# ---------- Шаг 0: данные ----------

def stage_data() -> dict:
    _dirs()
    download.download_all(RAW)
    crimes, clean_stats = download.load_crimes(RAW)
    grid.add_slot(crimes)
    for r in (6, 7, 8):
        grid.add_h3(crimes, r)
    pois = download.load_pois(RAW)
    clean_stats.update({"n_police_stations": len(pois["police"]),
                        "n_l_stations": len(pois["l_stations"])})
    return {"crimes": crimes, "pois": pois, "clean_stats": clean_stats}


# ---------- Шаги 1–2: EDA, выбор разрешения, сетка ----------

def stage_resolution(ctx: dict) -> pd.DataFrame:
    tab = grid.resolution_table(ctx["crimes"])
    tab.to_csv(RESULTS / "h3_resolution.csv", index=False)
    return tab


def stage_grid(ctx: dict, res: int = H3_RES) -> dict:
    panel, cells, gstats = grid.build_grid(ctx["crimes"], res)
    panel.to_parquet(PROCESSED / "grid_r7.parquet", index=False)
    ctx.update(panel=panel, cells=cells, grid_stats=gstats)
    return gstats


def stage_eda(ctx: dict) -> dict:
    crimes, panel, cells = ctx["crimes"], ctx["panel"], ctx["cells"]
    viz.plot_eda(crimes, RESULTS / "eda_distributions.png")
    # пространственная автокорреляция: Moran's I по суммарному числу преступлений в ячейке
    cell_order = cells["cell"].tolist()
    W = grid.adjacency_matrix(cell_order, 1)
    moran = eda.morans_i(cells["n_events"].to_numpy(), W, n_perm=999, random_state=42)
    # временная автокорреляция
    city = panel.groupby("slot")["target"].sum().to_numpy()
    lags = [1, 2, 8, 56]
    acf_city = eda.acf(city, lags)
    acf_cell = eda.mean_cell_acf(panel, lags)
    viz.plot_acf(city, RESULTS / "acf_city.png")
    autocorr = {"moran": moran, "acf_city": acf_city.to_dict(), "acf_mean_cell": acf_cell.to_dict()}
    (RESULTS / "autocorrelation.json").write_text(json.dumps(autocorr, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")
    ctx["autocorr"] = autocorr
    return autocorr


# ---------- Шаг 3: признаки ----------

def stage_features(ctx: dict) -> pd.DataFrame:
    df, cells_st = F.build_features(ctx["panel"], ctx["cells"], ctx["pois"])
    nan_counts = df[F.ALL_FEATURES].isna().sum()
    assert nan_counts.sum() == 0, f"NaN в признаках: {nan_counts[nan_counts > 0]}"
    assert len(df) == len(ctx["cells"]) * (grid.N_SLOTS - F.WARMUP_SLOTS)
    ctx["leak_check"] = F.check_no_leakage(df, ctx["panel"])
    df.to_parquet(PROCESSED / "features_r7.parquet", index=False)
    cells_st.to_parquet(PROCESSED / "cells_r7.parquet", index=False)
    ctx.update(df=df, cells_st=cells_st)
    return df


# ---------- Шаги 4–5: валидация и модели ----------

def stage_splits(ctx: dict) -> dict:
    df, cells, crimes = ctx["df"], ctx["cells_st"], ctx["crimes"]
    in_cells = crimes[crimes["h3_r7"].isin(set(cells["cell"]))]
    district, dtab = V.choose_median_district(in_cells, cells)
    dtab.to_csv(RESULTS / "districts.csv")
    splits = {"random": V.random_split(df), "chrono": V.chrono_split(df),
              "spatial": V.spatial_split(df, cells, district)}
    ctx.update(splits=splits, district=district, district_table=dtab)
    return splits


def stage_models(ctx: dict) -> pd.DataFrame:
    df = ctx["df"]
    results, all_metrics = {}, []
    for name, split in ctx["splits"].items():
        res = M.run_split(df, split, F.ALL_FEATURES)
        results[name] = res
        all_metrics.append(res["metrics"])
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    wide = M.metrics_wide(metrics)
    md = ("# Сводная таблица метрик (тест)\n\n"
          "Строки — модели, колонки — стратегии валидации × метрики. "
          "Целевая переменная — число преступлений в гексагоне H3 (res 7) за 3 часа.\n\n"
          + M.metrics_markdown(wide) + "\n")
    (RESULTS / "metrics.md").write_text(md, encoding="utf-8")
    viz.plot_metrics_bars(metrics, RESULTS / "metrics_bars.png")
    ctx.update(model_results=results, metrics=metrics, metrics_wide=wide)
    return metrics


def stage_diagnostics(ctx: dict) -> pd.DataFrame:
    """Почему стратегии расходятся: (1) random-модель на тех же Q4-строках, что и хронологический тест;
    (2) доля межъячеечной дисперсии target в каждом тесте (её «объясняет» уровень ячейки)."""
    res = ctx["model_results"]
    rows = []
    rp = res["random"]["pred"]
    q4 = rp[rp["time"] >= V.CHRONO_CUTOFF]
    cp = res["chrono"]["pred"].set_index(["cell", "slot"]).loc[list(zip(q4["cell"], q4["slot"]))]
    for m in ("ridge", "lgbm"):
        rows.append({"check": "random-модель на Q4-строках random-теста", "model": m,
                     **M.metrics(q4["target"], q4[f"pred_{m}"]), "n": len(q4)})
        rows.append({"check": "chrono-модель на тех же строках", "model": m,
                     **M.metrics(cp["target"], cp[f"pred_{m}"]), "n": len(cp)})
    diag = pd.DataFrame(rows)

    var_rows = []
    for name, r in res.items():
        p = r["pred"]
        total = p["target"].var(ddof=0)
        between = p.groupby("cell")["target"].transform("mean").var(ddof=0)
        var_rows.append({"strategy": name, "n_cells": p["cell"].nunique(),
                         "mean_target": p["target"].mean(), "var_target": total,
                         "between_cell_share": between / total})
    var_tab = pd.DataFrame(var_rows)
    diag.to_csv(RESULTS / "diagnostics_random_vs_chrono.csv", index=False)
    var_tab.to_csv(RESULTS / "diagnostics_variance.csv", index=False)
    ctx.update(diag=diag, var_tab=var_tab)
    return diag


def stage_groupkfold(ctx: dict, n_splits: int = 5) -> pd.DataFrame:
    df, cells = ctx["df"], ctx["cells_st"]
    rows = []
    for split in V.group_kfold_splits(df, cells, n_splits=n_splits):
        r = M.run_split(df, split, F.ALL_FEATURES, verbose=False)["metrics"]
        r["districts"] = ",".join(map(str, split["districts"]))
        rows.append(r)
    folds = pd.concat(rows, ignore_index=True)
    folds.to_csv(RESULTS / "metrics_groupkfold_folds.csv", index=False)
    summ = (folds.groupby("model")[["RMSE", "MAE", "R2"]].agg(["mean", "std"])
            .reindex(["baseline", "ridge", "lgbm"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.to_csv(RESULTS / "metrics_groupkfold.csv")
    ctx.update(gkf_folds=folds, gkf=summ)
    return summ


# ---------- Шаг 6: важность и абляция ----------

def stage_importance(ctx: dict) -> dict:
    res = ctx["model_results"]["chrono"]
    imp = M.lgbm_importance(res["models"]["lgbm"], F.ALL_FEATURES)
    imp["group"] = imp["feature"].map(FEATURE_GROUP)
    imp.to_csv(RESULTS / "feature_importance_lgbm.csv", index=False)
    viz.plot_importance(imp, RESULTS / "feature_importance.png",
                        title="LightGBM (хронологическое разбиение): топ-20 признаков по gain")
    coefs = M.ridge_coefficients(res["models"]["ridge"], F.ALL_FEATURES)
    coefs["group"] = coefs["feature"].map(FEATURE_GROUP)
    coefs.to_csv(RESULTS / "ridge_coefficients.csv", index=False)
    viz.plot_ridge_coefs(coefs, RESULTS / "ridge_coefficients.png")
    group_gain = imp.groupby("group")["gain_share"].sum().sort_values(ascending=False)
    group_gain.to_csv(RESULTS / "feature_importance_groups.csv")
    ctx.update(importance=imp, ridge_coefs=coefs, group_gain=group_gain)
    return {"importance": imp, "ridge": coefs, "groups": group_gain}


ABLATION_SETS = {
    "A: календарь + дистанции + координаты": F.STATIC_FEATURES + F.CALENDAR_FEATURES,
    "B: A + лаги и скользящие статистики ячейки": F.STATIC_FEATURES + F.CALENDAR_FEATURES + F.CELL_LAG_FEATURES,
    "C: B + соседи H3 k=1, k=2 (полная модель)": F.ALL_FEATURES,
}
# дополнительный набор: без координат и дистанций — модель не может «узнать» ячейку по месту
ABLATION_EXTRA = {
    "D: C без координат и дистанций (календарь + лаги + соседи)":
        F.CALENDAR_FEATURES + F.CELL_LAG_FEATURES + F.NEIGHBOR_FEATURES,
}


def stage_ablation(ctx: dict, with_groupkfold: bool = True) -> pd.DataFrame:
    """Абляция A/B/C (+D) на хронологическом разбиении и на пространственных фолдах GroupKFold."""
    sets = {**ABLATION_SETS, **ABLATION_EXTRA}
    parts = [M.ablation(ctx["df"], ctx["splits"]["chrono"], sets, label="chrono")]
    if with_groupkfold:
        folds = V.group_kfold_splits(ctx["df"], ctx["cells_st"], n_splits=5)
        parts.append(M.ablation(ctx["df"], folds, sets, label="groupkfold_districts"))
    abl = pd.concat(parts, ignore_index=True)
    abl.to_csv(RESULTS / "ablation.csv", index=False)
    ctx["ablation"] = abl
    return abl


def stage_leakage_demo(ctx: dict) -> pd.DataFrame:
    """Эксперимент с утечкой через случайное разбиение.

    Добавляем признак `slot` — порядковый номер 3-часового интервала. Сам по себе он из прошлого
    не «подглядывает», но при random-разбиении в train попадают ДРУГИЕ ячейки в ТОТ ЖЕ слот,
    и дерево запоминает общегородской всплеск именно этого интервала (праздник, погода, событие),
    а затем применяет его к тестовым строкам того же слота. При хронологическом разбиении таких
    «соседей по времени» в train нет, и признак бесполезен.
    """
    df = ctx["df"]
    A = F.STATIC_FEATURES + F.CALENDAR_FEATURES
    sets = {"A (календарь + место)": A, "A + slot": A + ["slot"],
            "полная модель": F.ALL_FEATURES, "полная модель + slot": F.ALL_FEATURES + ["slot"]}
    rows = []
    for set_name, feats in sets.items():
        for name in ("random", "chrono"):
            r = M.run_split(df, ctx["splits"][name], feats, models=("lgbm",), verbose=False)["metrics"].iloc[0]
            rows.append({"features": set_name, "strategy": name, "RMSE": r["RMSE"], "MAE": r["MAE"], "R2": r["R2"]})
    out = (pd.DataFrame(rows).pivot(index="features", columns="strategy", values=["R2", "RMSE"])
           .reindex(list(sets)))
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out["R2_gap_random_minus_chrono"] = out["R2_random"] - out["R2_chrono"]
    out = out.reset_index()
    out.to_csv(RESULTS / "leakage_demo_slot.csv", index=False)
    ctx["leakage_demo"] = out
    return out


# ---------- Шаг 7: карты и разбор ошибок ----------

def _top_values(s: pd.Series, k: int = 3) -> str:
    vc = s.value_counts(normalize=True).head(k)
    return "; ".join(f"{idx} ({v:.0%})" for idx, v in vc.items())


def stage_maps(ctx: dict) -> pd.DataFrame:
    panel, cells, crimes, pois = ctx["panel"], ctx["cells_st"], ctx["crimes"], ctx["pois"]

    # 1. тепловая картограмма целевой переменной: среднее число преступлений за 3-часовой слот
    mean_t = panel.groupby("cell")["target"].mean().rename("mean_per_slot")
    heat = cells.merge(mean_t, on="cell")
    g = viz.hex_gdf(heat)
    viz.folium_choropleth(g, "mean_per_slot", MAPS / "target_heatmap.html",
                          "Среднее число преступлений за 3 часа (2024)",
                          ["cell", "district", "mean_per_slot", "n_events"],
                          ["Ячейка H3", "Полицейский округ", "Среднее за 3 ч", "Всего за год"], pois=pois)
    viz.png_choropleth(g, "mean_per_slot", MAPS / "target_heatmap.png",
                       "Чикаго, 2024: среднее число преступлений за 3-часовой слот\n(H3 res 7)",
                       "преступлений за 3 ч", pois=pois)

    # 2. карта ошибок LightGBM на хронологическом тесте
    cp = ctx["model_results"]["chrono"]["pred"].copy()
    cp["abs_err"] = (cp["pred_lgbm"] - cp["target"]).abs()
    cp["err"] = cp["pred_lgbm"] - cp["target"]
    err = (cp.groupby("cell").agg(mae=("abs_err", "mean"), bias=("err", "mean"),
                                  test_mean=("target", "mean"), pred_mean=("pred_lgbm", "mean"))
           .reset_index())
    err["rel_mae"] = err["mae"] / err["test_mean"].clip(lower=1e-9)
    err = cells.merge(err, on="cell").merge(mean_t, on="cell")
    ge = viz.hex_gdf(err)
    top = err.sort_values("mae", ascending=False).head(10)
    viz.folium_choropleth(ge, "mae", MAPS / "error_map_chrono.html",
                          "MAE LightGBM, хронологический тест (окт–дек 2024)",
                          ["cell", "district", "mae", "bias", "test_mean", "dist_loop_km"],
                          ["Ячейка H3", "Округ", "MAE", "Смещение (прогноз − факт)",
                           "Среднее факт. в тесте", "До Loop, км"], pois=pois)
    viz.png_choropleth(ge, "mae", MAPS / "error_map_chrono.png",
                       "MAE LightGBM по гексагонам, хронологический тест\n(цифры — топ-10 по MAE)",
                       "MAE, преступлений за 3 ч", annotate=viz.hex_gdf(top))
    viz.folium_choropleth(ge, "bias", MAPS / "error_map_chrono_bias.html",
                          "Средняя ошибка со знаком (прогноз − факт)",
                          ["cell", "district", "bias", "mae", "test_mean"],
                          ["Ячейка H3", "Округ", "Смещение", "MAE", "Среднее факт. в тесте"],
                          diverging=True)
    viz.png_choropleth(ge, "bias", MAPS / "error_map_chrono_bias.png",
                       "Средняя ошибка со знаком (прогноз − факт), хронологический тест\n"
                       "красный — переоценка, синий — недооценка", "смещение, преступлений за 3 ч",
                       diverging=True)

    # 3. карта ошибок на пространственном тесте (исключённый округ, остальное серым)
    sp = ctx["model_results"]["spatial"]["pred"].copy()
    sp["abs_err"] = (sp["pred_lgbm"] - sp["target"]).abs()
    sp["err"] = sp["pred_lgbm"] - sp["target"]
    serr = (sp.groupby("cell").agg(mae=("abs_err", "mean"), bias=("err", "mean"),
                                   test_mean=("target", "mean")).reset_index())
    serr = cells.merge(serr, on="cell")
    gs = viz.hex_gdf(serr)
    split = ctx["splits"]["spatial"]
    bg = viz.hex_gdf(cells[~cells["cell"].isin(split["test_cells"])])
    buf = viz.hex_gdf(cells[cells["cell"].isin(split["buffer_cells"])])
    d = ctx["district"]
    viz.folium_choropleth(gs, "mae", MAPS / "error_map_spatial.html",
                          f"MAE LightGBM, пространственный тест (округ {d})",
                          ["cell", "district", "mae", "bias", "test_mean"],
                          ["Ячейка H3", "Округ", "MAE", "Смещение", "Среднее факт."], background=bg)
    _hatch_buffer(MAPS / "error_map_spatial.png", gs, bg, buf, d)

    # 4. топ-10 гексагонов по MAE: описание по данным
    ev = crimes[crimes["h3_r7"].isin(set(top["cell"]))]
    desc = ev.groupby("h3_r7").agg(
        top_primary_type=("primary_type", _top_values),
        top_location=("location_description", _top_values),
        arrest_share=("arrest", "mean"))
    top10 = top.merge(desc, left_on="cell", right_index=True)
    names = pois["police"].assign(district=lambda d: pd.to_numeric(d["district"], errors="coerce"))
    top10["district_name"] = top10["district"].map(names.set_index("district")["district_name"])
    top10 = top10[["cell", "lat", "lng", "district", "district_name", "dist_loop_km", "dist_l_station_km",
                   "n_events", "mean_per_slot", "test_mean", "mae", "rel_mae", "bias",
                   "top_primary_type", "top_location", "arrest_share"]].reset_index(drop=True)
    top10.index = top10.index + 1
    top10.to_csv(RESULTS / "top10_error_cells.csv", index_label="rank")
    # Moran's I для ошибок: остаётся ли пространственная структура в остатках
    W = grid.adjacency_matrix(err["cell"].tolist(), 1)
    ctx["moran_mae"] = eda.morans_i(err["mae"].to_numpy(), W)
    ctx["moran_bias"] = eda.morans_i(err["bias"].to_numpy(), W)
    corr = err[["mae", "mean_per_slot", "test_mean", "dist_loop_km"]].corr(method="spearman")["mae"]
    ctx.update(cell_errors=err, top10=top10, mae_corr=corr)
    viz.plot_ts_example(cp, top10.iloc[0]["cell"], RESULTS / "ts_example_top_cell.png")
    return top10


def _hatch_buffer(path, gs, bg, buf, d):
    """Перерисовка png пространственной карты с буфером (штриховка)."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 9))
    bg.plot(ax=ax, color="#d9d9d9", edgecolor="#a0a0a0", linewidth=0.4)
    buf.plot(ax=ax, facecolor="none", edgecolor="#636363", hatch="///", linewidth=0.6)
    gs.plot(column="mae", ax=ax, cmap="OrRd", edgecolor="#4d4d4d", linewidth=0.6, legend=True,
            legend_kwds={"label": "MAE, преступлений за 3 ч", "shrink": 0.6})
    ax.scatter([download.LOOP_LNG], [download.LOOP_LAT], marker="*", s=180, c="black", label="Loop")
    ax.set_title(f"MAE LightGBM на исключённом округе {d}\n"
                 "серым — обучающие ячейки, штриховкой — буфер k=1 (не в train и не в test)", fontsize=10)
    ax.set_xlabel("долгота")
    ax.set_ylabel("широта")
    ax.legend(loc="lower left", fontsize=8)
    ax.set_aspect(1 / np.cos(np.radians(41.84)))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def stage_summary(ctx: dict) -> dict:
    summary = {
        "clean_stats": ctx["clean_stats"], "grid_stats": ctx["grid_stats"],
        "h3_res": H3_RES, "district": ctx["district"],
        "spatial_test_cells": len(ctx["splits"]["spatial"]["test_cells"]),
        "spatial_buffer_cells": len(ctx["splits"]["spatial"]["buffer_cells"]),
        "n_rows_features": len(ctx["df"]), "n_features": len(F.ALL_FEATURES),
        "moran_target": ctx["autocorr"]["moran"], "moran_mae": ctx.get("moran_mae"),
        "moran_bias": ctx.get("moran_bias"),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str),
                                          encoding="utf-8")
    return summary


def main(with_groupkfold: bool = True) -> dict:
    t0 = time.time()
    ctx = stage_data()
    print("[0] очистка:", ctx["clean_stats"])
    print("[2] разрешения H3:\n", stage_resolution(ctx).to_string(index=False))
    print("[2] сетка:", stage_grid(ctx))
    a = stage_eda(ctx)
    print(f"[1] Moran's I = {a['moran']['I']:.3f} (p = {a['moran']['p_value']:.3f}); ACF:", a["acf_city"])
    stage_features(ctx)
    print("[3] признаки:", ctx["df"].shape, "\n", ctx["leak_check"].to_string(index=False))
    stage_splits(ctx)
    print(f"[4] пространственный тест: округ {ctx['district']}")
    stage_models(ctx)
    stage_diagnostics(ctx)
    print("[4] диагностика:\n", ctx["diag"].to_string(index=False), "\n", ctx["var_tab"].to_string(index=False))
    if with_groupkfold:
        print("[4] GroupKFold по округам:\n", stage_groupkfold(ctx).round(4).to_string())
    stage_importance(ctx)
    print("[6] вклад групп признаков (gain):\n", ctx["group_gain"].round(3).to_string())
    print("[4] эксперимент с утечкой (признак slot):\n", stage_leakage_demo(ctx).round(4).to_string(index=False))
    stage_ablation(ctx, with_groupkfold=with_groupkfold)
    top10 = stage_maps(ctx)
    print("[7] топ-10 ячеек по MAE:\n", top10[["cell", "district", "dist_loop_km", "mae", "test_mean"]].to_string())
    stage_summary(ctx)
    print(f"Готово за {time.time() - t0:.0f} с")
    return ctx
