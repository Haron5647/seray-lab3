"""Модели (наивный бейзлайн, Ridge, LightGBM), метрики и единый пайплайн оценки."""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .validation import early_stopping_mask

RANDOM_STATE = 42
RIDGE_ALPHAS = np.logspace(-3, 4, 15)
LGBM_PARAMS = dict(objective="poisson", n_estimators=1000, learning_rate=0.05, num_leaves=63,
                   random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
                   deterministic=True, force_row_wise=True)
EARLY_STOPPING_ROUNDS = 50
MODEL_NAMES = {"baseline": "Бейзлайн (lag_56)", "ridge": "Ridge", "lgbm": "LightGBM"}


def metrics(y_true, y_pred) -> dict:
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "MAE": float(mean_absolute_error(y_true, y_pred)),
            "R2": float(r2_score(y_true, y_pred))}


def fit_ridge(X: pd.DataFrame, y: np.ndarray) -> Pipeline:
    """StandardScaler + RidgeCV: масштаб и alpha подбираются только на train (GCV внутри train)."""
    model = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=RIDGE_ALPHAS))])
    return model.fit(X, y)


def predict_ridge(model, X) -> np.ndarray:
    return np.clip(model.predict(X), 0, None)  # счётчик не бывает отрицательным


def fit_lgbm(X: pd.DataFrame, y: np.ndarray, times: pd.Series) -> tuple[lgb.LGBMRegressor, int]:
    """LightGBM (Poisson). Число деревьев — early stopping по последним 2 неделям train,
    затем дообучение на всём train с найденным числом деревьев."""
    val = early_stopping_mask(times, days=14)
    probe = lgb.LGBMRegressor(**LGBM_PARAMS)
    probe.fit(X[~val], y[~val], eval_X=X[val], eval_y=y[val], eval_metric="poisson",
              callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)])
    best_iter = int(probe.best_iteration_ or LGBM_PARAMS["n_estimators"])
    final = lgb.LGBMRegressor(**{**LGBM_PARAMS, "n_estimators": best_iter})
    final.fit(X, y)
    return final, best_iter


def run_split(df: pd.DataFrame, split: dict, features: list[str],
              models=("baseline", "ridge", "lgbm"), verbose: bool = True) -> dict:
    """Обучает модели на train одного разбиения и оценивает на его test.

    Возвращает {"metrics": DataFrame, "pred": DataFrame(test-строки + прогнозы), "models": {...}}.
    """
    tr, te = split["train_idx"], split["test_idx"]
    X_tr, X_te = df.iloc[tr][features], df.iloc[te][features]
    y_tr, y_te = df["target"].to_numpy()[tr], df["target"].to_numpy()[te]
    pred = df.iloc[te][["cell", "slot", "time", "district", "target"]].copy()
    rows, fitted = [], {}

    for m in models:
        t0 = time.time()
        extra = {}
        if m == "baseline":
            p = df["lag_56"].to_numpy()[te]
        elif m == "ridge":
            model = fit_ridge(X_tr, y_tr)
            p = predict_ridge(model, X_te)
            extra["alpha"] = float(model.named_steps["ridge"].alpha_)
            fitted[m] = model
        elif m == "lgbm":
            model, best_iter = fit_lgbm(X_tr, y_tr, df.iloc[tr]["time"])
            p = model.predict(X_te)
            extra["best_iter"] = best_iter
            fitted[m] = model
        else:
            raise ValueError(m)
        pred[f"pred_{m}"] = p
        row = {"strategy": split["name"], "model": m, **metrics(y_te, p),
               "MAE_rel": float(np.mean(np.abs(y_te - p)) / np.mean(y_te)),  # MAE / среднее факта
               "n_train": len(tr), "n_test": len(te), "fit_sec": round(time.time() - t0, 1), **extra}
        rows.append(row)
        if verbose:
            print(f"  [{split['name']:>8}] {m:<8} RMSE={row['RMSE']:.4f} MAE={row['MAE']:.4f} "
                  f"R2={row['R2']:.4f} ({row['fit_sec']} c) {extra}")
    return {"metrics": pd.DataFrame(rows), "pred": pred, "models": fitted}


def metrics_wide(metrics_long: pd.DataFrame, strategies=("random", "chrono", "spatial")) -> pd.DataFrame:
    """Строки = модели, колонки = (стратегия, метрика)."""
    m = metrics_long[metrics_long["strategy"].isin(strategies)]
    wide = m.pivot(index="model", columns="strategy", values=["RMSE", "MAE", "R2"])
    wide = wide.swaplevel(0, 1, axis=1)
    cols = [(s, k) for s in strategies for k in ("RMSE", "MAE", "R2")]
    wide = wide[cols].reindex(["baseline", "ridge", "lgbm"])
    wide.index = [MODEL_NAMES[i] for i in wide.index]
    return wide


STRATEGY_NAMES = {"random": "Случайное", "chrono": "Хронологическое", "spatial": "Пространственное"}


def metrics_markdown(wide: pd.DataFrame) -> str:
    strategies = list(dict.fromkeys(s for s, _ in wide.columns))
    head1 = "| Модель | " + " | ".join(
        f"{STRATEGY_NAMES.get(s, s)}: {k}" for s in strategies for k in ("RMSE", "MAE", "R²")) + " |"
    n_cols = 1 + 3 * len(strategies)
    sep = "|" + "|".join(["---"] + [":---:"] * (n_cols - 1)) + "|"
    lines = [head1, sep]
    for name, row in wide.iterrows():
        cells = []
        for s in strategies:
            cells += [f"{row[(s, 'RMSE')]:.4f}", f"{row[(s, 'MAE')]:.4f}", f"{row[(s, 'R2')]:.4f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def lgbm_importance(model: lgb.LGBMRegressor, features: list[str]) -> pd.DataFrame:
    gain = model.booster_.feature_importance(importance_type="gain")
    split = model.booster_.feature_importance(importance_type="split")
    imp = pd.DataFrame({"feature": features, "gain": gain, "split": split})
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    return imp.sort_values("gain", ascending=False).reset_index(drop=True)


def ridge_coefficients(model: Pipeline, features: list[str]) -> pd.DataFrame:
    """Стандартизованные коэффициенты: признаки прошли StandardScaler, поэтому сравнимы по модулю."""
    coef = model.named_steps["ridge"].coef_
    out = pd.DataFrame({"feature": features, "coef_std": coef, "abs_coef": np.abs(coef)})
    return out.sort_values("abs_coef", ascending=False).reset_index(drop=True)


def ablation(df: pd.DataFrame, splits: dict | list[dict], feature_sets: dict[str, list[str]],
             label: str = "") -> pd.DataFrame:
    """Абляция LightGBM: метрики для наборов признаков и прирост относительно предыдущего.

    `splits` — одно разбиение или список фолдов (тогда метрики усредняются по фолдам).
    """
    splits = [splits] if isinstance(splits, dict) else splits
    rows = []
    for name, feats in feature_sets.items():
        ms = pd.concat([run_split(df, s, feats, models=("lgbm",), verbose=False)["metrics"]
                        for s in splits])
        r = ms[["RMSE", "MAE", "R2"]].mean()
        rows.append({"validation": label, "set": name, "n_features": len(feats),
                     "RMSE": r["RMSE"], "MAE": r["MAE"], "R2": r["R2"],
                     "R2_std_folds": ms["R2"].std() if len(ms) > 1 else np.nan})
        print(f"  [ablation {label}] {name}: RMSE={r['RMSE']:.4f} MAE={r['MAE']:.4f} R2={r['R2']:.4f}")
    out = pd.DataFrame(rows)
    out["delta_RMSE_vs_prev"] = out["RMSE"].diff()
    out["delta_R2_vs_prev"] = out["R2"].diff()
    out["delta_R2_vs_A"] = out["R2"] - out["R2"].iloc[0]
    return out
