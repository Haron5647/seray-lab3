# ЛР №3. Прогнозирование числа преступлений в Чикаго по ячейкам H3

Пространственно-временной ML на гексагональной сетке Uber H3: данные полиции Чикаго «Crimes – 2001 to Present»
за 2024 год, целевая переменная — число преступлений в гексагоне H3 (res 7) за 3-часовой интервал.

* Отчёт для защиты: [`report/REPORT.md`](report/REPORT.md)
* Выполненный ноутбук: [`notebooks/lab3_chicago_crime.ipynb`](notebooks/lab3_chicago_crime.ipynb)
* Сводная таблица метрик: [`results/metrics.md`](results/metrics.md)
* Инструкция к защите (план выступления, цифры, теория и глоссарий, вопросы и ответы): [`report/DEFENSE.md`](report/DEFENSE.md)

## Как воспроизвести

Нужен Python 3.11+ (проверено на 3.11, Windows 11; код кроссплатформенный — пути через `pathlib`).

**Windows (PowerShell):**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_all.py
```

**Linux / macOS:**
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_all.py
```

`run_all.py` выполняет весь пайплайн: загрузка данных → сетка H3 → признаки → три стратегии валидации × три модели →
GroupKFold по округам → важность признаков и абляция → карты. Ключ `--fast` пропускает GroupKFold.

Ориентировочное время: загрузка данных ~1–2 мин (один раз, далее берётся из `data/raw/`), расчёты ~4 мин
(`--fast` — ~2 мин). Объём данных: ~260 тыс. событий, ~410 тыс. строк в матрице признаков.

**Ноутбук** (вызывает те же функции из `src/`, выполняется ~5 мин):
```powershell
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name python3
$env:JUPYTER_PREFER_ENV_PATH = "1"
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/lab3_chicago_crime.ipynb
```
Первые две команды регистрируют ядро `python3` внутри `.venv`, чтобы ноутбук выполнялся интерпретатором окружения,
а не системным Python. Запуск именно через `python -m nbconvert`: обёртка `jupyter nbconvert` ищет подкоманду в
`PATH` и может подхватить системную установку Jupyter (на Linux: `.venv/bin/...` и `export JUPYTER_PREFER_ENV_PATH=1`).

## Структура

```
README.md              — этот файл
requirements.txt       — зафиксированные версии пакетов (pip freeze)
docs/                  — методичка (metodichka_lab3.pdf) и лекция 6 (lecture6.pdf)
data/raw/              — скачанные данные (не в git)
data/processed/        — сетка и признаки в parquet (не в git)
src/
  download.py          — загрузка с портала (Socrata API), очистка, точки интереса
  grid.py              — H3 (API v4), выбор разрешения, регулярная сетка, соседство
  eda.py               — Moran's I (numpy, перестановочный тест), ACF
  features.py          — дистанционные (Хаверсин), календарные, лаги, соседи H3, проверка утечки
  validation.py        — random / хронологическое / пространственное разбиение, GroupKFold по округам
  models.py            — бейзлайн, Ridge, LightGBM, метрики, важность, абляция
  viz.py               — карты (folium html + geopandas png) и графики
  pipeline.py          — этапы пайплайна (общие для run_all.py и ноутбука)
run_all.py             — запуск всего пайплайна
notebooks/lab3_chicago_crime.ipynb — основной ноутбук для защиты (выполнен, с выводами)
results/               — метрики, таблицы, графики, карты (maps/*.html + *.png)
report/REPORT.md       — отчёт для защиты
```

Основные файлы `results/`: `metrics.csv`, `metrics.md`, `metrics_groupkfold.csv`, `ablation.csv`,
`h3_resolution.csv`, `autocorrelation.json`, `diagnostics_*.csv`, `leakage_demo_slot.csv`,
`feature_importance.png`, `ridge_coefficients.png`, `top10_error_cells.csv`, `summary.json`,
`maps/target_heatmap.*`, `maps/error_map_chrono.*`, `maps/error_map_chrono_bias.*`, `maps/error_map_spatial.*`.

## Принятые решения

| Решение | Обоснование |
|---|---|
| Данные: 2024 год, только записи с координатами | по заданию; 257 522 строки (ожидалось ~257,5 тыс.) |
| Очистка: дубликаты `id` — 0, вне рамки Чикаго — 0 | рамка широта 41.6–42.1, долгота −87.95…−87.5; выбросов в выгрузке 2024 г. нет |
| `date` — локальное время без часового пояса | так отдаёт портал; переходы на летнее время не влияют на 3-часовые слоты существенно |
| Полицейские участки: 22 районных, штаб-квартира (3510 S Michigan) исключена | признак — «близость к районному участку», штаб не принимает граждан как участок |
| Станции «L»: 302 остановки схлопнуты в 144 станции по `map_id` (среднее координат) | одна станция = одна точка интереса |
| Центр — State St & Madison St (41.8819, −87.6278) | нулевая точка адресной сетки Чикаго |
| H3 res 7 (~5,2 км²) | таблица res 6/7/8: res 8 — 90 % нулей, res 6 — 29 ячеек (см. отчёт, раздел 3) |
| Шаг 3 часа, 2928 слотов | компромисс между разреженностью и суточным циклом |
| Порог ячеек: ≥ 20 событий за год → 142 из 153 ячеек; отброшено 11 ячеек и 85 событий | краевые ячейки за городом / в озере |
| Пустые пары «ячейка-слот» = 0 | честный ноль (событий не зарегистрировано), не пропуск |
| Округ ячейки — мода `district` по событиям внутри ячейки | для пространственной валидации |
| Соседи вне набора ячеек игнорируются; если соседей нет, среднее = 0 | у всех 142 ячеек ≥ 1 соседа k=1, так что случай «нет соседей» не возник |
| Лаги считаются в матричной форме: панель сортируется по (cell, slot) и разворачивается в матрицу «слоты × ячейки», сдвиг `shift(k)` и `rolling` идут по столбцам (каждый столбец — ряд одной ячейки) | эквивалентно `sort_values(["cell","time"]).groupby("cell").shift(k)`, но заодно даёт матрицу для соседей H3 (`T @ A`); эквивалентность подтверждена юнит-проверкой `lag_1(t) = target(t−1)`, `lag_56(t) = target(t−56)` |
| Прогрев: удалены первые 56 слотов | неделя для `lag_56` и окна 56 |
| Пространственный тест — округ 9 (Deering) | 11 291 преступление — ровно медиана по 23 округам (включая служебный 31 с 5–14 событиями); 6 ячеек; требование ≥ 3 ячеек в округе |
| Буфер k=1 вокруг тестового округа (13 ячеек) исключён из train | иначе target теста протекает в train через признаки соседей |
| Early stopping LightGBM: последние 14 дней train каждой стратегии, затем дообучение на всём train с найденным числом деревьев | единое правило для всех стратегий; последние 2 недели перед тестом не теряются |
| Ridge: `RidgeCV`, alpha ∈ logspace(−3, 4, 15), GCV на train; прогноз обрезан нулём | счётчик не может быть отрицательным |
| LightGBM: `deterministic=True`, `force_row_wise=True`, `random_state=42` | воспроизводимость |
| Добавлен `src/eda.py` и `src/pipeline.py` сверх заданной структуры | автокорреляция вынесена отдельно; этапы общие для `run_all.py` и ноутбука |
| Доп. диагностики: сравнение random- и chrono-модели на одних строках, доля межъячеечной дисперсии, эксперимент с признаком `slot`, абляция на GroupKFold и набор D без координат | чтобы честно объяснить расхождения стратегий (утечки через random-разбиение на этих данных не оказалось) |
| GroupKFold по округам (5 фолдов, буфер k=1) выполнен | дополнительный пункт задания |

## Соответствие чек-листу методички

| Пункт | Где закрыт |
|---|---|
| **Этап 1.** Координаты → ячейки H3, выбор и обоснование разрешения | `src/grid.py` (`add_h3`, `resolution_table`); `results/h3_resolution.csv`; отчёт §3; ноутбук «Выбор разрешения H3» |
| Регулярная пространственно-временная сетка, восстановление пропущенных интервалов | `src/grid.py` (`build_grid`, проверки assert); отчёт §3; ноутбук «Регулярная сетка» |
| ≥ 2 дистанционных признака (Хаверсин) | `src/features.py` (`haversine_km`, `nearest_poi_km`): `dist_loop_km`, `dist_police_km`, `dist_l_station_km`; отчёт §4 |
| **Этап 2.** Календарные признаки с sin/cos | `src/features.py` (`calendar_features`); отчёт §5 |
| Лаги и скользящие статистики со сдвигом, без утечки | `src/features.py` (`lag_features`, `check_no_leakage`); отчёт §5 |
| Агрегаты по соседям H3 1-го и 2-го порядка за t−1 | `src/features.py` (`grid_ring` k=1, k=2); отчёт §5 |
| **Этап 3.** Случайное разбиение, базовая модель, RMSE/MAE/R² | `src/validation.py` (`random_split`), `src/models.py`; `results/metrics.csv` |
| Хронологическое разбиение | `src/validation.py` (`chrono_split`); `results/metrics.csv` |
| Исключение географического кластера (округа) | `src/validation.py` (`spatial_split`, буфер k=1; `group_kfold_splits`); `results/metrics.csv`, `results/metrics_groupkfold.csv` |
| Сравнение трёх способов и объяснение (автокорреляция) | отчёт §7; `results/autocorrelation.json`, `results/diagnostics_*.csv`, `results/leakage_demo_slot.csv` |
| **Этап 4.** ≥ 2 разнотипные модели на едином пайплайне | `src/models.py` (`run_split`: бейзлайн, Ridge, LightGBM); отчёт §6 |
| Важность признаков, вклад пространственно-временных лагов | `results/feature_importance.png`, `results/ridge_coefficients.png`, `results/ablation.csv`; отчёт §8 |
| Карта ошибок по гексагонам, зоны максимальной ошибки и их объяснение | `results/maps/error_map_*.html/.png`, `results/top10_error_cells.csv`; отчёт §9 |
| **Защита 1.** Обоснование разрешения H3 и дистанционных признаков | отчёт §3, §4 |
| **Защита 2.** Сводная таблица метрик (стратегии × алгоритмы) | `results/metrics.md`; отчёт §6 |
| **Защита 3.** Тепловая картограмма целевой переменной и карта ошибок | `results/maps/target_heatmap.*`, `results/maps/error_map_chrono.*`, `results/maps/error_map_spatial.*`; отчёт §9 |
| **Защита 4.** Аналитический вывод о применимости | отчёт §10 |
