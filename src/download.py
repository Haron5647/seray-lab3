"""Загрузка данных с портала открытых данных Чикаго (Socrata API).

- Преступления 2024 года (датасет ijzp-q8t2) — постранично, в parquet.
- Полицейские участки (z8bn-74gv) и станции метро «L» (8pix-ypme) — в csv.
Повторно файлы не скачиваются, если уже лежат в data/raw/.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import requests

BASE = "https://data.cityofchicago.org/resource"
CRIMES_ID = "ijzp-q8t2"
POLICE_ID = "z8bn-74gv"
L_STOPS_ID = "8pix-ypme"

CRIME_COLUMNS = ("id,date,primary_type,location_description,arrest,domestic,"
                 "district,community_area,latitude,longitude")
PAGE_SIZE = 50_000

# Примерная рамка Чикаго для отсева ошибочных координат
LAT_MIN, LAT_MAX = 41.6, 42.1
LNG_MIN, LNG_MAX = -87.95, -87.5

# Нулевая точка адресной сетки Чикаго: State St & Madison St (Loop)
LOOP_LAT, LOOP_LNG = 41.8819, -87.6278

TIMEOUT = 120


def _get(url: str, params: dict) -> requests.Response:
    resp = requests.get(url, params=params, timeout=TIMEOUT,
                        headers={"User-Agent": "lab3-h3-student-project"})
    resp.raise_for_status()
    return resp


def download_crimes(raw_dir: Path, year: int = 2024) -> Path:
    """Скачивает преступления за год постранично и сохраняет в parquet."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out = raw_dir / f"crimes_{year}.parquet"
    if out.exists():
        print(f"[download] {out} уже есть — пропускаю загрузку")
        return out

    pages = []
    offset = 0
    while True:
        params = {
            "$select": CRIME_COLUMNS,
            "$where": f"year={year} AND latitude IS NOT NULL",
            "$order": "id",
            "$limit": PAGE_SIZE,
            "$offset": offset,
        }
        text = _get(f"{BASE}/{CRIMES_ID}.csv", params).text
        page = pd.read_csv(io.StringIO(text), dtype={"district": "string",
                                                     "community_area": "string"})
        print(f"[download] offset={offset}: {len(page)} строк")
        if page.empty:
            break
        pages.append(page)
        offset += PAGE_SIZE

    df = pd.concat(pages, ignore_index=True)
    # Дата приходит как локальное время Чикаго без часового пояса — так и оставляем
    df["date"] = pd.to_datetime(df["date"])
    df.to_parquet(out, index=False)
    print(f"[download] сохранено {len(df)} строк в {out}")
    return out


def download_police_stations(raw_dir: Path) -> Path:
    out = Path(raw_dir) / "police_stations.csv"
    if out.exists():
        return out
    data = _get(f"{BASE}/{POLICE_ID}.json", {"$limit": 1000}).json()
    df = pd.DataFrame([{
        "district": r.get("district"),
        "district_name": r.get("district_name"),
        "address": r.get("address"),
        "latitude": float(r["latitude"]),
        "longitude": float(r["longitude"]),
    } for r in data])
    df.to_csv(out, index=False)
    print(f"[download] полицейских участков: {len(df)}")
    return out


def download_l_stations(raw_dir: Path) -> Path:
    """Список остановок «L»; несколько направлений одной станции схлопываются по map_id."""
    out = Path(raw_dir) / "l_stations.csv"
    if out.exists():
        return out
    data = _get(f"{BASE}/{L_STOPS_ID}.json", {"$limit": 5000}).json()
    rows = []
    for r in data:
        loc = r.get("location") or {}
        if "latitude" not in loc:
            continue
        rows.append({
            "map_id": r.get("map_id"),
            "station_name": r.get("station_name"),
            "station_descriptive_name": r.get("station_descriptive_name"),
            "latitude": float(loc["latitude"]),
            "longitude": float(loc["longitude"]),
        })
    df = (pd.DataFrame(rows)
          .groupby("map_id", as_index=False)
          .agg({"station_name": "first", "station_descriptive_name": "first",
                "latitude": "mean", "longitude": "mean"}))
    df.to_csv(out, index=False)
    print(f"[download] станций «L»: {len(df)} (из {len(rows)} остановок)")
    return out


def download_all(raw_dir: Path) -> dict:
    return {
        "crimes": download_crimes(raw_dir),
        "police": download_police_stations(raw_dir),
        "l_stations": download_l_stations(raw_dir),
    }


def load_crimes(raw_dir: Path, year: int = 2024) -> tuple[pd.DataFrame, dict]:
    """Читает сырые преступления и чистит их. Возвращает (df, статистика очистки)."""
    df = pd.read_parquet(Path(raw_dir) / f"crimes_{year}.parquet")
    stats = {"raw_rows": len(df)}

    n_before = len(df)
    df = df.drop_duplicates(subset="id")
    stats["duplicates_removed"] = n_before - len(df)

    in_box = (df["latitude"].between(LAT_MIN, LAT_MAX)
              & df["longitude"].between(LNG_MIN, LNG_MAX))
    stats["outside_bbox_removed"] = int((~in_box).sum())
    df = df[in_box].copy()

    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:  # на всякий случай: держим локальное время без пояса
        df["date"] = df["date"].dt.tz_localize(None)
    df = df[df["date"].dt.year == year]
    df["district"] = pd.to_numeric(df["district"], errors="coerce").astype("Int64")
    stats["clean_rows"] = len(df)
    return df.reset_index(drop=True), stats


def load_pois(raw_dir: Path) -> dict[str, pd.DataFrame]:
    raw_dir = Path(raw_dir)
    police = pd.read_csv(raw_dir / "police_stations.csv")
    # Штаб-квартиру исключаем: нас интересуют районные участки, куда приходят граждане
    police = police[police["district"].astype(str).str.lower() != "headquarters"]
    l_st = pd.read_csv(raw_dir / "l_stations.csv")
    loop = pd.DataFrame({"name": ["Loop (State & Madison)"],
                         "latitude": [LOOP_LAT], "longitude": [LOOP_LNG]})
    return {"police": police.reset_index(drop=True),
            "l_stations": l_st, "loop": loop}


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    download_all(root / "data" / "raw")
