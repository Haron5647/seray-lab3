"""Полный пайплайн ЛР3: загрузка данных -> сетка H3 -> признаки -> валидация -> модели -> карты.

Запуск:  python run_all.py            (с GroupKFold по округам)
         python run_all.py --fast     (без GroupKFold)
"""
import sys

from src import pipeline

if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # русский вывод в консоли Windows
    except AttributeError:
        pass
    pipeline.main(with_groupkfold="--fast" not in sys.argv)
