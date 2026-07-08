"""Препроцессинг данных"""

import numpy as np  
import pandas as pd 
from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline  
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder, StandardScaler

def build_preprocessor(X: pd.DataFrame, cat_encoding: str = "onehot") -> ColumnTransformer:
    """
    Строит препроцессор: пайплайн обработок для числовых и категориальных переменных.

    Числовые: пропуски -> медиана, затем стандартизация (нужна линейным моделям и KNN).
    Категориальные: пропуски -> самое частое значение, затем кодирование:
        - onehot - отдельная колонка на каждую категорию;
        - ordinal - порядковые номера для категорий;
        - target - категории заменяются средним значением таргета для этой категории.
    """
    num_cols = X.select_dtypes(include="number").columns.tolist()  # числовые колонки
    cat_cols = [c for c in X.columns if c not in num_cols]         # всё остальное считаем категориальным

    # Пайплайн для числовых: заполнить пропуски медианой -> стандартизировать (среднее 0, std 1).
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    # Пайплайн для категориальных: заполнить пропуски модой -> закодировать выбранным способом.
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", _make_encoder(cat_encoding))
    ])

    # ColumnTransformer применит numeric к num_cols и categorical к cat_cols, результаты склеит.
    return ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols)
    ])


def _make_encoder(kind: str):
    """
    Возвращает кодировщик категорий по имени.
    """
    if kind == "onehot":   # отдельная бинарная колонка на каждую категорию
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if kind == "ordinal":  # одна числовая колонка; неизвестные на test -> -1
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if kind == "target":   # категория -> сглаженное среднее таргета
        return TargetEncoder(target_type="auto", smooth="auto", cv=5)

    raise ValueError(f"Unknown cat_encoding '{kind}' (onehot/ordinal/target)")


def drop_uninform_columns(
        X: pd.DataFrame,
        X_test: pd.DataFrame,
        drop_constant: bool = True,
        corr_threshold: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Убирает бесполезные признаки из train и test. Возвращает (X, X_test, названия_удаленных).

    - константные (одно значение) — не несут сигнала;
    - сильно скоррелированные (|corr| > порога) — дублируют друг друга; из пары убираем одну.
    Решение принимаем по train, удаляем из обоих наборов.
    """
    to_drop: list[str] = []  

    if drop_constant:
        # Константная колонка = не более одного уникального значения.
        to_drop += [c for c in X.columns if X[c].nunique(dropna=False) <= 1]

    if corr_threshold is not None:
        corr = X.select_dtypes(include="number").corr().abs()  # матрица корреляций числовых фич
        # Берем только верхний треугольник (без диагонали), чтобы каждую пару рассмотреть один раз.
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        # Колонку удаляем, если она сильно коррелирует хотя бы с одной другой (и ещё не в списке).
        to_drop += [c for c in upper.columns if c not in to_drop and (upper[c] > corr_threshold).any()]

    if to_drop:
        X = X.drop(columns=to_drop)            # удаляем выбранные колонки из train
        X_test = X_test.drop(columns=to_drop)  # те же колонки из test
    return X, X_test, to_drop
