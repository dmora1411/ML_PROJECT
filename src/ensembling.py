"""Ансамбли.

Объединяем предсказания нескольких базовых моделей.
Базовые модели и метод задаются секцией `ensemble` в конфиге.

  - average  — среднее предсказаний моделей;
  - voting   — голосование большинством (для классификации);
  - stacking — мета-модель (Ridge/LinearRegression) учится на OOF-предсказаниях базовых
               моделей и сама находит, как их лучше взвесить.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

from src.metrics import prepare_for_metric, score
from src.train import run_cv, transform_target

def run_ensemble(cfg: dict, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame):
    """Обучает базовые модели и объединяет их. Возвращает (oof_score, test_pred)."""
    ens = cfg["ensemble"]                    
    method = ens["method"]                   # способ объединения (average/voting/stacking)
    task, metric = cfg["task"], cfg["metric"]

    # Для каждой базовой модели собираем её OOF (на train) и усреднённое предсказание на тесте.
    oof_list, test_list = [], []
    for name in ens["base_models"]:
        print(f"\n[ensemble] base model: {name}")
        # Копия конфига с подменённой моделью; вложенный model_params оставляем — run_cv возьмёт нужные по имени.
        base_cfg = {**cfg, "model": name}

        _, oof, test_pred = run_cv(base_cfg, X, y, X_test, refit_full=False)
        oof_list.append(oof)
        test_list.append(test_pred)

    oof_matrix = np.column_stack(oof_list)   # (n_train, n_models) — OOF всех моделей по столбцам
    test_matrix = np.column_stack(test_list) # (n_test, n_models)  — тест-предсказания всех моделей

    if method == "average":
        # Простое среднее предсказаний по моделям.
        ens_oof, ens_test = oof_matrix.mean(axis=1), test_matrix.mean(axis=1)
    elif method == "voting":
        # Голосование большинством
        ens_oof, ens_test = _voting(oof_matrix, test_matrix, task)
    elif method == "stacking":
        # Мета-модель поверх OOF базовых моделей.
        meta = ens.get("meta", "ridge")
        ens_oof, ens_test = _stacking(oof_matrix, test_matrix, transform_target(y, cfg), meta, task)
    else:
        raise ValueError(f"Unknown method of ensemble '{method}' (average/voting/stacking)")

    # Метрика ансамбля по OOF
    oof_score = score(transform_target(y, cfg), prepare_for_metric(ens_oof, task, metric), metric)
    print(f"\n[ensemble {method}] OOF {metric} = {oof_score:.4f}")
    return oof_score, ens_test

def _voting(oof_matrix: np.ndarray, test_matrix: np.ndarray, task: str):
    """Голосование большинством: каждую вероятность переводим в класс 0/1 и берём средний голос."""
    if task != "classification":
        raise ValueError("voting is available only for classification tasks")
    oof_votes = (oof_matrix >= 0.5).mean(axis=1)    # доля моделей, проголосовавших за класс 1 (train)
    test_votes = (test_matrix >= 0.5).mean(axis=1)  # то же для теста
    return oof_votes, test_votes

def _stacking(oof_matrix: np.ndarray, test_matrix: np.ndarray, y_train: np.ndarray,
              meta: str, task: str):
    """Мета-модель учится на OOF базовых моделей и комбинирует их предсказания"""
    if task == "classification" and meta == "logreg":
        model = LogisticRegression(max_iter=1000)
        model.fit(oof_matrix, y_train.astype(int))
        return model.predict_proba(oof_matrix)[:, 1], model.predict_proba(test_matrix)[:, 1]


    model = Ridge(alpha=1.0) if meta == "ridge" else LinearRegression()  # выбор мета-модели
    model.fit(oof_matrix, y_train)                                       # учим мету на OOF базовых
    return model.predict(oof_matrix), model.predict(test_matrix)         # предсказания на train и test
