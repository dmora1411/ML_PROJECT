"""Обучение с кросс-валидацией и сохранение результатов.

run_cv обучает модель по фолдам и считает метрику по out-of-fold предсказаниям.
Помимо метрики возвращает сами OOF-предсказания, они нужны для стекинга.
Функции save_submission и log_result сохраняют артефакты (сабмит и строку в общей таблице).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.metrics import prepare_for_metric, score
from src.models import build_model
from src.preprocessing import build_preprocessor

def transform_target(y, cfg: dict) -> np.ndarray:
    """Прямое преобразование таргета перед обучением (log для скошенной регрессии)."""
    y = np.asarray(y, dtype=float)   

    return np.log1p(y) if cfg.get("target_transform") == "log" else y

def run_cv(cfg: dict, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame,
           refit_full: bool = True):
    """
    Кросс-валидация. Возвращает (oof_score, oof, test_pred).

    oof_score - честная метрика по out-of-fold предсказаниям (ВСЕГДА считается по фолдам);
    oof - предсказания на валидации для каждого объекта train (нужны для стекинга);
    test_pred - предсказание на тесте (в обучающей шкале таргета);
    refit_full - финальная модель обучается на всем трейне (дефолт).

    """
    task, metric = cfg["task"], cfg["metric"]
    y_train = transform_target(y, cfg)
    model_params = cfg.get("model_params", {}).get(cfg["model"], {})  # параметры текущей модели

    folds = _make_folds(cfg, y)                          # список пар индексов (train_idx, valid_idx)
    oof = np.zeros(len(y_train))                         # предсказания на валидации, собранные по фолдам
    fold_test_pred = np.zeros(len(X_test))               # усреднение фолдов (нужно только при refit_full=false)

    # Кросс-валидация
    for i, (train_idx, valid_idx) in enumerate(folds, start=1):
        pipe = _make_pipe(cfg, X, task, model_params)     # свежий пайплайн на каждый фолд
        pipe.fit(X.iloc[train_idx], y_train[train_idx])   # обучаем только на train-фолдах 

        oof[valid_idx] = _predict(pipe, X.iloc[valid_idx], task)     # предсказание на отложенном фолде
        fold_test_pred += _predict(pipe, X_test, task) / len(folds)  # вклад фолда в среднее по тесту

        fold_score = score(y_train[valid_idx], prepare_for_metric(oof[valid_idx], task, metric), metric)
        print(f"    Fold {i}/{len(folds)}: {metric} = {fold_score:.4f}")

    # Оценка качества 
    oof_score = score(y_train, prepare_for_metric(oof, task, metric), metric)
    print(f"OOF {metric} = {oof_score:.4f}")

    # Предсказание на тесте: одна модель на всех данных либо усреднение фолдов
    if refit_full:
        final = _make_pipe(cfg, X, task, model_params)
        final.fit(X, y_train)                            
        test_pred = _predict(final, X_test, task)
    else:
        test_pred = fold_test_pred

    return oof_score, oof, test_pred

def _make_pipe(cfg: dict, X: pd.DataFrame, task: str, model_params: dict) -> Pipeline:
    """Собирает пайплайн: препроцессор (по конфигу) + модель с ее параметрами."""
    return Pipeline([
        ("prep", build_preprocessor(X, cfg.get("cat_encoding", "onehot"))),
        ("model", build_model(cfg["model"], task, model_params)),
    ])

def _make_folds(cfg: dict, y: pd.Series):
    """Stratified K-Fold для классификации (баланс классов), обычный K-Fold для регрессии."""
    n, seed = cfg["cv_folds"], cfg["seed"]               # число фолдов и сид из конфига
    if cfg["task"] == "classification":
        # Стратификация сохраняет доли классов в каждом фолде (важно при дисбалансе).
        return list(StratifiedKFold(n, shuffle=True, random_state=seed).split(y, y))
    return list(KFold(n, shuffle=True, random_state=seed).split(y))

def _predict(pipe: Pipeline, X: pd.DataFrame, task: str) -> np.ndarray:
    """Для классификации возвращаем вероятность класса 1, для регрессии — само значение."""
    if task == "classification":
        return pipe.predict_proba(X)[:, 1]               # столбец вероятностей класса 1
    return pipe.predict(X)                               # регрессия: предсказанное число

def save_submission(cfg: dict, test_ids, test_pred: np.ndarray, model_name: str | None = None) -> Path:
    """
    Сохраняет сабмит в формате соревы: классы 0/1 для титаника или цена в исходной шкале для домов.

    model_name переопределяет имя в названии файла (для ансамблей).
    """
    out_dir = Path("outputs/submissions")               # папка для сабмитов
    out_dir.mkdir(parents=True, exist_ok=True)         

    if cfg["task"] == "classification":
        preds = (test_pred >= 0.5).astype(int)          # вероятность -> класс 0/1 по порогу 0.5
    elif cfg.get("target_transform") == "log":
        preds = np.expm1(test_pred)                     # возврат в исходную шкалу цены
    else:
        preds = test_pred                               

    # Если id нет в данных, то подставляем порядковые номера 
    ids = test_ids if test_ids is not None else np.arange(len(preds))
    name = model_name or cfg["model"]                   
    path = out_dir / f"{cfg['task']}_{name}.csv"
    # Собираем таблицу сабмита: колонка id + колонка предсказаний с именем таргета.
    pd.DataFrame({cfg.get("id_col", "id"): ids, cfg["target"]: preds}).to_csv(path, index=False)
    print("Submit:", path)
    return path

def log_result(cfg: dict, oof_score: float, model_name: str | None = None) -> None:
    """Дописывает строку результата в общую таблицу outputs/results/leaderboard.csv."""
    out_dir = Path("outputs/results")                   # папка для таблицы результатов
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "leaderboard.csv"


    row = pd.DataFrame([{
        "task": cfg["task"],
        "model": model_name or cfg["model"],
        "features": cfg.get("features", "none"),
        "metric": cfg["metric"],
        "oof_score": round(oof_score, 5),
    }])

    row.to_csv(path, mode="a", header=not path.exists(), index=False)
