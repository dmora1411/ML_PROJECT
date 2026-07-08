"""Метрики
Функция score() считает метрику по ее имени из конфига.
PROBA_METRICS перечисляет метрики, которым нужны вероятности (а не метки классов) —
train.py по этому списку решает, передавать вероятность или класс 0/1.
"""
import numpy as np  
from sklearn.metrics import ( 
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)

# Метрики, которым на вход нужны вероятности, а не метки 0/1 (например, ROC-AUC).
PROBA_METRICS = {"roc_auc"}

def prepare_for_metric(pred, task: str, metric: str):
    """
    Готовит предсказание под метрику: accuracy/f1 нужны метки 0/1, roc_auc - вероятности.

    Для классификации модель отдаёт вероятность класса 1; если метрике нужны метки,
    переводим по порогу 0.5. Для регрессии возвращаем как есть.
    """

    if task == "classification" and metric not in PROBA_METRICS:
        return (np.asarray(pred) >= 0.5).astype(int)

    return pred

def score(y_true, y_pred, metric: str) -> float:
    """Возвращает значение метрики по имени."""
    # Словарь: имя метрики из конфига -> соответствующая функция sklearn.
    funcs = {
        "accuracy": accuracy_score,
        "f1": f1_score,
        "roc_auc": roc_auc_score,
        "mae": mean_absolute_error,
        "r2": r2_score,
        "rmse": root_mean_squared_error,
        "mse": mean_squared_error,
    }

    if metric not in funcs:
        raise ValueError(f"Unknown metric '{metric}'. Available: {list(funcs)}")

    return float(funcs[metric](y_true, y_pred))
