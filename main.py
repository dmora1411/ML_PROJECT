"""Запускает этапы пайплайна по очереди"""
import argparse
import random

import numpy as np
import torch
import yaml

from src.ensembling import run_ensemble
from src.features import add_features
from src.load import load_data
from src.preprocessing import drop_uninform_columns
from src.train import log_result, run_cv, save_submission

def set_seed(seed: int):
    """Фиксирует генераторы случайности для воспроизводимости (random, numpy, torch)."""
    random.seed(seed)         
    np.random.seed(seed)      
    torch.manual_seed(seed)   

def main():
    # Разбираем аргументы командной строки
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to YAML-config")
    parser.add_argument("--model", default=None, help="define model from config")
    args = parser.parse_args()

    # Читаем YAML-конфиг эксперимента
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Если модель передана флагом --model — переопределяем только имя модели

    if args.model:
        cfg["model"] = args.model

    set_seed(cfg["seed"])          # фиксируем случайность до любых вычислений
    print(f"task={cfg['task']} | model={cfg['model']} | metric={cfg['metric']}")

    # загрузка данных
    X, y, X_test, test_ids = load_data(cfg)
    # feature engineering 
    X = add_features(X, cfg["features"])
    X_test = add_features(X_test, cfg["features"])
    # убираем неинформативные колонки
    X, X_test, _ = drop_uninform_columns(
        X, X_test, cfg.get("drop_constant", True), cfg.get("corr_threshold")
    )

    # ансамбль нескольких моделей или одиночная модель - по конфигу.
    if cfg.get("ensemble", {}).get("enabled"):
        model_name = f"ensemble_{cfg['ensemble']['method']}"
        oof_score, test_pred = run_ensemble(cfg, X, y, X_test)
    else:
        model_name = cfg["model"]
        oof_score, _, test_pred = run_cv(cfg, X, y, X_test)

    # сохраняем сабмит и дописываем результат в общую таблицу.
    save_submission(cfg, test_ids, test_pred, model_name)
    log_result(cfg, oof_score, model_name)

if __name__ == "__main__":
    main()
