"""Перебор моделей по обеим задачам"""
import yaml
from main import set_seed
from src.ensembling import run_ensemble
from src.features import add_features
from src.load import load_data
from src.preprocessing import drop_uninform_columns
from src.train import log_result, run_cv, save_submission

# Какие модели прогонять для каждой задачи
EXPERIMENTS = {
    "configs/titanic.yaml": ["logreg", "knn", "tree", "rf", "lightgbm", "xgboost", "catboost", "mlp"],
    "configs/house_prices.yaml": ["ridge", "lasso", "elasticnet", "knn", "rf",
                                  "lightgbm", "xgboost", "catboost", "mlp"],
}

def main():
    for config_path, model_names in EXPERIMENTS.items():
        # Читаем конфиг задачи
        with open(config_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        set_seed(cfg["seed"])   # фиксируем случайность для воспроизводимости


        X, y, X_test, test_ids = load_data(cfg)
        X = add_features(X, cfg["features"])
        X_test = add_features(X_test, cfg["features"])
        X, X_test, _ = drop_uninform_columns(
            X, X_test, cfg.get("drop_constant", True), cfg.get("corr_threshold")
        )

        # Прогоняем каждую модель по очереди
        for name in model_names:
            cfg["model"] = name          
            print(f"\n[{cfg['task']}] {name}")
            try:
                oof_score, _, test_pred = run_cv(cfg, X, y, X_test)
            except Exception as e:      
                print(f"Passed {name}: {e}")
                continue
            save_submission(cfg, test_ids, test_pred, name)   # сабмит модели
            log_result(cfg, oof_score, name)                  # строка в leaderboard

        # ансамбль поверх нескольких моделей
        method = cfg["ensemble"]["method"]
        print(f"\n[{cfg['task']}] ensemble_{method}")
        oof_score, test_pred = run_ensemble(cfg, X, y, X_test)
        save_submission(cfg, test_ids, test_pred, f"ensemble_{method}")
        log_result(cfg, oof_score, f"ensemble_{method}")

    print("\nDone. Models comparison: outputs/results/leaderboard.csv")

if __name__ == "__main__":
    main()
