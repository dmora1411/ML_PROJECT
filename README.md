# ML Pipeline: Titanic & House Prices

ML-проект для двух Kaggle-задач:
- **Titanic** (классификация — выживание пассажира)
- **House Prices** (регрессия — цена дома)

## Структура проекта

```
my_ml_project/
├── main.py                 # точка входа: один запуск по конфигу
├── run_experiments.py      # перебор всех моделей обеих задач -> leaderboard
├── requirements.txt        # зависимости
├── configs/
│   ├── titanic.yaml        # конфиг задачи Titanic
│   └── house_prices.yaml   # конфиг задачи House Prices
├── src/
│   ├── load.py             # загрузка данных, отделение таргета/id
│   ├── features.py         # feature engineering 
│   ├── preprocessing.py    # ColumnTransformer + чистка неинформативных колонок
│   ├── models.py           # build_model: фабрика моделей + TorchMLP
│   ├── metrics.py          # метрики по имени из конфига
│   ├── train.py            # CV+OOF, сохранение сабмита и результата
│   └── ensembling.py       # ансамбли моделей (average / voting / stacking)
├── data/                   # исходные датасеты в csv 
└── outputs/                # сабмиты и leaderboard
```

## Установка

```bash
# 1. Окружение (conda)
conda create -n my_env python=3.12
conda activate my_env

# 2. Зависимости
pip install -r requirements.txt
```

## Данные

- Titanic: https://www.kaggle.com/competitions/titanic
- House Prices: https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques

## Запуск

```bash
# Одна модель (берётся из поля model в конфиге)
python main.py --config configs/titanic.yaml
python main.py --config configs/house_prices.yaml

# Быстро сменить модель без правки конфига
python main.py --config configs/titanic.yaml --model catboost

# Перебор всез моделей + ансамбль -> outputs/results/leaderboard.csv
python run_experiments.py
```

Результаты:
- метрика печатается в консоль (по фолдам и итоговый OOF);
- сабмит: `outputs/submissions/<task>_<model>.csv`;
- сравнение моделей: `outputs/results/leaderboard.csv`.



## Доступные модели

`logreg`, `ridge`, `lasso`, `elasticnet`, `knn`, `tree`, `rf`,
`lightgbm`, `xgboost`, `catboost`, `mlp` (PyTorch).
