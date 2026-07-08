"""
Базовые ML-модели и MLP.

Функция build_model возвращает модель по имени из конфига. 
Все модели имеют sklearn-интерфейс. MLP на PyTorch завёрнут в TorchMLP с тем же интерфейсом.
"""
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

def build_model(name: str, task: str, params:dict):
    """Создает модель по имени. params (из конфига) уходят в конструктор модели."""
    clf = task == "classification"
    p = dict(params)
    builders = {
        "logreg": lambda: LogisticRegression(max_iter=1000, **p) if clf else LinearRegression(**p),
        "ridge": lambda: Ridge(**p),
        "lasso": lambda: Lasso(**p),
        "elasticnet": lambda: ElasticNet(**p),
        "knn": lambda: (KNeighborsClassifier if clf else KNeighborsRegressor)(**p),
        "tree": lambda: (DecisionTreeClassifier if clf else DecisionTreeRegressor)(**p),
        "rf": lambda: (RandomForestClassifier if clf else RandomForestRegressor)(**p),
        "lightgbm": lambda: (LGBMClassifier if clf else LGBMRegressor)(**p),
        "xgboost": lambda: (XGBClassifier if clf else XGBRegressor)(**p),
        "catboost": lambda: (CatBoostClassifier if clf else CatBoostRegressor)(**p),
        "mlp": lambda: TorchMLP(task=task, **p), 
    }
    if name not in builders:
        raise ValueError(f"Unknown model '{name}'. Available: {list(builders)}")
    return builders[name]()

# Функции активации и оптимизаторы для MLP (выбираются по имени из конфига)
_ACTIVATIONS = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}
_OPTIMIZERS = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}

class _MLP(nn.Module):
    """
    Архитектура сети: блоки Linear -> BatchNorm -> активация -> Dropout, и линейный выход.
    Архитектуру сети можно менять из конфига.
    """

    def __init__(self, in_dim: int, hidden_dims=(128, 64), dropout=0.1, activation="relu"):
        super().__init__()
        activation_cls = _ACTIVATIONS[activation]
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), activation_cls(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1)) # один выход: логит (для классификации) или значение (для регрессии)
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    
class TorchMLP(BaseEstimator):
    """
    sklearn-обертка над _MLP: учит сеть и отдает предсказания через методы fit/predict/predict_proba.

    Наследование от BaseEstimator нужно для совместимости с sklearn Pipeline.
    Классификация: логит + BCE, вероятность = sigmoid. Регрессия: MSE; таргет нормируется
    внутри (нейросети так учатся стабильнее) и возвращается в исходную шкалу при предсказании.
    """

    def __init__(self, task: str, hidden_dims=(128, 64), dropout=0.1, activation="relu",
                    optimizer="adam", lr=1e-3, weight_decay=0.0, batch_size=256, n_epochs=30,
                    scheduler=None):
        self.task = task
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.activation = activation
        self.optimizer = optimizer
        self.lr = lr
        self. weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.scheduler = scheduler


    def fit(self, X, y):
        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Данные и таргет сразу переносим на устройство
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
        y_t = torch.as_tensor(np.asarray(y), dtype=torch.float32).view(-1, 1).to(self.device_)

        if self.task == "regression":
            self.y_mean, self.y_std = float(y_t.mean()), float(y_t.std())
            y_t = (y_t - self.y_mean) / self.y_std

        # Модель тоже на устройство
        self.model = _MLP(X_t.shape[1], tuple(self.hidden_dims), self.dropout, self.activation).to(self.device_)
        # BatchNorm падает на батче из одного объекта - отбрасываем такой хвостовой батч, если он есть
        drop_last = len(X_t) % self.batch_size == 1
        
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size,
                            shuffle=True, drop_last=drop_last)
        
        optimizer = _OPTIMIZERS[self.optimizer](
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = self._make_scheduler(optimizer, total_steps=len(loader) * self.n_epochs)
        loss_fn = nn.BCEWithLogitsLoss() if self.task == "classification" else nn.MSELoss()

        self.model.train()
        for _ in range(self.n_epochs):
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = loss_fn(self.model(xb), yb)
                loss.backward()
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
                
        return self
    
    def _make_scheduler(self, optimizer, total_steps: int):
        """Косинусовый scheduler снижает learning rate; None - без шедулера"""
        if self.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
        if self.scheduler is None:
            return None
        raise ValueError(f"Unknown scheduler '{self.scheduler}' (waiting for cosine or null)")
    
    @torch.no_grad()
    def _raw_output(self, X) -> np.ndarray:
        """Прямой проход сети без градиентов: логиты (классификация) или значения (регрессия)"""
        self.model.eval()
        X_t = torch.as_tensor(np.asarray(X), dtype=torch.float32).to(self.device_)
        return self.model(X_t).cpu().numpy().ravel()   
    
    def predict(self, X) -> np.ndarray:
        out = self._raw_output(X)
        if self.task == "classification":
            return (out > 0).astype(int)    # логит > 0 <=> P(класс=1) > 0.5
        return out * self.y_std + self.y_mean   # обратно в исходную шкалу таргета
    
    def predict_proba(self, X) -> np.ndarray:
        """Возвращает вероятности [P(0), P(1)]"""
        p1 = 1.0 / (1.0 + np.exp(-self._raw_output(X)))
        return np.column_stack([1.0 - p1, p1])

