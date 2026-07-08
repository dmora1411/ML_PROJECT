"""Feature engineering (создаем новые фичи). Функция add_features применяется одинаково к train и test"""
import pandas as pd  

def add_features(X: pd.DataFrame, recipe: str) -> pd.DataFrame:
    """
    Возвращает X с добавленными фичами по рецепту.
    """
    if recipe == "none":       # ничего не добавляем, возвращаем как есть
        return X
    if recipe == "titanic":    # набор фич для Титаника
        return _titanic(X)
    if recipe == "house":      # набор фич для House Prices
        return _house(X)

    raise ValueError(f"Unknown feature recipe '{recipe}' (none/titanic/house)")

# Маппинг обращений для Titanic: синонимы сводим к основному титулу; все, чего нет в карте, станет 'Rare'.
_title_map = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
}

def _titanic(X: pd.DataFrame) -> pd.DataFrame:
    """Добавляет фичи для titanic."""
    X = X.copy()  
    # Достаем титул из имени: берем текст между запятой и точкой ("Braund, Mr. Owen" -> "Mr").
    title = X["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    X["Title"] = title.map(_title_map).fillna("Rare")   # известные -> из карты, остальные -> 'Rare'

    X["FamilySize"] = X["SibSp"] + X["Parch"] + 1        # размер семьи на борту (родня + сам пассажир)
    X["IsAlone"] = (X["FamilySize"] == 1).astype(int)    # 1, если пассажир один, иначе 0
    X["Deck"] = X["Cabin"].str[0].fillna("U")            # палуба = первый символ каюты ('U', если неизвестна)

    # Сырые текстовые колонки в модель не идут -> удаляем.
    return X.drop(columns=["Name", "Ticket", "Cabin"])

def _house(X: pd.DataFrame) -> pd.DataFrame:
    """Признаки для House Prices."""
    X = X.copy()  
    # Суммарная площадь: подвал + первый этаж + второй этаж (пропуск подвала считаем за 0).
    X["TotalSF"] = X["TotalBsmtSF"].fillna(0) + X["1stFlrSF"] + X["2ndFlrSF"]
    # Всего санузлов: полный = 1, половинный = 0.5 (наземные + подвальные, пропуски подвала -> 0).
    X["TotalBath"] = (
        X["FullBath"] + 0.5 * X["HalfBath"]
        + X["BsmtFullBath"].fillna(0) + 0.5 * X["BsmtHalfBath"].fillna(0)
    )
    X["HouseAge"] = X["YrSold"] - X["YearBuilt"]         # возраст дома на момент продажи
    X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]      # лет с последнего ремонта/реконструкции
    X["HasGarage"] = (X["GarageArea"].fillna(0) > 0).astype(int)   # есть ли гараж (площадь > 0)
    X["HasPool"] = (X["PoolArea"] > 0).astype(int)                 # есть ли бассейн
    X["HasFireplace"] = (X["Fireplaces"] > 0).astype(int)          # есть ли камин
    return X
