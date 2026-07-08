"""
Данный модуль предназначен для загрузки данных.
Читаем train/test из csv, отделяем таргет.
"""
import pandas as pd  

def load_data(cfg: dict):
    """
    Загружает данные по путям из конфига.

    Возвращает кортеж (X, y, X_test, test_ids):
        - X         - признаки train (без target и id);
        - y         - целевая переменная train;
        - X_test    - признаки test (без id);
        - test_ids  - идентификаторы test для сабмита;
    """
    train = pd.read_csv(cfg['train_path'])   
    test = pd.read_csv(cfg['test_path'])     

    y = train[cfg['target']]                
    id_col = cfg.get('id_col')               
    test_ids = test[id_col] if id_col else None   

    # Из признаков убираем таргет и id. 
  
    drop = [cfg['target']] + ([id_col] if id_col else [])
    X = train.drop(columns=drop, errors='ignore')      
    X_test = test.drop(columns=drop, errors='ignore') 

    return X, y, X_test, test_ids
