import sys
import os
sys.path.append(os.getcwd())

from src.loggers import get_logger
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np
import joblib
import yaml
import json

def load_config(config_path):
    with open(config_path) as conf_file:
        config = yaml.safe_load(conf_file)
    return config

def test_model(config):
    logger = get_logger('TEST')
    
    # Загрузка тестовых данных
    df_test = pd.read_csv(config['test']['testset_path'])
    
    target = 'Revenue_EUR'
    feature_cols = [col for col in df_test.columns if col != target]
    
    X_test = df_test[feature_cols].values
    y_test = df_test[target].values
    
    # Загрузка модели и трансформеров
    model = joblib.load(config['test']['model_path'])
    power_trans = joblib.load(config['test']['power_path'])
    scaler = joblib.load('models/scaler.joblib')
    
    # Масштабирование
    X_test_scaled = scaler.transform(X_test)
    
    # Предсказание
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = power_trans.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    
    # Метрики
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # Сохранение метрик
    metrics = {
        'rmse': float(rmse),
        'mae': float(mae),
        'r2': float(r2)
    }
    
    os.makedirs('dvclive', exist_ok=True)
    with open('dvclive/metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print("="*50)
    print("TEST RESULTS")
    print("="*50)
    print(f"RMSE: {rmse:,.0f} EUR")
    print(f"MAE: {mae:,.0f} EUR")
    print(f"R2: {r2:.4f}")
    print("="*50)

if __name__ == "__main__":
    config = load_config("src/config.yaml")
    test_model(config)



