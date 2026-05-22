import sys
import os
sys.path.append(os.getcwd())

from src.loggers import get_logger
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pandas as pd
import numpy as np
import joblib
import yaml
import mlflow
from mlflow.models import infer_signature

def load_config(config_path):
    with open(config_path) as conf_file:
        config = yaml.safe_load(conf_file)
    return config

def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2

def train(config):
    logger = get_logger('TRAIN')
    
    df_train = pd.read_csv(config['data_split']['trainset_path'])
    df_test = pd.read_csv(config['data_split']['testset_path'])
    logger.info(f'Train shape: {df_train.shape}, Test shape: {df_test.shape}')
    
    # Целевая переменная для BMW
    target = 'Revenue_EUR'
    feature_cols = [col for col in df_train.columns if col != target]
    
    X_train = df_train[feature_cols].values
    y_train = df_train[target].values
    X_val = df_test[feature_cols].values
    y_val = df_test[target].values
    
    # Масштабирование целевой переменной
    power_trans = PowerTransformer()
    y_train_scaled = power_trans.fit_transform(y_train.reshape(-1, 1)).ravel()
    y_val_scaled = power_trans.transform(y_val.reshape(-1, 1)).ravel()
    
    mlflow.set_experiment("bmw_dvc_pipeline")
    
    with mlflow.start_run():
        if config['train']['model_type'] == "tree":
            model = RandomForestRegressor(random_state=42, n_jobs=-1)
            param_grid = {
                'n_estimators': config['train']['n_estimators'],
                'max_depth': config['train']['max_depth']
            }
        else:
            from sklearn.linear_model import SGDRegressor
            model = SGDRegressor(random_state=42)
            param_grid = {'alpha': [0.0001, 0.001, 0.01]}
        
        # Масштабирование признаков
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # GridSearch
        clf = GridSearchCV(model, param_grid, cv=config['train']['cv'], n_jobs=4)
        clf.fit(X_train_scaled, y_train_scaled)
        
        best = clf.best_estimator_
        y_pred_scaled = best.predict(X_val_scaled)
        
        # Обратное преобразование
        y_pred = power_trans.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        
        rmse, mae, r2 = eval_metrics(y_val, y_pred)
        
        mlflow.log_params(clf.best_params_)
        mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
        
        # Сохранение модели
        os.makedirs('models', exist_ok=True)
        joblib.dump(best, config['train']['model_path'])
        joblib.dump(power_trans, config['train']['power_path'])
        joblib.dump(scaler, 'models/scaler.joblib')
        
        print("="*50)
        print("TRAINING RESULTS")
        print("="*50)
        print(f"RMSE: {rmse:,.0f} EUR")
        print(f"MAE: {mae:,.0f} EUR")
        print(f"R2: {r2:.4f}")
        print(f"Best params: {clf.best_params_}")
        print("="*50)

if __name__ == "__main__":
    config = load_config("src/config.yaml")
    train(config)



