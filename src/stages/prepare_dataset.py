import sys
import os
sys.path.append(os.getcwd())

from src.loggers import get_logger
from sklearn.preprocessing import OrdinalEncoder
import pandas as pd
import yaml

def load_config(config_path):
    with open(config_path) as conf_file:
        config = yaml.safe_load(conf_file)
    return config

def clear_data(path2data):
    """Очистка данных BMW"""
    df = pd.read_csv(path2data)
    
    # Категориальные колонки
    cat_columns = ['Region', 'Model']
    
    # Очистка от аномалий
    df = df[df['Revenue_EUR'] > 0]
    df = df[df['Units_Sold'] > 0]
    df = df[df['Avg_Price_EUR'] >= 10000]
    df = df[df['Avg_Price_EUR'] <= 200000]
    df = df[(df['BEV_Share'] >= 0) & (df['BEV_Share'] <= 1)]
    df = df[(df['Premium_Share'] >= 0) & (df['Premium_Share'] <= 100)]
    df = df[(df['Year'] >= 2018) & (df['Year'] <= 2025)]
    
    df = df.reset_index(drop=True)
    
    # Кодирование категориальных признаков
    ordinal = OrdinalEncoder()
    df[cat_columns] = ordinal.fit_transform(df[cat_columns])
    
    print(f"Cleaned data shape: {df.shape}")
    return df

def featurize(dframe, config):
    """Генерация новых признаков"""
    logger = get_logger('FEATURIZE')
    logger.info('Create features')
    
    # Новые признаки для BMW датасета
    dframe['Revenue_per_Unit'] = dframe['Revenue_EUR'] / dframe['Units_Sold']
    dframe['Quarter'] = dframe['Month'].apply(lambda x: (x-1)//3 + 1)
    dframe['Price_Premium_Interaction'] = dframe['Avg_Price_EUR'] * dframe['Premium_Share']
    
    features_path = config['featurize']['features_path']
    dframe.to_csv(features_path, index=False)
    logger.info(f'Features saved to {features_path}')
    print(f"Features shape: {dframe.shape}")
    print(f"New columns: {dframe.columns.tolist()}")

if __name__ == "__main__":
    config = load_config("src/config.yaml")
    df_clean = clear_data(config['data_load']['dataset_csv'])
    featurize(df_clean, config)



