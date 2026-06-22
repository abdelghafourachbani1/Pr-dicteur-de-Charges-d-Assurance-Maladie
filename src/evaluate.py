from train import train_and_predict
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error,r2_score
import numpy as np
import pandas as pd

def evaluate_model(y_test, y_pred):
    mae = mean_absolute_error(y_test,y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    return mae,rmse,r2

results = []
def save_results(name, mae, rmse, r2):
    result = {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    results.append(result)

def show_results():
    df = pd.DataFrame(results)
    print(df)

if __name__ == "__main__":
    models = [
        ("Linear Regression", LinearRegression()),
        ("Random Forest", RandomForestRegressor()),
        ("XGBoost", XGBRegressor()),
        ("SVR", SVR())
    ]

    for name, model in models:
        y_test, y_pred = train_and_predict(model)
        mae, rmse, r2 = evaluate_model(y_test,y_pred)
        save_results(name,mae,rmse,r2)

    show_results()

    