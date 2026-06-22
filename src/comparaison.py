from tuning import tune_random_forest
from tuning_xgb import tune_xgboost
from sklearn.metrics import (mean_absolute_error,mean_squared_error,r2_score)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def evaluate_model(name, model, X_test, y_test):

    y_pred = model.predict(X_test)


    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            y_pred
        )
    )

    r2 = r2_score(
        y_test,
        y_pred
    )
    result = {
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R²": r2
    }
    return result, y_pred

# Get tuned models
rf_model, X_test, y_test, rf_params = tune_random_forest()
xgb_model, _, _, xgb_params = tune_xgboost()

# Compare models
results = []

xgb_result, xgb_pred = evaluate_model("XGBoost Tuned",xgb_model,X_test,y_test)
results.append(xgb_result)
rf_result, rf_pred = evaluate_model("Random Forest Tuned",rf_model,X_test,y_test)
results.append(rf_result)

# Convert to table

comparison = pd.DataFrame(results)
print("\nModel Comparison")
print("----------------")

plt.scatter(y_test,xgb_pred)
plt.xlabel("Real Charges")
plt.ylabel("Predicted Charges")
plt.title("XGBoost Predictions vs Real")
plt.show()

residuals = y_test - xgb_pred
plt.scatter(xgb_pred,residuals)
plt.axhline(0)
plt.xlabel("Predicted Charges")
plt.ylabel("Residuals")
plt.title("XGBoost Residual Plot")
plt.show()