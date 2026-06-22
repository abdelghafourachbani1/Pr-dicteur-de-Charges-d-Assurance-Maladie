from preprocess import preprocess_data
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV

def tune_xgboost():
    X_train, X_test, y_train, y_test = preprocess_data()
    model = XGBRegressor(random_state=42)
    param_grid = {
        "learning_rate": [0.01, 0.1, 0.2],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0]
    }

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_squared_error"
    )
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_
    
    return best_model, X_test, y_test, grid_search.best_params_

# Tuned XGBoost Results
# ---------------------
# MAE : 2506.2665566943215
# RMSE: 4259.445356035886
# R²  : 0.9012665250764307

# Tuned Random Forest Results
# ---------------------------
# MAE : 2542.7921113158563
# RMSE: 4459.437283395475
# R²  : 0.8917772809930794