from preprocess import preprocess_data
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

def tune_random_forest():
    X_train, X_test, y_train, y_test = preprocess_data()
    model = RandomForestRegressor(random_state=42)
    param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10]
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