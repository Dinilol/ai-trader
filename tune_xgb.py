import xgboost as xgb
from sklearn.model_selection import GridSearchCV

def tune_xgb(X, y):
    model = xgb.XGBClassifier(
        eval_metric="logloss",
        random_state=42
    )

    param_grid = {
        "n_estimators": [200, 300, 400],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1
    )

    grid.fit(X, y)
    return grid.best_params_

