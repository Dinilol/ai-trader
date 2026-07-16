import xgboost as xgb

def train_xgb_model(df, params):
    df = df.copy()

    X = df.drop(columns=["target"])
    y = df["target"]

    model = xgb.XGBClassifier(
        **params,
        eval_metric="logloss",
        random_state=42,
        tree_method="hist"
    )

    model.fit(X, y)
    return model

