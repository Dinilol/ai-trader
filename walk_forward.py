import pandas as pd
from model_xgb import train_xgb_model

def walk_forward_validation(df, params, train_size=0.7, step=50):
    df = df.copy()

    X = df.drop(columns=["target"])
    y = df["target"]

    n = len(df)
    train_end = int(n * train_size)

    preds = []
    idxs = []

    while train_end + step < n:
        X_train = X.iloc[:train_end]
        y_train = y.iloc[:train_end]

        X_test = X.iloc[train_end:train_end+step]

        model = train_xgb_model(
            pd.concat([X_train, y_train], axis=1),
            params
        )

        y_pred = model.predict(X_test)

        preds.extend(y_pred)
        idxs.extend(X_test.index)

        train_end += step

    return idxs, preds

