import pandas as pd
import xgboost as xgb

def get_feature_importance(df, params):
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

    importance = model.get_booster().get_score(importance_type="gain")
    importance_df = pd.DataFrame(
        list(importance.items()),
        columns=["feature", "importance"]
    ).sort_values("importance", ascending=False)

    return importance_df

