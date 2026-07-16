def generate_signals(df, pred_index, y_pred):
    df = df.loc[pred_index].copy()
    df["pred_up"] = y_pred
    df["signal"] = df["pred_up"].replace({1: "BUY", 0: "SELL"})
    return df[["close", "pred_up", "signal"]]

