def backtest_signals(df_signals, initial_capital=10000):
    df = df_signals.copy()
    position = 0
    cash = initial_capital

    for i in range(1, len(df)):
        today = df.iloc[i]

        if today["signal"] == "BUY" and position == 0:
            position = cash / today["close"]
            cash = 0

        elif today["signal"] == "SELL" and position > 0:
            cash = position * today["close"]
            position = 0

    final_value = cash if cash > 0 else position * df.iloc[-1]["close"]
    return final_value

