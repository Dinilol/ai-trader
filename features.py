import pandas as pd

def add_indicators(df):
    df = df.copy()

    # Simple Moving Averages
    df["sma_10"] = df["close"].rolling(10).mean()
    df["sma_20"] = df["close"].rolling(20).mean()

    # Exponential Moving Averages
    df["ema_10"] = df["close"].ewm(span=10, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=20, adjust=False).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Returns + Target
    df["returns"] = df["close"].pct_change()
    df["target"] = (df["returns"].shift(-1) > 0).astype(int)

    # Lagged features
    df["lag_close_1"] = df["close"].shift(1)
    df["lag_close_2"] = df["close"].shift(2)
    df["lag_close_3"] = df["close"].shift(3)

    df["lag_returns_1"] = df["returns"].shift(1)
    df["lag_returns_2"] = df["returns"].shift(2)
    df["lag_returns_3"] = df["returns"].shift(3)


    # Volatility features
    df["volatility_5"] = df["returns"].rolling(5).std()
    df["volatility_10"] = df["returns"].rolling(10).std()
    df["volatility_20"] = df["returns"].rolling(20).std()

    # Volume features
    df["volume_change"] = df["volume"].pct_change()
    df["volume_sma_10"] = df["volume"].rolling(10).mean()
    df["volume_sma_20"] = df["volume"].rolling(20).mean()

    # Momentum features
    df["momentum_3"] = df["close"].pct_change(3)
    df["momentum_5"] = df["close"].pct_change(5)
    df["momentum_10"] = df["close"].pct_change(10)
    df["momentum_20"] = df["close"].pct_change(20)

    # Trend strength (rolling slope)
    import numpy as np
    df["trend_slope_5"] = df["close"].rolling(5).apply(lambda x: (x[-1] - x[0]) / 5 if len(x) == 5 else np.nan, raw=True)
    df["trend_slope_10"] = df["close"].rolling(10).apply(lambda x: (x[-1] - x[0]) / 10 if len(x) == 10 else np.nan, raw=True)
    df["trend_slope_20"] = df["close"].rolling(20).apply(lambda x: (x[-1] - x[0]) / 20 if len(x) == 20 else np.nan, raw=True)


    # Mean reversion features
    df["zscore_10"] = (df["close"] - df["close"].rolling(10).mean()) / df["close"].rolling(10).std()
    df["zscore_20"] = (df["close"] - df["close"].rolling(20).mean()) / df["close"].rolling(20).std()

    # Volume shocks
    df["volume_zscore_10"] = (df["volume"] - df["volume"].rolling(10).mean()) / df["volume"].rolling(10).std()
    df["volume_zscore_20"] = (df["volume"] - df["volume"].rolling(20).mean()) / df["volume"].rolling(20).std()


    # Volume SMA 20
    df["volume_sma_20"] = df["volume"].rolling(20).mean()

    # Momentum features
    df["momentum_3"] = df["close"].pct_change(3)
    df["momentum_5"] = df["close"].pct_change(5)
    df["momentum_10"] = df["close"].pct_change(10)
    df["momentum_20"] = df["close"].pct_change(20)

    # Trend strength (rolling slope)
    import numpy as np
    df["trend_slope_5"] = df["close"].rolling(5).apply(
        lambda x: (x[-1] - x[0]) / 5 if len(x) == 5 else np.nan,
        raw=True
    )
    df["trend_slope_10"] = df["close"].rolling(10).apply(
        lambda x: (x[-1] - x[0]) / 10 if len(x) == 10 else np.nan,
        raw=True
    )
    df["trend_slope_20"] = df["close"].rolling(20).apply(
        lambda x: (x[-1] - x[0]) / 20 if len(x) == 20 else np.nan,
        raw=True
    )

    # Mean reversion features (z-score)
    df["zscore_10"] = (df["close"] - df["close"].rolling(10).mean()) / df["close"].rolling(10).std()
    df["zscore_20"] = (df["close"] - df["close"].rolling(20).mean()) / df["close"].rolling(20).std()

    # Volume shocks (z-score)
    df["volume_zscore_10"] = (df["volume"] - df["volume"].rolling(10).mean()) / df["volume"].rolling(10).std()
    df["volume_zscore_20"] = (df["volume"] - df["volume"].rolling(20).mean()) / df["volume"].rolling(20).std()


    # Regime detection
    df["trend_regime"] = (df["trend_slope_20"] > 0).astype(int)
    df["volatility_regime"] = (df["volatility_20"] > df["volatility_20"].rolling(50).mean()).astype(int)
    df["sideways_regime"] = ((df["trend_slope_20"].abs() < 0.1) & (df["volatility_20"] < df["volatility_20"].rolling(50).mean())).astype(int)



    return df.dropna()

