import yfinance as yf
import pandas as pd

def get_price_data(ticker, period="5y", interval="1d"):
    data = yf.download(ticker, period=period, interval=interval)

    # Flatten multi-index columns using FIRST level
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [col[0].lower() for col in data.columns]
    else:
        data.columns = [col.lower() for col in data.columns]

    # Fix adj close
    if "adj close" in data.columns:
        data = data.rename(columns={"adj close": "adj_close"})

    # Ensure datetime index
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()
    data = data[~data.index.duplicated(keep='first')]

    # Drop rows with NaN
    data = data.dropna(subset=["open", "high", "low", "close", "volume"])

    # ⭐ REORDER COLUMNS — THIS FIXES THE EMPTY INDICATOR ISSUE
    data = data[["open", "high", "low", "close", "volume"]]

    return data

