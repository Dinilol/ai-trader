import sys
import os

# Add parent directory to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import altair as alt

from data_loader import get_price_data
from features import add_indicators
from walk_forward import walk_forward_validation
from signals import generate_signals
from backtest import backtest_signals
from feature_importance import get_feature_importance

st.title("AI Trader Dashboard")

# Load data
# Parameters
params = {
    'n_estimators': 400,
    'max_depth': 6,
    'learning_rate': 0.03,
    'subsample': 0.8,
    'colsample_bytree': 0.8
}

# Select tickers
tickers = st.multiselect(
    "Select tickers",
    ["HUB.AX", "NDQ.AX", "MQG.AX", "IVV.AX", "SPY"],
    default=["SPY"]
)


results = []

# Loop through each ticker
for ticker in tickers:
    df = get_price_data(ticker)
    df2 = add_indicators(df)

    # CLEAN DATA
    df2 = df2.replace([float('inf'), float('-inf')], pd.NA)
    df2 = df2.dropna()
    df2 = df2[(df2 < 1e10).all(axis=1)]   # removes huge values

    # FIX: FORCE ALL FEATURES TO NUMERIC
    df2 = df2.apply(pd.to_numeric, errors='coerce')
    df2 = df2.dropna()

    # SAFETY CHECK
    if df2.empty or len(df2) < 300:
        st.warning(f"{ticker}: Not enough clean data after cleaning.")
        continue

    # RUN WALK-FORWARD
    idxs, preds = walk_forward_validation(df2, params)

    # GENERATE SIGNALS
    sig_df = generate_signals(df2, idxs, preds)

    # BACKTEST
    final_value = backtest_signals(sig_df)

    # SAVE RESULTS
    results.append({"Ticker": ticker, "Final Value": final_value})

    # CHART
    st.markdown(f"### {ticker}")
    chart = alt.Chart(sig_df.reset_index()).mark_line().encode(
        x="Date:T",
        y="close:Q"
    )
    st.altair_chart(chart, use_container_width=True)

