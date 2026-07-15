# -*- coding: utf-8 -*-
# Copyright 2024-2025 Streamlit Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# ...

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import altair as alt

# --- CONFIGURATION & UTILITY FUNCTIONS ---

STOCKS = [
    "AAPL", "ABBV", "ACN", "ADBE", "ADP", "AMD", "AMGN", "AMT", "AMZN", "APD",
    "AVGO", "AXP", "BA", "BK", "BKNG", "BMY", "BRK.B", "BSX", "C", "CAT", "CI",
    "CL", "CMCSA", "COST", "CRM", "CSCO", "CVX", "DE", "DHR", "DIS", "DUK",
    "ELV", "EOG", "EQR", "FDX", "GD", "GE", "GILD", "GOOG", "GOOGL", "HD",
    "HON", "HUM", "IBM", "ICE", "INTC", "ISRG", "JNJ", "JPM", "KO", "LIN",
    "LLY", "LMT", "LOW", "MA", "MCD", "MDLZ", "META", "MMC", "MO", "MRK",
    "MSFT", "NEE", "NFLX", "NKE", "NOW", "NVDA", "ORCL", "PEP", "PFE", "PG",
    "PLD", "PM", "PSA", "REGN", "RTX", "SBUX", "SCHW", "SLB", "SO", "SPGI",
    "T", "TJX", "TMO", "TSLA", "TXN", "UNH", "UNP", "UPS", "V", "VZ", "WFC",
    "WM", "WMT", "XOM",
]

DEFAULT_STOCKS = ["AAPL", "MSFT", "GOOGL", "NVDA", "AMZN", "TSLA", "META"]

horizon_map = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "5 Years": "5y",
    "10 Years": "10y",
    "20 Years": "20y",
}

def stocks_to_str(stocks):
    return ",".join(stocks)

def _interval_for_period(period_code: str) -> str:
    # Choose interval depending on requested period
    if period_code in ("1mo", "3mo", "6mo"):
        return "1d"
    if period_code in ("1y", "2y", "5y", "10y"):
        return "1wk"
    return "1mo"

@st.cache_resource(show_spinner=False)
def load_data(tickers_list, period_code):
    # yfinance multi-ticker history request
    interval = _interval_for_period(period_code)
    tickers_obj = yf.Tickers(tickers_list)
    # Request close prices only
    data = tickers_obj.history(period=period_code, interval=interval, auto_adjust=False, actions=False)
    
    if data is None:
        raise RuntimeError("YFinance returned no data.")
    
    # For single-ticker yfinance may return single-level columns; normalize to DataFrame of Close
    # If multi-index present:
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.levels[0] or "Close" in data.columns.get_level_values(0):
            # data["Close"] works for the multiindex case
            close = data["Close"]
        else:
            # try to find a level named "Close"
            close = data.xs("Close", level=1, axis=1, drop_level=False) if "Close" in data.columns.names else data
    else:
        # single level (likely single ticker), ensure it's a DataFrame
        close = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    return close


# --- MAIN APPLICATION FUNCTION ---

def main():
    """
    Runs the main Streamlit application logic for Stock Peer Analysis.
    """
    st.set_page_config(
        page_title="Stock analysis dashboard",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
    )

    st.markdown("""
        # :material/query_stats: Stock peer analysis
        
        Easily compare stocks against others peer group.
    """)

    # --- 1. SETUP SIDEBAR FOR INPUTS ---
    
    # Initialize session state for tickers
    if "tickers_input" not in st.session_state:
        st.session_state.tickers_input = st.query_params.get(
            "stocks", stocks_to_str(DEFAULT_STOCKS)
        ).split(",")

    with st.sidebar:
        st.markdown("## 🔍 Select Tickers & Time")
        
        # Selectbox for stock tickers
        tickers = st.multiselect(
            "Stock tickers",
            options=sorted(set(STOCKS) | set(st.session_state.tickers_input)),
            default=st.session_state.tickers_input,
            placeholder="Choose stocks to compare. Example: NVDA",
            accept_new_options=True,
        )
        
        # Buttons for picking time horizon
        try:
            horizon = st.pills(
                "Time horizon",
                options=list(horizon_map.keys()),
                default="6 Months",
            )
        except Exception:
            # fallback
            horizon = st.selectbox(
                "Time horizon",
                options=list(horizon_map.keys()),
                index=list(horizon_map.keys()).index("6 Months"),
            )
        
        tickers = [t.upper() for t in tickers]

        # Update query param when text input changes
        if tickers:
            st.query_params["stocks"] = stocks_to_str(tickers)
        else:
            st.query_params.pop("stocks", None)

        # Inform user if no tickers are selected
        if not tickers:
            st.info("Please pick one or more stocks to analyze.")
            st.stop()


    # --- 2. DATA LOADING AND NORMALIZATION ---
    
    # Load the data
    try:
        data = load_data(tickers, horizon_map[horizon])
    except yf.exceptions.YFRateLimitError:
        st.warning("YFinance is rate-limiting us :(\nTry again later.")
        load_data.clear()
        st.stop()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.stop()

    # Data integrity check
    empty_columns = data.columns[data.isna().all()].tolist()
    if empty_columns:
        st.error(f"Error loading data for the tickers: {', '.join(empty_columns)}.")
        st.stop()

    # Robust normalization logic
    bases = data.apply(lambda col: col.dropna().iloc[0] if col.dropna().shape[0] > 0 else np.nan)
    if bases.isna().all():
        st.error("No valid close prices available for the chosen tickers/horizon.")
        st.stop()
    normalized = data.divide(bases, axis=1)

    # Calculate max/min for metric display
    latest_norm_values = {}
    for ticker in tickers:
        if ticker not in normalized.columns:
            continue
        series_valid = normalized[ticker].dropna()
        if not series_valid.empty:
            latest_norm_values[series_valid.iat[-1]] = ticker
    
    if not latest_norm_values:
        st.error("No valid latest values found after normalization.")
        st.stop()

    max_norm_value = max(latest_norm_values.items())
    min_norm_value = min(latest_norm_values.items())

    # New layout: Metrics and Main Chart in two main columns
    main_cols = st.columns([1, 3])

    # --- 3. METRICS AND MAIN CHART DISPLAY ---
    
    with main_cols[0]:
        st.markdown("## Performance Metrics")
        
        # Best stock delta
        best_delta = f"{round((max_norm_value[0] - 1) * 100)}%" if not pd.isna(max_norm_value[0]) else "N/A"
        # Worst stock delta
        worst_delta = f"{round((min_norm_value[0] - 1) * 100)}%" if not pd.isna(min_norm_value[0]) else "N/A"

        cols_inner = st.columns(2)
        cols_inner[0].metric("Best stock", max_norm_value[1], delta=best_delta)
        cols_inner[1].metric("Worst stock", min_norm_value[1], delta=worst_delta)

    # Plot normalized prices
    with main_cols[1]:
        st.markdown("## Normalized Price Comparison")
        chart_data = (
            normalized.reset_index()
            .melt(id_vars=["Date"], var_name="Stock", value_name="Normalized price")
        )
        st.altair_chart(
            alt.Chart(chart_data)
            .mark_line()
            .encode(
                alt.X("Date:T"),
                alt.Y("Normalized price:Q").scale(zero=False),
                alt.Color("Stock:N"),
            )
            .properties(height=400),
            use_container_width=True,
        )

    # --- 4. INDIVIDUAL STOCK VS PEER AVERAGE CHARTS (Corrected Logic) ---
    
    st.divider()

    st.markdown("""
        ## Individual stocks vs peer average

        For the analysis below, the "peer average" when analyzing stock X always
        excludes X itself.
    """)

    if len(tickers) <= 1:
        st.warning("Pick 2 or more tickers to compare them")
        return

    NUM_COLS = 4
    cols_peer = st.columns(NUM_COLS)

    for i, ticker in enumerate(tickers):
        if ticker not in normalized.columns:
            continue

        # Calculate peer average (excluding current stock)
        peers = normalized.drop(columns=[ticker], errors="ignore")
        peer_avg = peers.mean(axis=1, skipna=True)

        # 1. Create DataFrame for comparison (Stock vs Peer Average)
        plot_data_comp = pd.DataFrame(
            {
                "Date": normalized.index,
                ticker: normalized[ticker],
                "Peer average": peer_avg,
            }
        ).melt(id_vars=["Date"], var_name="Series", value_name="Price")

        chart_comp = (
            alt.Chart(plot_data_comp)
            .mark_line()
            .encode(
                alt.X("Date:T"),
                alt.Y("Price:Q").scale(zero=False),
                alt.Color(
                    "Series:N",
                    scale=alt.Scale(domain=[ticker, "Peer average"], range=["red", "gray"]),
                    legend=alt.Legend(orient="bottom"),
                ),
                alt.Tooltip(["Date", "Series", "Price"]),
            )
            .properties(title=f"{ticker} vs peer average", height=300)
        )
        
        # 2. Create DataFrame for Delta chart (Stock Minus Peer Average)
        plot_data_delta = pd.DataFrame(
            {
                "Date": normalized.index,
                "Delta": normalized[ticker] - peer_avg,
            }
        )

        chart_delta = (
            alt.Chart(plot_data_delta)
            .mark_area()
            .encode(
                alt.X("Date:T"),
                alt.Y("Delta:Q").scale(zero=False),
            )
            .properties(title=f"{ticker} minus peer average", height=300)
        )

        # 3. Display Charts in the designated columns
        cell_comp = cols_peer[(i * 2) % NUM_COLS].container(border=True)
        cell_delta = cols_peer[(i * 2 + 1) % NUM_COLS].container(border=True)
        
        cell_comp.write("")
        cell_comp.altair_chart(chart_comp, use_container_width=True)

        cell_delta.write("")
        cell_delta.altair_chart(chart_delta, use_container_width=True)


    # --- 5. RAW DATA EXPANDER ---
    
    st.divider()
    st.markdown("## Raw data")
    with st.expander("Raw close prices (Close)"):
        st.dataframe(data.fillna("-"))


# --- ENTRY POINT ---

if __name__ == "__main__":
    main()
