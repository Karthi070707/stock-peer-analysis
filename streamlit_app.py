import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import altair as alt
import seaborn as sns
import matplotlib.pyplot as plt
from io import StringIO
from datetime import datetime
import os

st.write("RUNNING FROM:", os.path.abspath(__file__))

st.set_page_config(
    page_title="Stock analysis dashboard",
    page_icon=":chart_with_upwards_trend:",
    layout="wide",
)

"""
# :material/query_stats: Stock peer analysis

Easily compare stocks against others peer group.
"""

""  # Add some space.

cols = st.columns([1, 3])
# Will declare right cell later to avoid showing it when no data.

STOCKS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "LT.NS",
    "ITC.NS",
    "BHARTIARTL.NS",
    "HINDUNILVR.NS",
    "KOTAKBANK.NS",
    "AXISBANK.NS",
    "ASIANPAINT.NS",
    "MARUTI.NS",
    "SUNPHARMA.NS",
    "ULTRACEMCO.NS",
    "BAJFINANCE.NS",
    "NTPC.NS",
    "POWERGRID.NS",
    "TITAN.NS",
    "NESTLEIND.NS",
    "HCLTECH.NS",
    "WIPRO.NS",
    "TECHM.NS",
    "ONGC.NS",
    "COALINDIA.NS",
    "TATAMOTORS.NS",
    "TATASTEEL.NS",
    "JSWSTEEL.NS",
    "ADANIENT.NS",
    "ADANIPORTS.NS",
    "BAJAJFINSV.NS",
    "BAJAJ-AUTO.NS",
    "DRREDDY.NS",
    "EICHERMOT.NS",
    "GRASIM.NS",
    "HDFCLIFE.NS",
    "HEROMOTOCO.NS",
    "INDUSINDBK.NS",
    "CIPLA.NS",
    "DIVISLAB.NS",
    "BPCL.NS",
    "BRITANNIA.NS",
    "APOLLOHOSP.NS",
    "SHRIRAMFIN.NS",
    "SBILIFE.NS",
    "TATACONSUM.NS",
    "UPL.NS",
    "VEDL.NS",
    "PIDILITIND.NS"
]

DEFAULT_STOCKS = ["RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "LT.NS"]

def stocks_to_str(stocks):
    return ",".join(stocks)


if "tickers_input" not in st.session_state:
    st.session_state.tickers_input = st.query_params.get(
        "stocks", stocks_to_str(DEFAULT_STOCKS)
    ).split(",")



top_left_cell = cols[0].container(
    border=True, height="stretch", vertical_alignment="center"
)

with top_left_cell:
    # Selectbox for stock tickers
    tickers = st.multiselect(
        "Stock tickers",
        options=sorted(set(STOCKS) | set(st.session_state.tickers_input)),
        default=st.session_state.tickers_input,
        placeholder="Choose stocks to compare. Example: NVDA",
        accept_new_options=True,
    )



# Time horizon selector
horizon_map = {
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
    "5 Years": "5y",
    "10 Years": "10y",
    "20 Years": "20y",
}

with top_left_cell:
    # Buttons for picking time horizon
    # use a simple selectbox if your streamlit version doesn't support `pills`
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
    # Clear the param if input is empty
    st.query_params.pop("stocks", None)

if not tickers:
    top_left_cell.info("Pick some stocks to compare", icon=":material/info:")
    st.stop()


right_cell = cols[1].container(
    border=True, height="stretch", vertical_alignment="center"
)


def _interval_for_period(period_code: str) -> str:
    # Choose interval depending on requested period
    if period_code in ("1mo", "3mo", "6mo"):
        return "1d"
    if period_code in ("1y", "2y", "5y", "10y"):
        return "1wk"
    return "1mo"


def calculate_volatility(series):
    """Calculate annualized volatility from price series."""
    returns = series.pct_change().dropna()
    if len(returns) == 0:
        return np.nan
    return returns.std() * np.sqrt(252) * 100  # Annualized volatility in %


def calculate_performance_metrics(normalized_series):
    """Calculate performance metrics for a normalized price series."""
    valid_data = normalized_series.dropna()
    if len(valid_data) < 2:
        return {}
    
    start_price = valid_data.iloc[0]
    end_price = valid_data.iloc[-1]
    total_return = (end_price - start_price) * 100
    
    min_price = valid_data.min()
    max_price = valid_data.max()
    
    return {
        "total_return": round(total_return, 2),
        "min": round(min_price, 4),
        "max": round(max_price, 4),
        "avg": round(valid_data.mean(), 4),
    }


def calculate_sharpe_ratio(total_return, volatility, risk_free_rate=2.0):
    """Calculate Sharpe Ratio (risk-adjusted return)."""
    if volatility == 0 or np.isnan(volatility):
        return np.nan
    return (total_return - risk_free_rate) / volatility


@st.cache_resource(show_spinner=True)
def load_data(tickers_list, period_code):
    # yfinance multi-ticker history request
    with st.spinner('Fetching stock data...'):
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


try:
    data = load_data(tickers, horizon_map[horizon])
except yf.exceptions.YFRateLimitError:
    st.warning("YFinance is rate-limiting us :(\nTry again later.")
    load_data.clear()  # Remove the bad cache entry.
    st.stop()
except Exception as e:
    st.error(f"Error loading data: {e}")
    st.stop()

empty_columns = data.columns[data.isna().all()].tolist()
if empty_columns:
    st.error(f"Error loading data for the tickers: {', '.join(empty_columns)}.")
    st.stop()



# If a ticker column is entirely NaN, show an error and stop (same behavior as before)
empty_columns = data.columns[data.isna().all()].tolist()
if empty_columns:
    st.error(f"Error loading data for the tickers: {', '.join(empty_columns)}.")
    st.stop()

# --- Robust normalization ---
# Compute per-column (per-ticker) base price = first non-NaN close
bases = data.apply(lambda col: col.dropna().iloc[0] if col.dropna().shape[0] > 0 else np.nan)

# If all bases are NaN -> no usable data
if bases.isna().all():
    st.error("No valid close prices available for the chosen tickers/horizon.")
    st.stop()

# Divide each column by its base value (vectorized)
normalized = data.divide(bases, axis=1)

# Build a mapping of latest valid normalized value -> ticker (skip tickers with no valid values)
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

# Determine best/worst
max_norm_value = max(latest_norm_values.items())
min_norm_value = min(latest_norm_values.items())

bottom_left_cell = cols[0].container(
    border=True, height="stretch", vertical_alignment="center"
)

with bottom_left_cell:
    cols_inner = st.columns(2)

    # Best stock delta
    if not pd.isna(max_norm_value[0]):
        best_delta = f"{round((max_norm_value[0] - 1) * 100)}%"
    else:
        best_delta = "N/A"
    
    best_ticker = max_norm_value[1]
    best_base_price = bases[best_ticker]
    best_volatility = calculate_volatility(data[best_ticker])

    # Worst stock delta
    if not pd.isna(min_norm_value[0]):
        worst_delta = f"{round((min_norm_value[0] - 1) * 100)}%"
    else:
        worst_delta = "N/A"
    
    worst_ticker = min_norm_value[1]
    worst_base_price = bases[worst_ticker]
    worst_volatility = calculate_volatility(data[worst_ticker])

    cols_inner[0].metric(
        "Best stock",
        best_ticker,
        delta=best_delta,
    )
    cols_inner[0].caption(f"Base: ${best_base_price:.2f} | Vol: {best_volatility:.1f}%")
    
    cols_inner[1].metric(
        "Worst stock",
        worst_ticker,
        delta=worst_delta,
    )
    cols_inner[1].caption(f"Base: ${worst_base_price:.2f} | Vol: {worst_volatility:.1f}%")


# Plot normalized prices
with right_cell:
    top_cols = st.columns([4, 1])

    with top_cols[1]:
        view_type = st.selectbox(
            "View",
            ["Normalized", "Original"],
            label_visibility="collapsed"
        )

    # Choose data based on user selection
    plot_data = normalized if view_type == "Normalized" else data

    # Dynamic label for chart
    value_label = (
        "Normalized price"
        if view_type == "Normalized"
        else "Close price"
    )

    # Prepare chart data
    chart_data = (
        plot_data.reset_index()
        .melt(
            id_vars=["Date"],
            var_name="Stock",
            value_name=value_label
        )
    )

    # Plot chart
    st.altair_chart(
        alt.Chart(chart_data)
        .mark_line()
        .encode(
            alt.X("Date:T", title="Date"),
            alt.Y(f"{value_label}:Q").scale(zero=False),
            alt.Color("Stock:N"),
            tooltip=["Date:T", "Stock:N", f"{value_label}:Q"]
        )
        .properties(height=400),
        use_container_width=True,
    )


""  # spacer
""

# Performance Metrics Section
"""
## Performance Summary

Key metrics for each stock over the selected period.
"""


perf_cols = st.columns(3)

# Calculate performance metrics
perf_data = []
for ticker in tickers:
    if ticker not in normalized.columns:
        continue
    metrics = calculate_performance_metrics(normalized[ticker])
    volatility = calculate_volatility(data[ticker])
    base_price = bases[ticker]
    
    perf_data.append({
        "Stock": ticker,
        "Base Price": f"${base_price:.2f}",
        "Return %": f"{metrics.get('total_return', 0):.2f}%",
        "Min": f"{metrics.get('min', 0):.4f}",
        "Max": f"{metrics.get('max', 0):.4f}",
        "Avg": f"{metrics.get('avg', 0):.4f}",
        "Volatility %": f"{volatility:.2f}%"
    })

perf_df = pd.DataFrame(perf_data)

with perf_cols[0]:
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

# Correlation Matrix
with perf_cols[1]:
    st.write("### Stock Correlation Matrix")
    correlation = normalized.corr()
    
    # Create heatmap using matplotlib
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, ax=ax, cbar_kws={"shrink": 0.8})
    plt.title("Correlation between Stocks")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()

# CSV Export
with perf_cols[2]:
    st.write("### Export Data")
    
    # Create CSV string for normalized prices
    csv_buffer = StringIO()
    normalized.to_csv(csv_buffer)
    csv_string = csv_buffer.getvalue()
    
    st.download_button(
        label="📥 Download Normalized Prices (CSV)",
        data=csv_string,
        file_name=f"stock_comparison_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )
    
    # Create CSV string for performance metrics
    metrics_csv = perf_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Metrics (CSV)",
        data=metrics_csv,
        file_name=f"stock_metrics_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )


"""
## Stock Recommendations

Based on risk-adjusted returns (Sharpe Ratio) - higher is better for balanced growth.
"""
sharpe_data = []
for ticker in tickers:
    if ticker not in normalized.columns:
        continue
    metrics = calculate_performance_metrics(normalized[ticker])
    volatility = calculate_volatility(data[ticker])
    total_return = metrics.get('total_return', 0)
    sharpe = calculate_sharpe_ratio(total_return, volatility)
    
    sharpe_data.append({
        "Stock": ticker,
        "Return %": total_return,
        "Volatility %": volatility,
        "Sharpe Ratio": sharpe if not np.isnan(sharpe) else 0,
        "Risk Level": "Low" if volatility < 15 else "Medium" if volatility < 30 else "High"
    })

# Sort by Sharpe Ratio
sharpe_df = pd.DataFrame(sharpe_data).sort_values("Sharpe Ratio", ascending=False)

if not sharpe_df.empty:
    rec_cols = st.columns([1, 1, 1])
    
    # Top Picks (Highest Sharpe Ratio)
    with rec_cols[0]:
        st.write("### 🟢 Top Picks")
        top_picks = sharpe_df.head(3)
        for idx, row in top_picks.iterrows():
            color = "🟢" if row["Sharpe Ratio"] > 0.5 else "🟡"
            st.write(f"{color} **{row['Stock']}**")
            st.caption(f"Return: {row['Return %']:.1f}% | Sharpe: {row['Sharpe Ratio']:.2f}")
    
    # Moderate Risk (Medium Sharpe)
    with rec_cols[1]:
        st.write("### 🟡 Moderate")
        moderate = sharpe_df.iloc[3:6] if len(sharpe_df) > 3 else sharpe_df.iloc[3:]
        if not moderate.empty:
            for idx, row in moderate.iterrows():
                st.write(f"🟡 **{row['Stock']}**")
                st.caption(f"Return: {row['Return %']:.1f}% | Sharpe: {row['Sharpe Ratio']:.2f}")
        else:
            st.write("*None*")
    
    # High Risk / Low Sharpe
    with rec_cols[2]:
        st.write("### 🔴 Lower Score")
        lower = sharpe_df.tail(3)
        for idx, row in lower.iterrows():
            color = "🔴" if row["Sharpe Ratio"] < 0 else "🟠"
            st.write(f"{color} **{row['Stock']}**")
            st.caption(f"Return: {row['Return %']:.1f}% | Sharpe: {row['Sharpe Ratio']:.2f}")
    
    # Full ranking table
    st.write("### Full Rankings")
    display_df = sharpe_df.copy()
    display_df["Return %"] = display_df["Return %"].apply(lambda x: f"{x:.2f}%")
    display_df["Volatility %"] = display_df["Volatility %"].apply(lambda x: f"{x:.2f}%")
    display_df["Sharpe Ratio"] = display_df["Sharpe Ratio"].apply(lambda x: f"{x:.2f}")
    st.dataframe(display_df[["Stock", "Return %", "Volatility %", "Sharpe Ratio", "Risk Level"]], 
                 use_container_width=True, hide_index=True)



# Plot individual stock vs peer average
"""
## Individual stocks vs peer average

For the analysis below, the "peer average" when analyzing stock X always
excludes X itself.
"""

if len(tickers) <= 1:
    st.warning("Pick 2 or more tickers to compare them")
    st.stop()

NUM_COLS = 4
cols = st.columns(NUM_COLS)

for i, ticker in enumerate(tickers):
    if ticker not in normalized.columns:
        continue

    # Calculate peer average (excluding current stock)
    peers = normalized.drop(columns=[ticker], errors="ignore")
    peer_avg = peers.mean(axis=1, skipna=True)

    # Create DataFrame with peer average.
    plot_data = pd.DataFrame(
        {
            "Date": normalized.index,
            ticker: normalized[ticker],
            "Peer average": peer_avg,
        }
    ).melt(id_vars=["Date"], var_name="Series", value_name="Price")

    chart = (
        alt.Chart(plot_data)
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

    cell = cols[(i * 2) % NUM_COLS].container(border=True)
    cell.write("")
    cell.altair_chart(chart, use_container_width=True)

    # Create Delta chart
    plot_data = pd.DataFrame(
        {
            "Date": normalized.index,
            "Delta": normalized[ticker] - peer_avg,
        }
    )

    chart = (
        alt.Chart(plot_data)
        .mark_area()
        .encode(
            alt.X("Date:T"),
            alt.Y("Delta:Q").scale(zero=False),
        )
        .properties(title=f"{ticker} minus peer average", height=300)
    )

    cell = cols[(i * 2 + 1) % NUM_COLS].container(border=True)
    cell.write("")
    cell.altair_chart(chart, use_container_width=True)

""  # spacer
""


"""
## Raw data
"""
with st.expander("Raw close prices (Close)"):
    st.dataframe(data.fillna("-"))
