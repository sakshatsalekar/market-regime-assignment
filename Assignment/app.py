import streamlit as st
import pandas as pd
import plotly.express as px

# Page Config
st.set_page_config(
    page_title="Market Regime Dashboard",
    layout="wide"
)

# Load Processed Data
df = pd.read_csv("Processed_Data.csv")

# Dashboard Title
st.title("📈 Market Regime Dashboard")

# Values from your HMM output
current_state = 1
prob_1d = 40.69
prob_1w = 48.53

# Sidebar
st.sidebar.header("Controls")

index_choice = st.sidebar.selectbox(
    "Select Index",
    ["Nifty_50", "Nifty_Smallcap_250"]
)

horizon = st.sidebar.selectbox(
    "Prediction Horizon",
    ["1 Day", "1 Week"]
)

# Metrics Row
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Current Market State",
        current_state
    )

with col2:
    st.metric(
        "1 Day Probability",
        f"{prob_1d:.2f}%"
    )

with col3:
    st.metric(
        "1 Week Probability",
        f"{prob_1w:.2f}%"
    )

# Selected Probability
st.subheader("Selected Horizon Probability")

if horizon == "1 Day":
    st.success(
        f"Probability of Positive Return in Next Day: {prob_1d:.2f}%"
    )
else:
    st.success(
        f"Probability of Positive Return in Next Week: {prob_1w:.2f}%"
    )

# Price Chart
st.subheader(f"{index_choice} Price Chart")

fig_price = px.line(
    df,
    x="Date",
    y=index_choice,
    title=f"{index_choice} Price Movement"
)

st.plotly_chart(
    fig_price,
    use_container_width=True
)

# RSI Chart
if "RSI" in df.columns:

    st.subheader("RSI Indicator")

    fig_rsi = px.line(
        df,
        x="Date",
        y="RSI",
        title="Relative Strength Index (RSI)"
    )

    st.plotly_chart(
        fig_rsi,
        use_container_width=True
    )

# SMA Chart
if "SMA50" in df.columns and "SMA200" in df.columns:

    st.subheader("SMA50 vs SMA200")

    fig_sma = px.line(
        df,
        x="Date",
        y=["SMA50", "SMA200"],
        title="Moving Average Comparison"
    )

    st.plotly_chart(
        fig_sma,
        use_container_width=True
    )

# EMA Chart
if "EMA50" in df.columns and "EMA200" in df.columns:

    st.subheader("EMA50 vs EMA200")

    fig_ema = px.line(
        df,
        x="Date",
        y=["EMA50", "EMA200"],
        title="Exponential Moving Average Comparison"
    )

    st.plotly_chart(
        fig_ema,
        use_container_width=True
    )

# Latest Data
st.subheader("Latest Data")

st.dataframe(
    df.tail(10),
    use_container_width=True
)