from hmmlearn.hmm import GaussianHMM

import pandas as pd

df = pd.read_csv("Assignment Data.csv")

# 1 Week Return
df["1W_Return"] = df["Nifty_50"].pct_change(5)

# 1 Month Return
df["1M_Return"] = df["Nifty_50"].pct_change(21)

# 1 Year Return
df["1Y_Return"] = df["Nifty_50"].pct_change(252)

# SMA
df["SMA50"] = df["Nifty_50"].rolling(50).mean()
df["SMA200"] = df["Nifty_50"].rolling(200).mean()

# EMA
df["EMA50"] = df["Nifty_50"].ewm(span=50, adjust=False).mean()
df["EMA200"] = df["Nifty_50"].ewm(span=200, adjust=False).mean()

print(df.head())

# RSI

delta = df["Nifty_50"].diff()

gain = delta.where(delta > 0, 0)

loss = -delta.where(delta < 0, 0)

avg_gain = gain.rolling(14).mean()

avg_loss = loss.rolling(14).mean()

rs = avg_gain / avg_loss

df["RSI"] = 100 - (100 / (1 + rs))

# Daily Returns

df["Nifty50_Return"] = df["Nifty_50"].pct_change()

df["Smallcap_Return"] = df["Nifty_Smallcap_250"].pct_change()

# Ratio Column

ratio = df["Nifty_50_Nifty_Smallcap_250_ratio"]

# Allocation Logic

df["Nifty_Allocation"] = 0.50

df.loc[ratio > 1.8, "Nifty_Allocation"] = 1.0

df.loc[
    (ratio > 1.6) &
    (ratio <= 1.8),
    "Nifty_Allocation"
] = 0.75

df.loc[
    (ratio > 1.4) &
    (ratio <= 1.6),
    "Nifty_Allocation"
] = 0.50

df.loc[
    ratio <= 1.4,
    "Nifty_Allocation"
] = 0.25

# Smallcap Allocation

df["Smallcap_Allocation"] = (
    1 - df["Nifty_Allocation"]
)

# Portfolio Return

df["Portfolio_Return"] = (
    df["Nifty_Allocation"] *
    df["Nifty50_Return"]
    +
    df["Smallcap_Allocation"] *
    df["Smallcap_Return"]
)

# Initial Capital

initial_capital = 1000000

# Portfolio Value

df["Portfolio_Value"] = (
    1 + df["Portfolio_Return"]
).cumprod() * initial_capital

# Nifty50 Buy & Hold

df["Nifty50_Value"] = (
    1 + df["Nifty50_Return"]
).cumprod() * initial_capital

# Smallcap Buy & Hold

df["Smallcap_Value"] = (
    1 + df["Smallcap_Return"]
).cumprod() * initial_capital

print("\nFinal Values")

print(
    "Dynamic Portfolio:",
    round(
        df["Portfolio_Value"].iloc[-1],
        2
    )
)

print(
    "Nifty50:",
    round(
        df["Nifty50_Value"].iloc[-1],
        2
    )
)

print(
    "Smallcap250:",
    round(
        df["Smallcap_Value"].iloc[-1],
        2
    )
)

# HMM Features

features = df[
    [
        "Nifty50_Return",
        "1W_Return",
        "1M_Return",
        "RSI",
        "MACRO"
    ]
]

features = features.dropna()

model = GaussianHMM(
    n_components=3,
    covariance_type="full",
    n_iter=100
)

model.fit(features)

hidden_states = model.predict(features)

features["State"] = hidden_states

print("\nState Counts")

print(
    features["State"].value_counts()
)

# Future Returns

features["Next_Day_Return"] = (
    df["Nifty50_Return"]
    .shift(-1)
    .loc[features.index]
)

features["Next_Week_Return"] = (
    df["Nifty_50"]
    .pct_change(5)
    .shift(-5)
    .loc[features.index]
)

features["Positive_1D"] = (
    features["Next_Day_Return"] > 0
)

features["Positive_1W"] = (
    features["Next_Week_Return"] > 0
)

current_state = features["State"].iloc[-1]

print("\nCurrent State:", current_state)

state_data = features[
    features["State"] == current_state
]

prob_1d = (
    state_data["Positive_1D"]
    .mean()
    * 100
)

prob_1w = (
    state_data["Positive_1W"]
    .mean()
    * 100
)

print(
    f"\nProbability Positive Next Day: {prob_1d:.2f}%"
)

print(
    f"Probability Positive Next Week: {prob_1w:.2f}%"
)

# Save to Excel

df.to_excel(
    "Assignment_Output.xlsx",
    index=False
)

print("Excel file created successfully!")

df.to_csv("Processed_Data.csv", index=False)