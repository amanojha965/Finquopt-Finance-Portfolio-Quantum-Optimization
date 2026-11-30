
import pandas as pd
import numpy as np
from pathlib import Path
from ta.momentum import RSIIndicator

# ==========================================
# 1. PROJECT PATH CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "dataset"

PRICE_FILE = DATA_DIR / "closing_prices.csv"
VOLUME_FILE = DATA_DIR / "volume.csv"
RETURNS_FILE = DATA_DIR / "daily_returns.csv"

OUTPUT_CSV = DATA_DIR / "ml_training_data.csv"
OUTPUT_PARQUET = DATA_DIR / "ml_training_data.parquet"

print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATA_DIR)

# ==========================================
# 2. CHECK INPUT FILES
# ==========================================

for file in [PRICE_FILE, VOLUME_FILE, RETURNS_FILE]:
    if not file.exists():
        raise FileNotFoundError(
            f"Required file not found: {file}"
        )

# ==========================================
# 3. LOAD DATA
# ==========================================

print("\nLoading historical stock data...")

prices = pd.read_csv(
    PRICE_FILE,
    index_col=0,
    parse_dates=True
)

volume = pd.read_csv(
    VOLUME_FILE,
    index_col=0,
    parse_dates=True
)

returns = pd.read_csv(
    RETURNS_FILE,
    index_col=0,
    parse_dates=True
)

# Sort dates
prices = prices.sort_index()
volume = volume.sort_index()
returns = returns.sort_index()

# Convert to numeric
prices = prices.apply(pd.to_numeric, errors="coerce")
volume = volume.apply(pd.to_numeric, errors="coerce")
returns = returns.apply(pd.to_numeric, errors="coerce")

# Remove duplicate dates
prices = prices[~prices.index.duplicated(keep="last")]
volume = volume[~volume.index.duplicated(keep="last")]
returns = returns[~returns.index.duplicated(keep="last")]

# ==========================================
# 4. STOCKS AND MARKET BENCHMARK
# ==========================================

stocks = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "ITC.NS",
    "BHARTIARTL.NS",
    "LT.NS",
    "AXISBANK.NS"
]

benchmark = "^NSEI"

required_columns = stocks + [benchmark]

for ticker in required_columns:
    if ticker not in prices.columns and ticker != benchmark:
        raise ValueError(f"Missing price column: {ticker}")

    if ticker not in returns.columns:
        raise ValueError(f"Missing returns column: {ticker}")

for ticker in stocks:
    if ticker not in volume.columns:
        raise ValueError(f"Missing volume column: {ticker}")

market_returns = returns[benchmark]

all_features = []

# ==========================================
# 5. FEATURE ENGINEERING
# ==========================================

print("\nStarting feature engineering...")

for ticker in stocks:

    print("Processing:", ticker)

    p = prices[ticker]
    r = returns[ticker]
    v = volume[ticker]

    # --------------------------------------
    # MOMENTUM FEATURES
    # --------------------------------------

    momentum_5 = p.pct_change(5, fill_method=None)

    momentum_21 = p.pct_change(21, fill_method=None)

    momentum_63 = p.pct_change(63, fill_method=None)

    # --------------------------------------
    # VOLATILITY
    # --------------------------------------

    volatility_21 = (
        r.rolling(21).std() * np.sqrt(252)
    )

    # --------------------------------------
    # RSI INDICATOR
    # --------------------------------------

    rsi_14 = RSIIndicator(
        close=p,
        window=14
    ).rsi()

    # --------------------------------------
    # VOLUME RATIO
    # --------------------------------------

    avg_volume_5 = v.rolling(5).mean()
    avg_volume_63 = v.rolling(63).mean()

    volume_ratio = (
        avg_volume_5 /
        avg_volume_63.replace(0, np.nan)
    )

    # --------------------------------------
    # BETA
    # --------------------------------------

    rolling_cov = (
        r.rolling(63).cov(market_returns)
    )

    rolling_var = (
        market_returns.rolling(63).var()
    )

    beta_63 = (
        rolling_cov /
        rolling_var.replace(0, np.nan)
    )

    # --------------------------------------
    # FORWARD 21-DAY EXCESS RETURN
    # --------------------------------------

    stock_future = (
        r.rolling(21).sum().shift(-21)
    )

    market_future = (
        market_returns.rolling(21).sum().shift(-21)
    )

    target_21d = stock_future - market_future

    # --------------------------------------
    # COMBINE FEATURES
    # --------------------------------------

    df = pd.DataFrame({

        "Date": prices.index,

        "Stock": ticker,

        "momentum_5": momentum_5,

        "momentum_21": momentum_21,

        "momentum_63": momentum_63,

        "volatility_21": volatility_21,

        "rsi_14": rsi_14,

        "volume_ratio": volume_ratio,

        "beta_63": beta_63,

        "target_21d": target_21d

    }, index=prices.index)

    all_features.append(df)

# ==========================================
# 6. CREATE FINAL ML DATASET
# ==========================================

print("\nCombining all stock features...")

dataset = pd.concat(
    all_features,
    ignore_index=True
)

dataset = dataset.replace(
    [np.inf, -np.inf],
    np.nan
)

dataset = dataset.dropna()

dataset = dataset.sort_values(
    ["Date", "Stock"]
).reset_index(drop=True)

if dataset.empty:
    raise ValueError(
        "ML dataset is empty. Check historical data and missing values."
    )

# ==========================================
# 7. SAVE DATASET
# ==========================================

dataset.to_csv(
    OUTPUT_CSV,
    index=False
)

dataset.to_parquet(
    OUTPUT_PARQUET,
    index=False,
    engine="pyarrow"
)

# ==========================================
# 8. DISPLAY RESULTS
# ==========================================

print("\n========== FEATURE ENGINEERING COMPLETE ==========")

print("\nDataset shape:", dataset.shape)

print("\nFeature columns:")
print(dataset.columns.tolist())

print("\nFirst 10 records:")
print(dataset.head(10))

print("\nMissing values:")
print(dataset.isnull().sum())

print("\nStock distribution:")
print(dataset["Stock"].value_counts())

print("\nDate range:")
print(dataset["Date"].min(), "to", dataset["Date"].max())

print("\n========== SAVED FILES ==========")

print(OUTPUT_CSV)
print(OUTPUT_PARQUET)

print("\nFeature engineering completed successfully!")
