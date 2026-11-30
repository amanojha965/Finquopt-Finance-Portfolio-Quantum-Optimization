
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. DIRECTORY CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "closing_prices.csv"
OUTPUT_CSV = BASE_DIR / "daily_returns.csv"
OUTPUT_PARQUET = BASE_DIR / "daily_returns.parquet"

print("Working directory:", BASE_DIR)

# ==========================================
# 2. LOAD CLOSING PRICES
# ==========================================

print("\nLoading closing prices...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"File not found: {INPUT_FILE}\n"
        "Please run download_data.py first."
    )

prices = pd.read_csv(
    INPUT_FILE,
    index_col=0,
    parse_dates=True
)

# ==========================================
# 3. CLEAN DATA
# ==========================================

prices = prices.sort_index()

prices = prices.apply(
    pd.to_numeric,
    errors="coerce"
)

# Remove duplicate dates
prices = prices[~prices.index.duplicated(keep="last")]

# Replace infinite values
prices = prices.replace(
    [np.inf, -np.inf],
    np.nan
)

# Remove zero or negative prices
prices = prices.where(prices > 0)

# ==========================================
# 4. CALCULATE LOG RETURNS
# ==========================================

print("\nCalculating daily log returns...")

returns = np.log(prices).diff()

returns = returns.replace(
    [np.inf, -np.inf],
    np.nan
)

returns = returns.dropna(how="all")

# ==========================================
# 5. SAVE OUTPUT FILES
# ==========================================

returns.to_csv(OUTPUT_CSV)

returns.to_parquet(
    OUTPUT_PARQUET,
    engine="pyarrow"
)

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n========== RETURNS SUMMARY ==========")

print("Prices shape:", prices.shape)
print("Returns shape:", returns.shape)

print("\nFirst 5 rows:")
print(returns.head())

print("\nLatest 5 rows:")
print(returns.tail())

print("\nMissing values:")
print(returns.isnull().sum())

print("\nMean daily returns:")
print(returns.mean())

print("\nDaily volatility:")
print(returns.std())

# ==========================================
# 7. FINAL STATUS
# ==========================================

print("\n========== SAVED FILES ==========")

print("CSV:", OUTPUT_CSV)
print("Parquet:", OUTPUT_PARQUET)

print("\nDaily returns calculation completed!")
