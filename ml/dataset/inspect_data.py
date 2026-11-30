
import pandas as pd
from pathlib import Path

# ==========================================
# 1. LOAD DATASET
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

file_path = BASE_DIR / "nifty_data.parquet"

if not file_path.exists():
    raise FileNotFoundError(
        f"Dataset not found: {file_path}\n"
        "Run download_data.py first."
    )

data = pd.read_parquet(file_path)

# Extract price and volume
prices = data["Close"].copy()
volume = data["Volume"].copy()

# ==========================================
# 2. DATASET OVERVIEW
# ==========================================

print("\n========== DATASET OVERVIEW ==========")

print("Dataset shape:", data.shape)
print("Start date:", data.index.min())
print("End date:", data.index.max())

print("\n========== STOCK AVAILABILITY ==========")

print("Available tickers:")
print(prices.columns.tolist())

expected_stocks = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS",
    "HDFCBANK.NS", "ICICIBANK.NS",
    "SBIN.NS", "ITC.NS", "BHARTIARTL.NS",
    "LT.NS", "AXISBANK.NS", "^NSEI"
]

missing_tickers = [
    stock for stock in expected_stocks
    if stock not in prices.columns
]

print("\nMissing tickers:", missing_tickers)

# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\n========== MISSING VALUES ==========")

print("\nPrice missing values:")
print(prices.isnull().sum())

print("\nVolume missing values:")
print(volume.isnull().sum())

# ==========================================
# 4. DATA QUALITY
# ==========================================

print("\n========== DATA QUALITY ==========")

print("Duplicate dates:", prices.index.duplicated().sum())

print(
    "Duplicate price columns:",
    prices.columns.duplicated().sum()
)

print("\nNon-positive prices:")
print((prices <= 0).sum())

print("\nInfinite price values:")
print(prices.isin([float("inf"), float("-inf")]).sum())

# ==========================================
# 5. DATA SAMPLE
# ==========================================

print("\n========== DATA SAMPLE ==========")
print(prices.head())

print("\n========== LATEST DATA ==========")
print(prices.tail())

# ==========================================
# 6. DATASET SUMMARY
# ==========================================

print("\n========== FINAL SUMMARY ==========")

print("Total tickers:", len(prices.columns))
print("Total trading days:", len(prices))

print("Dataset file size:",
      round(file_path.stat().st_size / (1024 * 1024), 2),
      "MB")

print("\nDataset inspection completed!")
