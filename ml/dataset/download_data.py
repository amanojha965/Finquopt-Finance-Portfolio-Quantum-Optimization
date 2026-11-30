
import yfinance as yf
import pandas as pd
from pathlib import Path
import time

# ==========================================
# 1. DATASET DIRECTORY
# ==========================================

OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. STOCK LIST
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
    "AXISBANK.NS",
    "^NSEI"
]

# ==========================================
# 3. DOWNLOAD HISTORICAL DATA
# ==========================================

print("Starting stock market data download...")

data = yf.download(
    stocks,
    start="2021-11-01",
    end="2026-11-30",
    interval="1d",
    auto_adjust=True,
    group_by="column",
    threads=False,
    progress=True
)

if data.empty:
    raise RuntimeError("No stock market data downloaded!")

# ==========================================
# 4. CHECK AND RETRY MISSING STOCKS
# ==========================================

for ticker in stocks:

    if ticker not in data["Close"].columns or data["Close"][ticker].dropna().empty:

        print(f"\nRetrying missing ticker: {ticker}")

        for attempt in range(3):
            try:
                retry_data = yf.download(
                    ticker,
                    start="2021-11-01",
                    end="2026-11-30",
                    interval="1d",
                    auto_adjust=True,
                    threads=False,
                    progress=False
                )

                if not retry_data.empty:
                    for column in data.columns.get_level_values(0).unique():
                        if column in retry_data.columns:
                            series = retry_data[column]

                            if isinstance(series, pd.DataFrame):
                                series = series.iloc[:, 0]

                            data.loc[:, (column, ticker)] = series.reindex(data.index)

                    print(f"Successfully downloaded: {ticker}")
                    break

            except Exception as error:
                print(f"Attempt {attempt + 1} failed: {error}")
                time.sleep(2)

# ==========================================
# 5. EXTRACT STOCK DATA
# ==========================================

prices = data["Close"].copy()
volume = data["Volume"].copy()

# ==========================================
# 6. SAVE DATASET FILES
# ==========================================

raw_file = OUTPUT_DIR / "nifty_data.parquet"
prices_file = OUTPUT_DIR / "closing_prices.csv"
volume_file = OUTPUT_DIR / "volume.csv"

data.to_parquet(raw_file, engine="pyarrow")
prices.to_csv(prices_file)
volume.to_csv(volume_file)

# ==========================================
# 7. DATASET VALIDATION
# ==========================================

print("\n========== DATASET SUMMARY ==========")

print("Total tickers:", len(stocks))
print("Total trading days:", len(data))

print("\nStock-wise available records:")

for ticker in stocks:
    if ticker in prices.columns:
        print(f"{ticker}: {prices[ticker].count()} records")
    else:
        print(f"{ticker}: 0 records")

missing = [
    ticker for ticker in stocks
    if ticker not in prices.columns or prices[ticker].dropna().empty
]

print("\nMissing tickers:", missing)

print("\nLatest closing prices:")
print(prices.tail())

print("\n========== FILES SAVED ==========")

print(raw_file)
print(prices_file)
print(volume_file)

print("\nDataset download process completed!")
