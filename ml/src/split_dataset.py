
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"

INPUT_FILE = DATASET_DIR / "ml_training_data.csv"
OUTPUT_DIR = DATASET_DIR / "splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(INPUT_FILE, parse_dates=["Date"])
df = df.sort_values(["Date", "Stock"]).reset_index(drop=True)

# Get unique trading dates
dates = sorted(df["Date"].unique())
total_dates = len(dates)

# Split boundaries: 70% train, 15% validation, 15% test
train_boundary = int(total_dates * 0.70)
test_boundary = int(total_dates * 0.85)

# Purge 21 trading dates before each next partition
GAP = 21

train_dates = dates[:train_boundary - GAP]
val_dates = dates[train_boundary:test_boundary - GAP]
test_dates = dates[test_boundary:]

# Create partitions
train_df = df[df["Date"].isin(train_dates)].copy()
val_df = df[df["Date"].isin(val_dates)].copy()
test_df = df[df["Date"].isin(test_dates)].copy()

# Save partitions
partitions = {
    "train": train_df,
    "validation": val_df,
    "test": test_df
}

for name, data in partitions.items():
    data.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
    data.to_parquet(OUTPUT_DIR / f"{name}.parquet", index=False)

    print(f"\n{name.upper()} DATA")
    print("Rows:", len(data))
    print("Unique dates:", data["Date"].nunique())
    print("Date range:", data["Date"].min(), "to", data["Date"].max())
    print("Stocks:", data["Stock"].nunique())

# Verify no date overlap
assert set(train_dates).isdisjoint(val_dates)
assert set(val_dates).isdisjoint(test_dates)
assert set(train_dates).isdisjoint(test_dates)

print("\n========== TIME SERIES SPLIT COMPLETE ==========")
print("Total dates:", total_dates)
print("Purging gap:", GAP, "trading dates")
print("Output directory:", OUTPUT_DIR)
print("All partitions saved successfully!")
