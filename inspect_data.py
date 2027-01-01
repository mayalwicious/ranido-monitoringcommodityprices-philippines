
import pandas as pd
from pathlib import Path

files = sorted(Path(".").glob("*.csv"))

print("=" * 75)
print("CORRECTED FOOD COMMODITY DATASET INSPECTION")
print("=" * 75)

for file in files:
    print(f"\nFILE: {file.name}")

    try:
        # Skip the title and blank rows
        df = pd.read_csv(file, skiprows=2, header=0)

        print("Dataset shape:", df.shape)
        print("Geolocation:", df.iloc[0, 0])
        print("Commodity:", df.iloc[0, 1])

        # Extract monthly price columns
        prices = df.iloc[0, 2:]
        prices = pd.to_numeric(prices, errors="coerce")

        print("Total monthly columns:", len(prices))
        print("Available numeric prices:", prices.notna().sum())
        print("Missing/unavailable prices:", prices.isna().sum())

        available = prices.dropna()

        if not available.empty:
            print("First available price:", available.index[0], "=", available.iloc[0])
            print("Last available price:", available.index[-1], "=", available.iloc[-1])

    except Exception as e:
        print("ERROR:", e)

print("\nINSPECTION COMPLETE")

