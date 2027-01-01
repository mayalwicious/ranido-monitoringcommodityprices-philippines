
import pandas as pd
from pathlib import Path

files = sorted(Path(".").glob("*.csv"))

print("=" * 65)
print("MISSING MONTHS AND DUPLICATE DATA CHECK")
print("=" * 65)

for file in files:
    df = pd.read_csv(file, skiprows=2, header=0)

    prices = pd.to_numeric(df.iloc[0, 2:], errors="coerce")
    missing = prices[prices.isna()].index.tolist()

    print(f"\n{file.name}")
    print("Commodity:", df.iloc[0, 1])
    print("Missing months:", missing)

# Compare the two pork-related files
beef_file = Path("FRESHBEEF,PUREMEAT-JAN2020-2026NOV.csv")
pork_file = Path("FRESHPORK,PORKCHOP-JAN2020-2026NOV.csv")

if beef_file.exists() and pork_file.exists():
    beef = pd.read_csv(beef_file, skiprows=2, header=0)
    pork = pd.read_csv(pork_file, skiprows=2, header=0)

    beef_prices = pd.to_numeric(beef.iloc[0, 2:], errors="coerce")
    pork_prices = pd.to_numeric(pork.iloc[0, 2:], errors="coerce")

    print("\n" + "=" * 65)
    print("PORK FILE COMPARISON")
    print("Are the price series identical?", beef_prices.equals(pork_prices))
    print("=" * 65)
