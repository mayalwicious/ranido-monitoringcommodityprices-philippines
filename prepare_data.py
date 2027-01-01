
import pandas as pd
from pathlib import Path

# Only the nine verified, distinct commodity datasets
files = {
    "BANGUS-JAN2020-NOV2026.csv": "Bangus (Milkfish)",
    "BEEFWITHMEATBONES-JAN202-NOV2026.csv": "Beef (Meat with Bones)",
    "FISH,SARDINETAMBAN-JAN2020-NOV2026.csv": "Tamban",
    "FRESHCHICKENFULLYDRESSEDBROILER-JAN2020-2026NOV.csv": "Chicken (Fully Dressed Broiler)",
    "FRESHFRUIT,MANGORIPE-JAN2020-NOV2026.csv": "Mango (Ripe)",
    "FRESHPORK,PORKCHOP-JAN2020-2026NOV.csv": "Pork (Pork Chop)",
    "REDONION-JAN2020-NOV2026.csv": "Red Onion",
    "RICE-JAN2020-2026NOV.csv": "Rice (Well-Milled)",
    "TOMATO-JAN2020-NOV2026.csv": "Tomato"
}

all_data = []

for filename, display_name in files.items():
    path = Path(filename)

    if not path.exists():
        print(f"FILE NOT FOUND: {filename}")
        continue

    df = pd.read_csv(path, skiprows=2, header=0)

    geolocation = str(df.iloc[0, 0])
    psa_commodity = str(df.iloc[0, 1])

    prices = df.iloc[0, 2:]

    for period, value in prices.items():
        date = pd.to_datetime(
            str(period), format="%Y %B", errors="coerce"
        )

        # Keep January 2020 through November 2026 only
        if pd.isna(date):
            continue

        if date < pd.Timestamp("2020-01-01"):
            continue

        if date > pd.Timestamp("2026-11-01"):
            continue

        price = pd.to_numeric(value, errors="coerce")

        # Do not invent or fill missing prices
        if pd.isna(price):
            continue

        all_data.append({
            "Geolocation": geolocation,
            "Commodity": display_name,
            "PSA Commodity Label": psa_commodity,
            "Period": date,
            "Retail Price": float(price),
            "Source File": filename
        })

combined = pd.DataFrame(all_data)

combined = combined.sort_values(
    ["Commodity", "Period"]
).reset_index(drop=True)

combined.to_csv("food_commodity_prices_clean.csv", index=False)

print("\nDATA PREPARATION COMPLETE")
print("=" * 60)
print("Total records:", len(combined))
print("Distinct commodities:", combined["Commodity"].nunique())
print("Date range:", combined["Period"].min(), "to", combined["Period"].max())

print("\nRecords per commodity:")
print(combined.groupby("Commodity").size())

print("\nMissing values:")
print(combined.isna().sum())

print("\nSaved as: food_commodity_prices_clean.csv")
