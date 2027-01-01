
import pandas as pd

df = pd.read_csv("food_commodity_prices_clean.csv")

print("=" * 65)
print("FOOD COMMODITY DATASET VALIDATION")
print("=" * 65)

# 1. Basic information
print("\n1. DATASET INFORMATION")
print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Commodities:", df["Commodity"].nunique())

# 2. Duplicate records
print("\n2. DUPLICATE CHECK")
print("Duplicate rows:", df.duplicated().sum())

duplicate_keys = df.duplicated(
    subset=["Commodity", "Period"]
).sum()

print("Duplicate commodity-month records:", duplicate_keys)

# 3. Invalid prices
print("\n3. PRICE VALIDATION")
print("Zero or negative prices:", (df["Retail Price"] <= 0).sum())
print("Missing prices:", df["Retail Price"].isna().sum())

# 4. Monthly coverage
print("\n4. MONTHLY COVERAGE")

expected_months = pd.date_range(
    start="2020-01-01",
    end="2026-11-01",
    freq="MS"
)

for commodity, group in df.groupby("Commodity"):
    actual_months = pd.to_datetime(group["Period"])
    missing_months = expected_months.difference(actual_months)

    print(f"\n{commodity}")
    print("Available months:", len(actual_months))
    print("Missing months:", [
        month.strftime("%Y %B")
        for month in missing_months
    ])

# 5. Geolocation
print("\n5. GEOLOCATION")
print(df["Geolocation"].value_counts())

# 6. Final price summary
print("\n6. PRICE SUMMARY")
print(
    df.groupby("Commodity")["Retail Price"]
    .agg(["count", "min", "max", "mean"])
    .round(2)
)

print("\nVALIDATION COMPLETE")
