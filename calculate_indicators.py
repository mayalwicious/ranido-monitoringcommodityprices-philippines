
import pandas as pd

# Load the cleaned dataset
df = pd.read_csv("food_commodity_prices_clean.csv")

df["Period"] = pd.to_datetime(df["Period"])

# Standardize geographic labels
df["Geolocation"] = df["Geolocation"].str.strip().str.title()

# Use a common comparison period for all nine commodities
start_date = pd.Timestamp("2020-01-01")
recent_start = pd.Timestamp("2026-07-01")
end_date = pd.Timestamp("2026-10-01")

analysis = df[
    (df["Period"] >= start_date) &
    (df["Period"] <= end_date)
].copy()

results = []

for commodity, group in analysis.groupby("Commodity"):

    group = group.sort_values("Period")

    # Get the required comparison months
    start_price = group.loc[
        group["Period"] == start_date, "Retail Price"
    ]

    july_price = group.loc[
        group["Period"] == recent_start, "Retail Price"
    ]

    end_price = group.loc[
        group["Period"] == end_date, "Retail Price"
    ]

    # Ensure all comparison months exist
    if start_price.empty or july_price.empty or end_price.empty:
        print("Missing comparison month:", commodity)
        continue

    start_price = start_price.iloc[0]
    july_price = july_price.iloc[0]
    end_price = end_price.iloc[0]

    # Overall percentage change
    overall_change = (
        (end_price - start_price) / start_price
    ) * 100

    # Recent three-month percentage change
    recent_change = (
        (end_price - july_price) / july_price
    ) * 100

    # Coefficient of variation
    mean_price = group["Retail Price"].mean()
    std_price = group["Retail Price"].std()

    cv = (std_price / mean_price) * 100

    results.append({
        "Commodity": commodity,
        "January 2020 Price": round(start_price, 2),
        "July 2026 Price": round(july_price, 2),
        "October 2026 Price": round(end_price, 2),
        "Overall Price Change (%)": round(overall_change, 2),
        "Recent 3-Month Change (%)": round(recent_change, 2),
        "Price Variability CV (%)": round(cv, 2)
    })

indicators = pd.DataFrame(results)

# Sort by overall price increase for initial inspection
indicators = indicators.sort_values(
    "Overall Price Change (%)",
    ascending=False
)

indicators.to_csv("commodity_indicators.csv", index=False)

print("\nDSS INDICATOR CALCULATION COMPLETE")
print("=" * 90)
print(indicators.to_string(index=False))

print("\nNumber of commodities analyzed:", len(indicators))
print("Common comparison period: January 2020 to October 2026")
print("Recent movement period: July 2026 to October 2026")
print("\nSaved as: commodity_indicators.csv")
