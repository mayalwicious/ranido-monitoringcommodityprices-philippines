
import pandas as pd

# Load the indicators calculated in the previous step
df = pd.read_csv("commodity_indicators.csv")

# Required indicator columns
overall_col = "Overall Price Change (%)"
recent_col = "Recent 3-Month Change (%)"
variability_col = "Price Variability CV (%)"

required_columns = [
    "Commodity",
    overall_col,
    recent_col,
    variability_col
]

# Check that all required columns exist
missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing columns in input file: {missing_columns}")

# Normalize an indicator to a 0–100 scale
def normalize(series):
    minimum = series.min()
    maximum = series.max()

    if maximum == minimum:
        return pd.Series(0, index=series.index)

    return ((series - minimum) / (maximum - minimum)) * 100


# Negative price changes do not count as price increases
df["Overall Increase Score"] = normalize(
    df[overall_col].clip(lower=0)
)

df["Recent Increase Score"] = normalize(
    df[recent_col].clip(lower=0)
)

# Higher variability receives a higher score
df["Variability Score"] = normalize(
    df[variability_col]
)

# Calculate the weighted monitoring priority score
df["Monitoring Priority Score"] = (
    df["Overall Increase Score"] * 0.40
    + df["Recent Increase Score"] * 0.30
    + df["Variability Score"] * 0.30
)

# Rank commodities from highest to lowest priority
df = df.sort_values(
    by="Monitoring Priority Score",
    ascending=False
).reset_index(drop=True)

df.insert(0, "Priority Rank", range(1, len(df) + 1))

# Round scores for easier reading
score_columns = [
    "Overall Increase Score",
    "Recent Increase Score",
    "Variability Score",
    "Monitoring Priority Score"
]

df[score_columns] = df[score_columns].round(2)

# Save the results
df.to_csv("commodity_priority_results.csv", index=False)

# Display the results
print("\nMONITORING PRIORITY ANALYSIS")
print("=" * 70)

print(
    df[
        [
            "Priority Rank",
            "Commodity",
            "Monitoring Priority Score"
        ]
    ].to_string(index=False)
)

print("\nPriority results saved to commodity_priority_results.csv")
