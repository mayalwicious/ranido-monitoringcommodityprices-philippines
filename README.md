# Philippine Food Commodity Price Monitoring DSS

An interactive **Decision Support System (DSS)** built with **Streamlit**, **Pandas**, and **Plotly** to monitor national retail food prices in the Philippines using **Philippine Statistics Authority (PSA)** datasets.

## Key Capabilities

- **Commodity Overview & Price Spike Detection**
  - Tracks monthly national retail prices (`₱/kg`) with period KPIs, peak/low callouts, period average lines, interactive range selectors (`6M`, `1Y`, `3Y`, `All`), and optional multi-commodity peer comparisons (actual `₱` or Base-100 indexed).
  - Automatically flags abnormal upward price spikes (`≥ 15%` month-over-month or `≥ 2.0σ` above the prior 6-month rolling average) directly on charts and in an early-warning feed.
- **Seasonality & Year-over-Year Analysis**
  - Visualizes recurring harvest dips and peak-season surges through both a **Month × Year Price Heatmap** and a **Year-over-Year Seasonal Overlay**.
- **Interactive What-If Priority Scoring**
  - Ranks commodities using a weighted composite priority index (default: **40%** Overall Price Increase, **30%** Recent 3-Month Momentum, **30%** Historical Price Variability CV).
  - Includes sidebar **What-If Weight Sliders** (auto-normalized to 100%) and a **Baseline Window vs. Selected Period** toggle with live rank-shift indicators.
- **Multi-Model Forecasting & Backtesting**
  - Compares **3-Month Simple Moving Average (`3M SMA`)**, **Exponential Smoothing (`EWMA`, span=3)**, and **12-Month Seasonal Naive (`Seasonal 12M`)** via one-month-ahead backtesting (`MAE`, `MAPE`, `RMSE`), complete with shaded `± MAE` confidence bands and monthly residual diagnostics.
- **Household Food Basket Index & Market Rankings**
  - Computes an equal-unit Household Food Basket cost (`₱`) and Base-100 inflation index across complete months, alongside a side-by-side **Priority Ranking** chart and **Inflation vs. Volatility Matrix**.
- **CSV Import, Audit & Executive Brief Export**
  - Auto-detects PSA raw wide-format CSVs and clean long-format CSVs, audits exact matches vs. price discrepancies, supports temporary **Session Preview** or permanent saves with automatic baseline backups, and generates a one-click **Executive Summary Brief (`.md`)**.

## Priority Score Formula

$$\text{Priority Score} = 0.40 \times S_{\text{overall}} + 0.30 \times S_{\text{recent}} + 0.30 \times S_{\text{variability}}$$

Where each component $S \in [0, 100]$ is min–max normalized across monitored commodities (negative price changes are clipped to `0` before normalization). Weights can be adjusted interactively in the sidebar.

| Priority Tier | Score Range |
|---|---|
| **High Priority** | `60.00 – 100.00` |
| **Elevated Watch** | `30.00 – 59.99` |
| **Routine Monitoring** | `0.00 – 29.99` |

## Project Structure

```text
├── app.py                           # Main Streamlit application & 4-tab layout
├── analytics.py                     # What-If scoring, anomaly detection, seasonality, basket index, forecasting, brief export
├── ui_components.py                 # Modern SaaS Light HTML components & unified Inter Plotly theme
├── styles.css                       # Custom CSS stylesheet (Modern SaaS Light + Inter typography)
├── csv_matcher.py                   # Auto-detecting CSV parser, matcher, merger, and backup manager
├── .streamlit/config.toml           # Streamlit theme configuration
├── prepare_data.py                  # Raw PSA CSV cleaning & normalization script
├── calculate_indicators.py          # Baseline commodity indicator script
├── calculate_priority.py            # Baseline priority ranking script
├── food_commodity_prices_clean.csv  # Cleaned monthly national retail price dataset
├── commodity_indicators.csv         # Precomputed baseline indicators
├── commodity_priority_results.csv   # Precomputed baseline monitoring priority results
└── requirements.txt                 # Python dependencies (streamlit, pandas, plotly)
```

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Attribution & Responsible Use

- **Source:** Philippine Statistics Authority (PSA) OpenSTAT national retail agricultural commodity price series (`January 2020 – November 2026`, subject to availability; Bangus lacks a November 2026 observation in the baseline dataset).
- **Disclaimer:** Monitoring priority scores, price spike alerts, and statistical forecasts are academic decision-support outputs derived from historical PSA observations. They do not represent official government classifications or automated price-control determinations.