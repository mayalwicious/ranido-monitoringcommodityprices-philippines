"""Analytical engine for the Philippine Food Commodity Price Monitoring DSS.

Provides:
- PSA retail unit metadata and Philippine Peso (₱) formatting
- Dynamic & What-If weighted monitoring priority scoring
- Automated price spike / anomaly detection
- Seasonality pivot & monthly index analysis
- Household food basket inflation index
- Multi-model 1-month-ahead forecasting (3M SMA, EWMA, Seasonal Naive) with ±MAE bands
- One-click Markdown Executive Summary Brief export
"""

from __future__ import annotations

import html as _html
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_WEIGHTS = (40, 30, 30)

# Verified PSA retail agricultural commodities quoted per kilogram (₱/kg)
KNOWN_KG_COMMODITIES = {
    "Bangus (Milkfish)",
    "Beef (Meat with Bones)",
    "Chayote",
    "Chicken (Fully Dressed Broiler)",
    "Garlic, Imported",
    "Mango (Ripe)",
    "Pork (Pork Chop)",
    "Red Onion",
    "Rice (Well-Milled)",
    "Tamban",
    "Tomato",
}

COMMODITY_CATEGORIES = {
    "Rice (Well-Milled)": "Grains",
    "Pork (Pork Chop)": "Meat & Poultry",
    "Beef (Meat with Bones)": "Meat & Poultry",
    "Chicken (Fully Dressed Broiler)": "Meat & Poultry",
    "Bangus (Milkfish)": "Fish & Seafood",
    "Tamban": "Fish & Seafood",
    "Chayote": "Vegetables & Condiments",
    "Tomato": "Vegetables & Condiments",
    "Red Onion": "Vegetables & Condiments",
    "Garlic, Imported": "Vegetables & Condiments",
    "Mango (Ripe)": "Fruits",
}

# Realistic weekly Filipino household palengke basket quantities (kg / week)
DEFAULT_PALENGKE_BASKET = {
    "Rice (Well-Milled)": 5.0,
    "Pork (Pork Chop)": 1.0,
    "Chicken (Fully Dressed Broiler)": 1.0,
    "Bangus (Milkfish)": 1.0,
    "Beef (Meat with Bones)": 0.5,
    "Tamban": 0.5,
    "Tomato": 0.5,
    "Red Onion": 0.5,
    "Garlic, Imported": 0.25,
    "Chayote": 0.5,
    "Mango (Ripe)": 0.5,
}

# Sensible initial watch ceiling levels (₱/kg) for the SRP Watchlist tracker
DEFAULT_SRP_TARGETS = {
    "Rice (Well-Milled)": 55.0,
    "Pork (Pork Chop)": 320.0,
    "Beef (Meat with Bones)": 375.0,
    "Chicken (Fully Dressed Broiler)": 215.0,
    "Bangus (Milkfish)": 175.0,
    "Tamban": 120.0,
    "Chayote": 65.0,
    "Tomato": 100.0,
    "Red Onion": 150.0,
    "Garlic, Imported": 160.0,
    "Mango (Ripe)": 160.0,
}

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]


def get_unit_label(commodity: str) -> str:
    """Return display unit string for a commodity."""
    if commodity in KNOWN_KG_COMMODITIES:
        return "₱/kg"
    return "₱/unit"


def format_php(value: float | None, decimals: int = 2) -> str:
    """Format a numeric retail price in Philippine Pesos."""
    if value is None or pd.isna(value):
        return "N/A"
    return f"₱{float(value):,.{decimals}f}"


def normalize_weights(w_overall: float, w_recent: float, w_var: float) -> tuple[float, float, float]:
    """Normalize three non-negative weights so they sum to 1.0."""
    total = float(w_overall) + float(w_recent) + float(w_var)
    if total <= 0:
        return (0.40, 0.30, 0.30)
    return (float(w_overall) / total, float(w_recent) / total, float(w_var) / total)


def _minmax_0_100(series: pd.Series) -> pd.Series:
    minimum = series.min()
    maximum = series.max()
    if pd.isna(minimum) or pd.isna(maximum) or maximum == minimum:
        return pd.Series(0.0, index=series.index)
    return ((series - minimum) / (maximum - minimum)) * 100.0


def compute_priority_table(
    prices_df: pd.DataFrame,
    base_priorities_df: pd.DataFrame,
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
    use_selected_window: bool = False,
    start_date=None,
    end_date=None,
) -> tuple[pd.DataFrame, str]:
    """Compute monitoring priority scores and rankings for either baseline or custom window/weights.

    Returns (priorities_df, window_description).
    Includes a `Rank Shift` column comparing active rank against default 40/30/30 baseline rank.
    """
    w_ov, w_rec, w_var = normalize_weights(*weights)

    # Map baseline 40/30/30 ranks for shift comparison
    baseline_rank_map: dict[str, int] = {}
    if not base_priorities_df.empty and {"Commodity", "Priority Rank"}.issubset(base_priorities_df.columns):
        baseline_rank_map = {
            str(r["Commodity"]): int(r["Priority Rank"])
            for _, r in base_priorities_df.iterrows()
        }

    if not use_selected_window and not base_priorities_df.empty:
        df = base_priorities_df.copy()
        required = {
            "Commodity",
            "Overall Price Change (%)",
            "Recent 3-Month Change (%)",
            "Price Variability CV (%)",
        }
        if not required.issubset(df.columns):
            return df, "Baseline common window"

        df["Overall Increase Score"] = _minmax_0_100(
            pd.to_numeric(df["Overall Price Change (%)"], errors="coerce").fillna(0.0).clip(lower=0)
        )
        df["Recent Increase Score"] = _minmax_0_100(
            pd.to_numeric(df["Recent 3-Month Change (%)"], errors="coerce").fillna(0.0).clip(lower=0)
        )
        df["Variability Score"] = _minmax_0_100(
            pd.to_numeric(df["Price Variability CV (%)"], errors="coerce").fillna(0.0)
        )
        window_desc = "Baseline common comparison window"
    else:
        sub = prices_df.copy()
        if start_date is not None:
            sub = sub[sub["Period"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            sub = sub[sub["Period"] <= pd.Timestamp(end_date)]

        rows = []
        for commodity, grp in sub.groupby("Commodity"):
            grp = grp.dropna(subset=["Retail Price"]).sort_values("Period")
            if len(grp) < 2:
                continue

            first_price = float(grp.iloc[0]["Retail Price"])
            last_price = float(grp.iloc[-1]["Retail Price"])
            last_period = grp.iloc[-1]["Period"]

            # Target ~3 months prior to latest observation in window
            target_recent = last_period - pd.DateOffset(months=3)
            prior_candidates = grp[grp["Period"] <= target_recent]
            if not prior_candidates.empty:
                recent_base_price = float(prior_candidates.iloc[-1]["Retail Price"])
            else:
                recent_base_price = first_price

            overall_pct = ((last_price - first_price) / first_price) * 100.0 if first_price != 0 else 0.0
            recent_pct = (
                ((last_price - recent_base_price) / recent_base_price) * 100.0
                if recent_base_price != 0
                else 0.0
            )
            mean_p = float(grp["Retail Price"].mean())
            std_p = float(grp["Retail Price"].std())
            cv_pct = (std_p / mean_p) * 100.0 if mean_p != 0 and pd.notna(std_p) else 0.0

            rows.append(
                {
                    "Commodity": str(commodity),
                    "Start Price": round(first_price, 2),
                    "Latest Price": round(last_price, 2),
                    "Overall Price Change (%)": round(overall_pct, 2),
                    "Recent 3-Month Change (%)": round(recent_pct, 2),
                    "Price Variability CV (%)": round(cv_pct, 2),
                }
            )

        if not rows:
            return pd.DataFrame(), "Selected window (insufficient data)"

        df = pd.DataFrame(rows)
        df["Overall Increase Score"] = _minmax_0_100(df["Overall Price Change (%)"].clip(lower=0))
        df["Recent Increase Score"] = _minmax_0_100(df["Recent 3-Month Change (%)"].clip(lower=0))
        df["Variability Score"] = _minmax_0_100(df["Price Variability CV (%)"])

        s_lbl = pd.Timestamp(start_date).strftime("%b %Y") if start_date is not None else ""
        e_lbl = pd.Timestamp(end_date).strftime("%b %Y") if end_date is not None else ""
        window_desc = f"Selected window ({s_lbl} – {e_lbl})"

    df["Monitoring Priority Score"] = (
        df["Overall Increase Score"] * w_ov
        + df["Recent Increase Score"] * w_rec
        + df["Variability Score"] * w_var
    )

    for col in (
        "Overall Increase Score",
        "Recent Increase Score",
        "Variability Score",
        "Monitoring Priority Score",
    ):
        df[col] = df[col].round(2)

    df = df.sort_values(
        ["Monitoring Priority Score", "Overall Price Change (%)"],
        ascending=[False, False],
    ).reset_index(drop=True)

    if "Priority Rank" in df.columns:
        df = df.drop(columns=["Priority Rank"])
    df.insert(0, "Priority Rank", range(1, len(df) + 1))

    # Rank shift vs default 40/30/30 baseline (+ means moved higher in priority, e.g., #4 -> #2 = +2)
    shifts = []
    for _, row in df.iterrows():
        comm = str(row["Commodity"])
        new_rank = int(row["Priority Rank"])
        old_rank = baseline_rank_map.get(comm)
        if old_rank is None:
            shifts.append(0)
        else:
            shifts.append(old_rank - new_rank)
    df["Rank Shift"] = shifts

    return df, window_desc


def detect_price_anomalies(
    prices_df: pd.DataFrame,
    mom_threshold_pct: float = 15.0,
    z_threshold: float = 2.0,
) -> pd.DataFrame:
    """Detect abnormal upward price spikes across all commodities.

    A month is flagged when either:
    - Month-over-month increase >= `mom_threshold_pct`, OR
    - Price exceeds the prior 6-month rolling average by >= `z_threshold` standard deviations
      AND rose at least 5% MoM (avoiding false alerts on tiny peso fluctuations).
    """
    enriched_frames = []
    for commodity, grp in prices_df.groupby("Commodity"):
        g = grp.dropna(subset=["Retail Price"]).sort_values("Period").copy()
        if len(g) < 3:
            continue

        g["Prev Price"] = g["Retail Price"].shift(1)
        g["MoM Change (%)"] = ((g["Retail Price"] - g["Prev Price"]) / g["Prev Price"]) * 100.0

        rolling_mean = g["Retail Price"].rolling(window=6, min_periods=4).mean().shift(1)
        rolling_std = g["Retail Price"].rolling(window=6, min_periods=4).std().shift(1)
        g["Rolling 6M Avg"] = rolling_mean
        g["Z-Score"] = np.where(
            rolling_std.notna() & (rolling_std > 0),
            (g["Retail Price"] - rolling_mean) / rolling_std,
            np.nan,
        )

        mom_flag = g["MoM Change (%)"] >= mom_threshold_pct
        z_flag = (g["Z-Score"] >= z_threshold) & (g["MoM Change (%)"] >= 5.0)
        g["Is Spike"] = (mom_flag | z_flag).fillna(False)

        reasons = []
        severities = []
        for idx in g.index:
            if not g.at[idx, "Is Spike"]:
                reasons.append("")
                severities.append("")
                continue
            mom_v = g.at[idx, "MoM Change (%)"]
            z_v = g.at[idx, "Z-Score"]
            parts = []
            if pd.notna(mom_v) and mom_v >= mom_threshold_pct:
                parts.append(f"+{mom_v:.1f}% MoM")
            if pd.notna(z_v) and z_v >= z_threshold:
                parts.append(f"{z_v:.1f}σ above 6M avg")
            reasons.append(" & ".join(parts) if parts else f"+{mom_v:.1f}% jump")

            is_crit = (pd.notna(mom_v) and mom_v >= max(25.0, mom_threshold_pct + 10.0)) or (
                pd.notna(z_v) and z_v >= 3.0
            )
            severities.append("Critical" if is_crit else "Elevated")

        g["Severity"] = severities
        g["Trigger Reason"] = reasons
        enriched_frames.append(g)

    if not enriched_frames:
        return pd.DataFrame()

    combined = pd.concat(enriched_frames, ignore_index=True)
    return combined


def compute_seasonality(
    prices_df: pd.DataFrame,
    commodity: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build Year × Month price matrix and monthly seasonal index summary for a commodity."""
    sub = prices_df[prices_df["Commodity"] == commodity].dropna(subset=["Retail Price"]).copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    sub["Year"] = sub["Period"].dt.year
    sub["MonthNum"] = sub["Period"].dt.month
    sub["Month"] = sub["MonthNum"].map(lambda m: MONTH_NAMES[m - 1])

    pivot = sub.pivot_table(
        index="Year",
        columns="MonthNum",
        values="Retail Price",
        aggfunc="mean",
    ).sort_index()
    pivot = pivot.reindex(columns=range(1, 13))
    pivot.columns = MONTH_NAMES

    overall_mean = float(sub["Retail Price"].mean())
    monthly = (
        sub.groupby("MonthNum")["Retail Price"]
        .agg(["mean", "min", "max", "count"])
        .reindex(range(1, 13))
    )
    monthly["Month"] = MONTH_NAMES
    monthly["Seasonal Index"] = np.where(
        overall_mean > 0, (monthly["mean"] / overall_mean) * 100.0, 100.0
    )
    monthly["Vs Avg (%)"] = monthly["Seasonal Index"] - 100.0

    return pivot, monthly.reset_index(drop=True)


def compute_basket_index(
    prices_df: pd.DataFrame,
    start_date=None,
    end_date=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute an equal-unit Household Food Basket cost and Base-100 index across complete months."""
    sub = prices_df.dropna(subset=["Retail Price"]).copy()
    if start_date is not None:
        sub = sub[sub["Period"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sub = sub[sub["Period"] <= pd.Timestamp(end_date)]

    if sub.empty:
        return pd.DataFrame(), {}

    pivot = sub.pivot_table(
        index="Period",
        columns="Commodity",
        values="Retail Price",
        aggfunc="mean",
    ).sort_index()

    # Keep commodities present in at least 75% of periods, then keep months where all are present
    min_obs = max(2, int(len(pivot) * 0.75))
    valid_cols = [c for c in pivot.columns if pivot[c].notna().sum() >= min_obs]
    if not valid_cols:
        return pd.DataFrame(), {}

    complete = pivot[valid_cols].dropna(how="any")
    if complete.empty:
        return pd.DataFrame(), {}

    basket = pd.DataFrame(index=complete.index)
    basket["Basket Cost"] = complete.sum(axis=1)
    base_cost = float(basket["Basket Cost"].iloc[0])
    basket["Basket Index"] = (basket["Basket Cost"] / base_cost) * 100.0 if base_cost > 0 else 100.0
    basket["YoY Change (%)"] = basket["Basket Cost"].pct_change(periods=12) * 100.0
    basket = basket.reset_index()

    latest_cost = float(basket["Basket Cost"].iloc[-1])
    total_change_pct = ((latest_cost - base_cost) / base_cost) * 100.0 if base_cost > 0 else 0.0
    latest_yoy = (
        float(basket["YoY Change (%)"].iloc[-1])
        if pd.notna(basket["YoY Change (%)"].iloc[-1])
        else None
    )

    meta = {
        "commodity_count": len(valid_cols),
        "commodities": valid_cols,
        "start_period": basket["Period"].iloc[0].strftime("%b %Y"),
        "end_period": basket["Period"].iloc[-1].strftime("%b %Y"),
        "start_cost": base_cost,
        "latest_cost": latest_cost,
        "cost_diff": latest_cost - base_cost,
        "total_change_pct": total_change_pct,
        "latest_yoy_pct": latest_yoy,
    }
    return basket, meta


@dataclass
class ForecastSuite:
    monthly_prices: pd.Series
    forecast_month: pd.Period
    latest_actual: float
    models: dict[str, dict[str, Any]]
    comparison_df: pd.DataFrame
    best_model_key: str


def compute_forecast_suite(
    prices_df: pd.DataFrame,
    commodity: str,
) -> ForecastSuite | None:
    """Run 1-month-ahead backtesting and next-month forecasts across 3 models:
    - 3-Month Simple Moving Average (3M SMA)
    - Exponential Smoothing (EWMA, span=3)
    - Seasonal Naive (12-Month Same-Month Benchmark)
    """
    hist = prices_df[prices_df["Commodity"] == commodity].dropna(subset=["Retail Price"]).copy()
    if hist.empty:
        return None

    hist["Month"] = hist["Period"].dt.to_period("M")
    monthly = hist.groupby("Month")["Retail Price"].mean()
    all_months = pd.period_range(start=monthly.index.min(), end=monthly.index.max(), freq="M")
    monthly = monthly.reindex(all_months)

    last_three = monthly.tail(3)
    if len(last_three) < 3 or not last_three.notna().all():
        return None

    forecast_month = monthly.index[-1] + 1
    latest_actual = float(monthly.iloc[-1])

    # 1. 3-Month Simple Moving Average (Baseline DSS method)
    sma_bt = monthly.rolling(window=3, min_periods=3).mean().shift(1)
    sma_next = float(last_three.mean())

    # 2. Exponential Moving Average (span=3, alpha=0.5)
    ewma_bt = monthly.ewm(span=3, adjust=False).mean().shift(1)
    ewma_next = float(monthly.dropna().ewm(span=3, adjust=False).mean().iloc[-1])

    # 3. Seasonal Naive (12 months ago)
    seas_bt = monthly.shift(12)
    seas_target = forecast_month - 12
    seas_next = (
        float(monthly.loc[seas_target])
        if seas_target in monthly.index and pd.notna(monthly.loc[seas_target])
        else None
    )

    raw_specs = [
        ("3M SMA", "3-Month Moving Average", sma_bt, sma_next),
        ("EWMA", "Exponential Smoothing (EWMA)", ewma_bt, ewma_next),
    ]
    if seas_next is not None and seas_bt.dropna().shape[0] >= 6:
        raw_specs.append(("Seasonal 12M", "Seasonal Naive (Same Month LY)", seas_bt, seas_next))

    models: dict[str, dict[str, Any]] = {}
    summary_rows = []

    for key, label, bt_series, next_est in raw_specs:
        eval_df = pd.DataFrame(
            {"Actual Price": monthly, "Forecast Price": bt_series}
        ).dropna()
        if eval_df.empty:
            continue

        err = eval_df["Actual Price"] - eval_df["Forecast Price"]
        abs_err = err.abs()
        mae = float(abs_err.mean())
        mape = float((abs_err / eval_df["Actual Price"].abs()).mean() * 100.0)
        rmse = float(np.sqrt((err ** 2).mean()))
        diff_pct = ((next_est - latest_actual) / latest_actual) * 100.0 if latest_actual != 0 else 0.0

        models[key] = {
            "key": key,
            "label": label,
            "backtest": bt_series,
            "evaluation": eval_df,
            "next_forecast": next_est,
            "diff_vs_latest_pct": diff_pct,
            "mae": mae,
            "mape": mape,
            "rmse": rmse,
            "n_eval": len(eval_df),
        }
        summary_rows.append(
            {
                "Model": label,
                "Key": key,
                f"Est. ({forecast_month.strftime('%b %Y')})": round(next_est, 2),
                "vs Latest (%)": round(diff_pct, 2),
                "MAE (₱)": round(mae, 2),
                "MAPE (%)": round(mape, 2),
                "RMSE (₱)": round(rmse, 2),
                "Periods": len(eval_df),
            }
        )

    if not models:
        return None

    comparison_df = pd.DataFrame(summary_rows).sort_values("MAPE (%)").reset_index(drop=True)
    best_model_key = str(comparison_df.iloc[0]["Key"])

    return ForecastSuite(
        monthly_prices=monthly,
        forecast_month=forecast_month,
        latest_actual=latest_actual,
        models=models,
        comparison_df=comparison_df,
        best_model_key=best_model_key,
    )


def build_executive_brief_markdown(
    priorities_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    basket_meta: dict[str, Any],
    weights: tuple[float, float, float],
    window_desc: str,
    preview_active: bool,
) -> str:
    """Generate a clean, shareable Executive Summary Brief in Markdown."""
    w_ov, w_rec, w_var = normalize_weights(*weights)
    mode_lbl = "Session Preview (Merged CSV)" if preview_active else "Saved PSA Baseline Dataset"
    cov_start = prices_df["Period"].min().strftime("%B %Y")
    cov_end = prices_df["Period"].max().strftime("%B %Y")

    lines = [
        "# Philippine Food Commodity Price Monitoring — Executive Brief",
        "",
        f"- **Generated:** {datetime.now().strftime('%B %d, %Y')}",
        f"- **Dataset Mode:** {mode_lbl}",
        f"- **Data Source:** Philippine Statistics Authority (PSA) National Retail Prices",
        f"- **Coverage:** {cov_start} – {cov_end} ({prices_df['Commodity'].nunique()} commodities, {len(prices_df):,} records)",
        f"- **Priority Window:** {window_desc}",
        f"- **Active Weights:** Overall Increase {w_ov * 100:.0f}% · Recent 3M {w_rec * 100:.0f}% · Volatility CV {w_var * 100:.0f}%",
        "",
    ]

    if basket_meta:
        yoy_txt = (
            f"{basket_meta['latest_yoy_pct']:+.2f}% YoY"
            if basket_meta.get("latest_yoy_pct") is not None
            else "N/A"
        )
        lines.extend(
            [
                "## 1. Household Food Basket Snapshot",
                "",
                f"- **Equal-Unit Basket ({basket_meta['commodity_count']} commodities, 1 unit each):** "
                f"{format_php(basket_meta['latest_cost'])} as of {basket_meta['end_period']} "
                f"(up from {format_php(basket_meta['start_cost'])} in {basket_meta['start_period']})",
                f"- **Cumulative Basket Change:** {basket_meta['total_change_pct']:+.2f}% ({basket_meta['cost_diff']:+,.2f} PHP)",
                f"- **Latest Year-over-Year Change:** {yoy_txt}",
                "",
            ]
        )

    lines.extend(["## 2. Monitoring Priority Watchlist", ""])
    if not priorities_df.empty:
        lines.append("| Rank | Commodity | Priority Score | Overall Change | Recent 3M | Volatility (CV) |")
        lines.append("|---:|---|---:|---:|---:|---:|")
        for _, row in priorities_df.iterrows():
            lines.append(
                f"| #{int(row['Priority Rank'])} | {row['Commodity']} | "
                f"{float(row['Monitoring Priority Score']):.2f} | "
                f"{float(row.get('Overall Price Change (%)', 0)):+.2f}% | "
                f"{float(row.get('Recent 3-Month Change (%)', 0)):+.2f}% | "
                f"{float(row.get('Price Variability CV (%)', 0)):.2f}% |"
            )
    else:
        lines.append("_No priority data available._")
    lines.append("")

    # Recent anomalies
    lines.extend(["## 3. Recent Price Spike Alerts (Last 12 Months)", ""])
    if not anomalies_df.empty:
        max_p = prices_df["Period"].max()
        cutoff = max_p - pd.DateOffset(months=12)
        recent_spikes = anomalies_df[
            (anomalies_df["Is Spike"]) & (anomalies_df["Period"] >= cutoff)
        ].sort_values("Period", ascending=False)

        if not recent_spikes.empty:
            lines.append("| Month | Commodity | Retail Price | MoM Change | Severity | Trigger |")
            lines.append("|---|---|---:|---:|---|---|")
            for _, row in recent_spikes.head(15).iterrows():
                lines.append(
                    f"| {row['Period'].strftime('%b %Y')} | {row['Commodity']} | "
                    f"{format_php(row['Retail Price'])} | {float(row['MoM Change (%)']):+.1f}% | "
                    f"{row['Severity']} | {row['Trigger Reason']} |"
                )
        else:
            lines.append("_No abnormal price spikes detected in the latest 12 months under current thresholds._")
    else:
        lines.append("_No anomaly analysis available._")
    lines.append("")

    # Next-month forecasts across all commodities
    lines.extend(["## 4. Next-Month Forecast Summary (3M SMA vs. EWMA)", ""])
    lines.append("| Commodity | Latest Price | Forecast Month | 3M SMA Est. | EWMA Est. | Best Backtest MAPE |")
    lines.append("|---|---:|---|---:|---:|---:|")
    for comm in sorted(prices_df["Commodity"].unique()):
        suite = compute_forecast_suite(prices_df, comm)
        if suite is None:
            continue
        sma_est = suite.models["3M SMA"]["next_forecast"] if "3M SMA" in suite.models else None
        ewma_est = suite.models["EWMA"]["next_forecast"] if "EWMA" in suite.models else None
        best = suite.models[suite.best_model_key]
        lines.append(
            f"| {comm} | {format_php(suite.latest_actual)} | "
            f"{suite.forecast_month.strftime('%b %Y')} | "
            f"{format_php(sma_est)} | {format_php(ewma_est)} | "
            f"{best['mape']:.2f}% ({best['key']}) |"
        )

    lines.extend(
        [
            "",
            "---",
            "_Disclaimer: Monitoring priority scores, spike alerts, and statistical forecasts are analytical "
            "decision-support outputs derived from PSA historical retail prices. They are not official government "
            "classifications or guaranteed future market prices._",
            "",
        ]
    )
    return "\n".join(lines)


def get_category(commodity: str) -> str:
    """Return Philippine market food-group category for a commodity."""
    return COMMODITY_CATEGORIES.get(str(commodity), "Other / Imported")


def compute_category_summary(priorities_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate average priority score, inflation %, and top mover by food category."""
    if priorities_df.empty or "Commodity" not in priorities_df.columns:
        return pd.DataFrame()

    df = priorities_df.copy()
    df["Category"] = df["Commodity"].apply(get_category)

    rows = []
    for cat, grp in df.groupby("Category"):
        top_row = grp.sort_values("Monitoring Priority Score", ascending=False).iloc[0]
        rows.append(
            {
                "Category": cat,
                "Items": len(grp),
                "Avg Priority Score": round(float(grp["Monitoring Priority Score"].mean()), 2),
                "Avg Overall Change (%)": round(
                    float(grp["Overall Price Change (%)"].mean())
                    if "Overall Price Change (%)" in grp.columns
                    else 0.0,
                    2,
                ),
                "Avg Volatility CV (%)": round(
                    float(grp["Price Variability CV (%)"].mean())
                    if "Price Variability CV (%)" in grp.columns
                    else 0.0,
                    2,
                ),
                "Top Priority Item": str(top_row["Commodity"]),
                "Top Score": round(float(top_row["Monitoring Priority Score"]), 2),
            }
        )

    return pd.DataFrame(rows).sort_values("Avg Priority Score", ascending=False).reset_index(drop=True)


def compute_price_correlation(
    prices_df: pd.DataFrame,
    start_date=None,
    end_date=None,
) -> pd.DataFrame:
    """Compute pairwise Pearson correlation matrix of monthly retail prices across commodities."""
    sub = prices_df.dropna(subset=["Retail Price"]).copy()
    if start_date is not None:
        sub = sub[sub["Period"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sub = sub[sub["Period"] <= pd.Timestamp(end_date)]

    if sub.empty:
        return pd.DataFrame()

    pivot = sub.pivot_table(
        index="Period",
        columns="Commodity",
        values="Retail Price",
        aggfunc="mean",
    ).sort_index()

    if pivot.shape[1] < 2 or len(pivot) < 4:
        return pd.DataFrame()

    return pivot.corr(min_periods=6).round(2)


def compute_commodity_sparklines(
    prices_df: pd.DataFrame,
    start_date=None,
    end_date=None,
) -> tuple[dict[str, list[float]], dict[str, float]]:
    """Build per-commodity sparkline series lists and latest prices for inline table charts."""
    sub = prices_df.dropna(subset=["Retail Price"]).copy()
    if start_date is not None:
        sub = sub[sub["Period"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sub = sub[sub["Period"] <= pd.Timestamp(end_date)]

    sparklines: dict[str, list[float]] = {}
    latest_prices: dict[str, float] = {}

    for comm, grp in sub.groupby("Commodity"):
        g = grp.sort_values("Period")
        vals = [round(float(v), 2) for v in g["Retail Price"].tolist()]
        if vals:
            sparklines[str(comm)] = vals
            latest_prices[str(comm)] = vals[-1]

    return sparklines, latest_prices


def get_default_palengke_quantities(commodities: list[str]) -> dict[str, float]:
    """Return default weekly Filipino household basket kg quantities for all active commodities."""
    return {
        c: float(DEFAULT_PALENGKE_BASKET.get(c, 0.5))
        for c in commodities
    }


def compute_palengke_budget(
    prices_df: pd.DataFrame,
    quantities: dict[str, float],
    start_date=None,
    end_date=None,
    daily_min_wage: float = 645.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute custom Filipino household Palengke weekly/monthly food cost impact.

    Returns (history_df, item_breakdown_df, summary_dict).
    """
    active_qty = {c: float(q) for c, q in quantities.items() if float(q) > 0}
    if not active_qty:
        return pd.DataFrame(), pd.DataFrame(), {}

    sub = prices_df[prices_df["Commodity"].isin(active_qty.keys())].dropna(subset=["Retail Price"]).copy()
    if start_date is not None:
        sub = sub[sub["Period"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        sub = sub[sub["Period"] <= pd.Timestamp(end_date)]

    if sub.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    pivot = sub.pivot_table(
        index="Period",
        columns="Commodity",
        values="Retail Price",
        aggfunc="mean",
    ).sort_index()

    valid_cols = [c for c in active_qty if c in pivot.columns]
    complete = pivot[valid_cols].dropna(how="any")
    if complete.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    qty_series = pd.Series({c: active_qty[c] for c in valid_cols})
    weekly_series = complete.mul(qty_series, axis=1).sum(axis=1)

    history_df = pd.DataFrame(
        {
            "Period": complete.index,
            "Weekly Cost": weekly_series.values,
            "Monthly Cost": (weekly_series * 4.33).values,
        }
    )

    first_row = complete.iloc[0]
    latest_row = complete.iloc[-1]
    start_weekly = float(weekly_series.iloc[0])
    latest_weekly = float(weekly_series.iloc[-1])
    start_monthly = start_weekly * 4.33
    latest_monthly = latest_weekly * 4.33
    extra_monthly = latest_monthly - start_monthly
    pct_change = ((latest_weekly - start_weekly) / start_weekly) * 100.0 if start_weekly > 0 else 0.0

    monthly_wage = max(float(daily_min_wage) * 22.0, 1.0)
    wage_share_pct = (latest_monthly / monthly_wage) * 100.0

    breakdown_rows = []
    for comm in valid_cols:
        q = float(active_qty[comm])
        p0 = float(first_row[comm])
        p1 = float(latest_row[comm])
        w0, w1 = p0 * q, p1 * q
        m0, m1 = w0 * 4.33, w1 * 4.33
        breakdown_rows.append(
            {
                "Commodity": comm,
                "Category": get_category(comm),
                "Qty (kg/wk)": round(q, 2),
                "Start Price (₱)": round(p0, 2),
                "Latest Price (₱)": round(p1, 2),
                "Weekly Cost (₱)": round(w1, 2),
                "Monthly Cost (₱)": round(m1, 2),
                "Monthly Impact (₱)": round(m1 - m0, 2),
            }
        )

    breakdown_df = pd.DataFrame(breakdown_rows).sort_values(
        "Monthly Impact (₱)", ascending=False
    ).reset_index(drop=True)

    summary = {
        "start_period": complete.index[0].strftime("%b %Y"),
        "end_period": complete.index[-1].strftime("%b %Y"),
        "item_count": len(valid_cols),
        "total_kg_week": float(qty_series.sum()),
        "start_weekly": start_weekly,
        "latest_weekly": latest_weekly,
        "weekly_diff": latest_weekly - start_weekly,
        "start_monthly": start_monthly,
        "latest_monthly": latest_monthly,
        "extra_monthly": extra_monthly,
        "pct_change": pct_change,
        "daily_min_wage": float(daily_min_wage),
        "monthly_wage": monthly_wage,
        "wage_share_pct": wage_share_pct,
        "top_driver": str(breakdown_df.iloc[0]["Commodity"]) if not breakdown_df.empty else "N/A",
        "top_driver_impact": float(breakdown_df.iloc[0]["Monthly Impact (₱)"]) if not breakdown_df.empty else 0.0,
    }
    return history_df, breakdown_df, summary


def get_default_srp_targets(prices_df: pd.DataFrame) -> dict[str, float]:
    """Return sensible default SRP ceiling targets (₱/kg) for all active commodities."""
    targets: dict[str, float] = {}
    for comm, grp in prices_df.dropna(subset=["Retail Price"]).groupby("Commodity"):
        c = str(comm)
        if c in DEFAULT_SRP_TARGETS:
            targets[c] = float(DEFAULT_SRP_TARGETS[c])
        else:
            med = float(grp["Retail Price"].median())
            targets[c] = round(med * 1.10, 0)
    return dict(sorted(targets.items()))


def evaluate_srp_watchlist(
    prices_df: pd.DataFrame,
    targets: dict[str, float],
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Compare each commodity's latest PSA retail price against its custom target ceiling."""
    rows = []
    counts = {"Breached": 0, "Near Ceiling": 0, "Within Target": 0}

    for comm, grp in prices_df.dropna(subset=["Retail Price"]).groupby("Commodity"):
        c = str(comm)
        g = grp.sort_values("Period")
        latest_p = float(g.iloc[-1]["Retail Price"])
        latest_dt = g.iloc[-1]["Period"].strftime("%b %Y")
        target = float(targets.get(c, round(latest_p * 1.05, 0)))

        gap_php = latest_p - target
        gap_pct = ((latest_p - target) / target) * 100.0 if target > 0 else 0.0

        if latest_p > target:
            status = "Breached"
        elif gap_pct >= -3.0:
            status = "Near Ceiling"
        else:
            status = "Within Target"
        counts[status] += 1

        rows.append(
            {
                "Commodity": c,
                "Category": get_category(c),
                "Latest Month": latest_dt,
                "Latest Price (₱)": round(latest_p, 2),
                "Target Ceiling (₱)": round(target, 2),
                "Gap (₱)": round(gap_php, 2),
                "Gap (%)": round(gap_pct, 2),
                "Status": status,
            }
        )

    order_map = {"Breached": 0, "Near Ceiling": 1, "Within Target": 2}
    df = pd.DataFrame(rows)
    if not df.empty:
        df["_ord"] = df["Status"].map(order_map)
        df = df.sort_values(["_ord", "Gap (%)"], ascending=[True, False]).drop(columns=["_ord"]).reset_index(drop=True)
    return df, counts


def build_executive_report_html(
    priorities_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    anomalies_df: pd.DataFrame,
    basket_meta: dict[str, Any],
    category_df: pd.DataFrame,
    weights: tuple[float, float, float],
    window_desc: str,
    preview_active: bool,
) -> str:
    """Build a self-contained, print-ready white HTML executive report (save as PDF via Ctrl+P)."""
    esc = lambda v: _html.escape("" if v is None else str(v))
    w_ov, w_rec, w_var = normalize_weights(*weights)
    mode_lbl = "Session Preview (Merged CSV)" if preview_active else "Saved PSA Baseline Dataset"
    cov_start = prices_df["Period"].min().strftime("%B %Y")
    cov_end = prices_df["Period"].max().strftime("%B %Y")
    generated_str = datetime.now().strftime("%B %d, %Y")

    def _tier_pill(score: float) -> str:
        if score >= 60:
            return '<span class="pill pill-high">High Priority</span>'
        if score >= 30:
            return '<span class="pill pill-elevated">Elevated Watch</span>'
        return '<span class="pill pill-routine">Routine</span>'

    # Priority rows
    pri_rows_html = []
    if not priorities_df.empty:
        for _, r in priorities_df.iterrows():
            sc = float(r["Monitoring Priority Score"])
            pri_rows_html.append(
                "<tr>"
                f"<td class='num'>#{int(r['Priority Rank'])}</td>"
                f"<td><strong>{esc(r['Commodity'])}</strong><div class='sub'>{esc(get_category(r['Commodity']))}</div></td>"
                f"<td>{_tier_pill(sc)}</td>"
                f"<td class='num'><strong>{sc:.2f}</strong></td>"
                f"<td class='num'>{float(r.get('Overall Price Change (%)', 0)):+.2f}%</td>"
                f"<td class='num'>{float(r.get('Recent 3-Month Change (%)', 0)):+.2f}%</td>"
                f"<td class='num'>{float(r.get('Price Variability CV (%)', 0)):.2f}%</td>"
                "</tr>"
            )

    # Category rows
    cat_rows_html = []
    if not category_df.empty:
        for _, r in category_df.iterrows():
            cat_rows_html.append(
                "<tr>"
                f"<td><strong>{esc(r['Category'])}</strong></td>"
                f"<td class='num'>{int(r['Items'])}</td>"
                f"<td class='num'>{float(r['Avg Priority Score']):.2f}</td>"
                f"<td class='num'>{float(r['Avg Overall Change (%)']):+.2f}%</td>"
                f"<td class='num'>{float(r['Avg Volatility CV (%)']):.2f}%</td>"
                f"<td>{esc(r['Top Priority Item'])}</td>"
                "</tr>"
            )

    # Recent spikes
    spike_rows_html = []
    if not anomalies_df.empty:
        max_p = prices_df["Period"].max()
        cutoff = max_p - pd.DateOffset(months=12)
        recent = anomalies_df[(anomalies_df["Is Spike"]) & (anomalies_df["Period"] >= cutoff)].sort_values(
            "Period", ascending=False
        )
        for _, r in recent.head(12).iterrows():
            sev_cls = "pill-high" if r["Severity"] == "Critical" else "pill-elevated"
            spike_rows_html.append(
                "<tr>"
                f"<td>{esc(r['Period'].strftime('%b %Y'))}</td>"
                f"<td><strong>{esc(r['Commodity'])}</strong></td>"
                f"<td class='num'>{esc(format_php(r['Retail Price']))}</td>"
                f"<td class='num'>{float(r['MoM Change (%)']):+.1f}%</td>"
                f"<td><span class='pill {sev_cls}'>{esc(r['Severity'])}</span></td>"
                f"<td>{esc(r['Trigger Reason'])}</td>"
                "</tr>"
            )

    # Forecasts
    fc_rows_html = []
    for comm in sorted(prices_df["Commodity"].unique()):
        suite = compute_forecast_suite(prices_df, comm)
        if suite is None:
            continue
        sma_est = suite.models["3M SMA"]["next_forecast"] if "3M SMA" in suite.models else None
        ewma_est = suite.models["EWMA"]["next_forecast"] if "EWMA" in suite.models else None
        best = suite.models[suite.best_model_key]
        fc_rows_html.append(
            "<tr>"
            f"<td><strong>{esc(comm)}</strong></td>"
            f"<td class='num'>{esc(format_php(suite.latest_actual))}</td>"
            f"<td>{esc(suite.forecast_month.strftime('%b %Y'))}</td>"
            f"<td class='num'>{esc(format_php(sma_est))}</td>"
            f"<td class='num'>{esc(format_php(ewma_est))}</td>"
            f"<td class='num'>{best['mape']:.2f}% ({esc(best['key'])})</td>"
            "</tr>"
        )

    top_watch = (
        f"{priorities_df.iloc[0]['Commodity']} ({float(priorities_df.iloc[0]['Monitoring Priority Score']):.2f})"
        if not priorities_df.empty
        else "N/A"
    )
    basket_cost_str = format_php(basket_meta.get("latest_cost")) if basket_meta else "N/A"
    basket_chg_str = f"{basket_meta['total_change_pct']:+.2f}%" if basket_meta else "N/A"
    basket_yoy_str = (
        f"{basket_meta['latest_yoy_pct']:+.2f}% YoY"
        if basket_meta and basket_meta.get("latest_yoy_pct") is not None
        else "N/A"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Philippine Food Commodity Price Monitoring — Executive Report</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
    background: #F8FAFC;
    margin: 0;
    padding: 32px 24px;
    line-height: 1.5;
  }}
  .sheet {{
    max-width: 980px;
    margin: 0 auto;
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 36px 40px;
    box-shadow: 0 4px 18px rgba(15, 23, 42, 0.05);
  }}
  .top-bar {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    border-bottom: 2px solid #16A34A;
    padding-bottom: 18px;
    margin-bottom: 24px;
  }}
  .kicker {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #15803D;
    margin-bottom: 4px;
  }}
  h1 {{ font-size: 24px; margin: 0 0 6px 0; letter-spacing: -0.025em; }}
  .meta {{ font-size: 12.5px; color: #475569; }}
  .print-btn {{
    background: #16A34A;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    padding: 9px 16px;
    font-family: inherit;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    white-space: nowrap;
  }}
  .kpi-row {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 26px;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 13px 15px;
  }}
  .kpi-label {{ font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; }}
  .kpi-val {{ font-size: 18px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 11.5px; color: #475569; margin-top: 2px; }}
  h2 {{
    font-size: 15.5px;
    margin: 26px 0 10px 0;
    padding-bottom: 6px;
    border-bottom: 1px solid #E2E8F0;
    letter-spacing: -0.015em;
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 12px; }}
  th {{
    text-align: left;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    background: #F8FAFC;
    padding: 9px 10px;
    border-bottom: 1px solid #CBD5E1;
  }}
  td {{ padding: 8px 10px; border-bottom: 1px solid #EEF2F6; vertical-align: middle; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  th.num {{ text-align: right; }}
  .sub {{ font-size: 11px; color: #64748B; }}
  .pill {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
  }}
  .pill-high {{ background: #FFF1F2; color: #BE123C; border: 1px solid #FECDD3; }}
  .pill-elevated {{ background: #FFFBEB; color: #B45309; border: 1px solid #FDE68A; }}
  .pill-routine {{ background: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; }}
  .footer {{
    margin-top: 28px;
    padding-top: 14px;
    border-top: 1px solid #E2E8F0;
    font-size: 11.5px;
    color: #64748B;
  }}
  @media print {{
    body {{ background: #FFFFFF; padding: 0; }}
    .sheet {{ border: none; box-shadow: none; padding: 0; max-width: 100%; }}
    .print-btn {{ display: none; }}
    h2 {{ page-break-after: avoid; }}
    tr {{ page-break-inside: avoid; }}
  }}
</style>
</head>
<body>
  <div class="sheet">
    <div class="top-bar">
      <div>
        <div class="kicker">Philippine Food Commodity Price Monitoring DSS</div>
        <h1>Executive Monitoring &amp; Forecast Report</h1>
        <div class="meta">
          Generated {esc(generated_str)} &middot; Source: Philippine Statistics Authority (PSA) &middot;
          Coverage: {esc(cov_start)} &ndash; {esc(cov_end)} &middot; Mode: {esc(mode_lbl)}<br/>
          Priority Window: {esc(window_desc)} &middot;
          Weights: {w_ov * 100:.0f}% Overall / {w_rec * 100:.0f}% Recent 3M / {w_var * 100:.0f}% Volatility
        </div>
      </div>
      <button class="print-btn" onclick="window.print()">Print / Save PDF</button>
    </div>

    <div class="kpi-row">
      <div class="kpi">
        <div class="kpi-label">Top Priority Watch</div>
        <div class="kpi-val">{esc(top_watch)}</div>
        <div class="kpi-sub">Highest composite urgency</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Equal-Unit Basket</div>
        <div class="kpi-val">{esc(basket_cost_str)}</div>
        <div class="kpi-sub">{esc(basket_chg_str)} cumulative ({esc(basket_yoy_str)})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Monitored Coverage</div>
        <div class="kpi-val">{prices_df['Commodity'].nunique()} items</div>
        <div class="kpi-sub">{len(prices_df):,} PSA monthly observations</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Recent Spikes (12M)</div>
        <div class="kpi-val">{len(spike_rows_html)}</div>
        <div class="kpi-sub">Abnormal upward jumps flagged</div>
      </div>
    </div>

    <h2>1. Monitoring Priority Watchlist</h2>
    <table>
      <thead>
        <tr>
          <th class="num">Rank</th>
          <th>Commodity</th>
          <th>Tier</th>
          <th class="num">Score</th>
          <th class="num">Overall</th>
          <th class="num">Recent 3M</th>
          <th class="num">CV</th>
        </tr>
      </thead>
      <tbody>{''.join(pri_rows_html)}</tbody>
    </table>

    <h2>2. Food Group Category Breakdown</h2>
    <table>
      <thead>
        <tr>
          <th>Category</th>
          <th class="num">Items</th>
          <th class="num">Avg Score</th>
          <th class="num">Avg Overall Change</th>
          <th class="num">Avg CV</th>
          <th>Highest-Priority Item</th>
        </tr>
      </thead>
      <tbody>{''.join(cat_rows_html)}</tbody>
    </table>

    <h2>3. Recent Price Spike Alerts (Latest 12 Months)</h2>
    {"<table><thead><tr><th>Month</th><th>Commodity</th><th class='num'>Price</th><th class='num'>MoM</th><th>Severity</th><th>Trigger</th></tr></thead><tbody>" + ''.join(spike_rows_html) + "</tbody></table>" if spike_rows_html else "<p class='meta'>No abnormal upward price spikes detected in the latest 12 months.</p>"}

    <h2>4. Next-Month Forecast Summary (3M SMA vs. EWMA)</h2>
    <table>
      <thead>
        <tr>
          <th>Commodity</th>
          <th class="num">Latest Price</th>
          <th>Forecast Month</th>
          <th class="num">3M SMA Est.</th>
          <th class="num">EWMA Est.</th>
          <th class="num">Best Backtest MAPE</th>
        </tr>
      </thead>
      <tbody>{''.join(fc_rows_html)}</tbody>
    </table>

    <div class="footer">
      <strong>Responsible Use Disclaimer:</strong> Monitoring priority scores, price spike alerts, and statistical forecasts
      are analytical decision-support outputs derived from Philippine Statistics Authority (PSA) national retail price
      observations. They are not official government classifications or guaranteed future market prices.
    </div>
  </div>
</body>
</html>"""

