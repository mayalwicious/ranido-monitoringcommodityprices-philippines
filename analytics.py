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
