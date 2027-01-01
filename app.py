"""Philippine Food Commodity Price Monitoring Decision Support System (DSS)."""

from __future__ import annotations

import importlib
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as _analytics_mod
import ui_components as _ui_components_mod

# Ensure Streamlit Cloud hot-reloads pick up updated local helper modules
for _local_mod in (_analytics_mod, _ui_components_mod):
    _mod_path = getattr(_local_mod, "__file__", None)
    if _mod_path and Path(_mod_path).exists():
        _mtime = Path(_mod_path).stat().st_mtime
        if getattr(_local_mod, "_loaded_mtime", None) != _mtime:
            importlib.reload(_local_mod)
            _local_mod._loaded_mtime = _mtime

from analytics import (
    DEFAULT_WEIGHTS,
    MONTH_NAMES,
    ForecastSuite,
    build_executive_brief_markdown,
    compute_basket_index,
    compute_forecast_suite,
    compute_priority_table,
    compute_seasonality,
    detect_price_anomalies,
    format_php,
    get_unit_label,
    normalize_weights,
)
from csv_matcher import (
    build_sample_long_csv,
    compare_datasets,
    has_original_backup,
    merge_datasets,
    parse_uploaded_csv,
    recalculate_indicators_and_priorities,
    restore_original_backup,
    save_merged_dataset_permanently,
)
from ui_components import (
    COMPARISON_SERIES_COLORS,
    FONT_FAMILY,
    PALETTE,
    apply_saas_chart_theme,
    inject_styles,
    priority_tier,
    render_callout,
    render_commodity_bar,
    render_footer,
    render_kpi_row,
    render_market_pulse,
    render_page_header,
    render_priority_assessment_card,
    render_recommendations_card,
    render_section_header,
    render_sidebar_brand,
    render_sidebar_rank_card,
    render_sidebar_section_label,
    render_sidebar_status,
    render_step_header,
    render_weights_active_banner,
)

# -----------------------------------------
# PAGE CONFIGURATION & THEME
# -----------------------------------------

st.set_page_config(
    page_title="Philippine Food Commodity Price Monitor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


# -----------------------------------------
# DATA LOADING & SESSION STATE
# -----------------------------------------


@st.cache_data
def load_data():
    prices = pd.read_csv("food_commodity_prices_clean.csv")
    indicators = pd.read_csv("commodity_indicators.csv")
    priorities = pd.read_csv("commodity_priority_results.csv")

    prices["Period"] = pd.to_datetime(prices["Period"])
    prices["Geolocation"] = (
        prices["Geolocation"].astype(str).str.strip().str.title()
    )
    prices["Retail Price"] = pd.to_numeric(
        prices["Retail Price"], errors="coerce"
    )

    return prices, indicators, priorities


try:
    base_prices, base_indicators, base_priorities = load_data()
except FileNotFoundError as error:
    st.error(f"Required data file not found: {error}")
    st.stop()

# Initialize What-If weight session defaults
if "w_overall" not in st.session_state:
    st.session_state["w_overall"] = DEFAULT_WEIGHTS[0]
if "w_recent" not in st.session_state:
    st.session_state["w_recent"] = DEFAULT_WEIGHTS[1]
if "w_variability" not in st.session_state:
    st.session_state["w_variability"] = DEFAULT_WEIGHTS[2]
if "spike_mom_threshold" not in st.session_state:
    st.session_state["spike_mom_threshold"] = 15.0


# Determine active dataset (saved on disk vs. temporary session preview)
preview_active = bool(st.session_state.get("preview_active", False))

if preview_active:
    prices = st.session_state["preview_prices"].copy()
    indicators = st.session_state["preview_indicators"].copy()
    raw_priorities = st.session_state["preview_priorities"].copy()
else:
    prices = base_prices.copy()
    indicators = base_indicators.copy()
    raw_priorities = base_priorities.copy()


def _reset_session_preview() -> None:
    for key in (
        "preview_active",
        "preview_prices",
        "preview_indicators",
        "preview_priorities",
        "preview_period_note",
        "preview_summary_text",
    ):
        st.session_state.pop(key, None)


def _reset_weights() -> None:
    st.session_state["w_overall"] = DEFAULT_WEIGHTS[0]
    st.session_state["w_recent"] = DEFAULT_WEIGHTS[1]
    st.session_state["w_variability"] = DEFAULT_WEIGHTS[2]


# -----------------------------------------
# CHART BUILDERS
# -----------------------------------------


def _build_market_pulse_cards(
    priorities_df: pd.DataFrame,
    prices_df: pd.DataFrame,
    recent_spikes_count: int,
) -> list[dict[str, str]]:
    cards: list[dict[str, str]] = []

    if not priorities_df.empty and "Monitoring Priority Score" in priorities_df.columns:
        top_row = priorities_df.sort_values(
            "Monitoring Priority Score", ascending=False
        ).iloc[0]
        top_score = float(top_row["Monitoring Priority Score"])
        tier_label, _, _ = priority_tier(top_score)
        cards.append(
            {
                "label": "Top Priority Watch",
                "headline": str(top_row["Commodity"]),
                "sub": f"Score {top_score:.2f} · {tier_label}",
                "tone": "alert" if top_score >= 60 else ("ochre" if top_score >= 30 else "emerald"),
            }
        )
    else:
        cards.append({"label": "Top Priority Watch", "headline": "Unavailable", "sub": "No data", "tone": ""})

    if not priorities_df.empty and "Overall Price Change (%)" in priorities_df.columns:
        climber = priorities_df.sort_values("Overall Price Change (%)", ascending=False).iloc[0]
        climber_pct = float(climber["Overall Price Change (%)"])
        cards.append(
            {
                "label": "Largest Long-Term Surge",
                "headline": str(climber["Commodity"]),
                "sub": f"{climber_pct:+.1f}% overall change",
                "tone": "alert" if climber_pct > 0 else "emerald",
            }
        )
    else:
        cards.append({"label": "Largest Long-Term Surge", "headline": "Unavailable", "sub": "No data", "tone": ""})

    if not priorities_df.empty and "Price Variability CV (%)" in priorities_df.columns:
        volatile = priorities_df.sort_values("Price Variability CV (%)", ascending=False).iloc[0]
        vol_cv = float(volatile["Price Variability CV (%)"])
        cards.append(
            {
                "label": "Highest Price Volatility",
                "headline": str(volatile["Commodity"]),
                "sub": f"{vol_cv:.1f}% CV across basket",
                "tone": "ochre",
            }
        )
    else:
        cards.append({"label": "Highest Price Volatility", "headline": "Unavailable", "sub": "No data", "tone": ""})

    cards.append(
        {
            "label": "Recent Spike Alerts (12M)",
            "headline": f"{recent_spikes_count} Flagged Event{'s' if recent_spikes_count != 1 else ''}",
            "sub": f"Across {prices_df['Commodity'].nunique()} monitored commodities",
            "tone": "alert" if recent_spikes_count >= 5 else ("ochre" if recent_spikes_count > 0 else "emerald"),
        }
    )

    return cards


def _build_trend_chart(
    prices_df: pd.DataFrame,
    selected_commodity: str,
    start_date,
    end_date,
    compare_commodities: list[str],
    indexed_mode: bool,
    commodity_spikes: pd.DataFrame | None = None,
    show_spikes: bool = True,
) -> go.Figure:
    fig = go.Figure()
    unit_lbl = get_unit_label(selected_commodity)

    primary_df = prices_df[
        (prices_df["Commodity"] == selected_commodity)
        & (prices_df["Period"] >= pd.Timestamp(start_date))
        & (prices_df["Period"] <= pd.Timestamp(end_date))
    ].sort_values("Period")

    if not compare_commodities:
        fig.add_trace(
            go.Scatter(
                x=primary_df["Period"],
                y=primary_df["Retail Price"],
                mode="lines+markers",
                name=selected_commodity,
                line=dict(color=PALETTE["blue"], width=2.5),
                marker=dict(
                    size=5,
                    color=PALETTE["blue"],
                    line=dict(color="#0F172A", width=1.2),
                ),
                fill="tozeroy",
                fillcolor=PALETTE["blue_fill"],
                hovertemplate="<b>%{x|%b %Y}</b><br>Retail Price: ₱%{y:,.2f}<extra></extra>",
            )
        )

        avg_val = primary_df["Retail Price"].mean()
        if pd.notna(avg_val):
            fig.add_hline(
                y=avg_val,
                line_dash="dot",
                line_width=1.4,
                line_color=PALETTE["ink_muted"],
                annotation_text=f" Period Avg: ₱{avg_val:,.2f} ",
                annotation_position="top left",
                annotation_bgcolor="rgba(15,23,42,0.88)",
                annotation_font=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_secondary"]),
            )

        if len(primary_df) >= 3:
            peak_row = primary_df.loc[primary_df["Retail Price"].idxmax()]
            low_row = primary_df.loc[primary_df["Retail Price"].idxmin()]

            fig.add_trace(
                go.Scatter(
                    x=[peak_row["Period"]],
                    y=[peak_row["Retail Price"]],
                    mode="markers+text",
                    name="Peak",
                    text=[f"Peak ₱{peak_row['Retail Price']:,.2f}"],
                    textposition="top center",
                    textfont=dict(family=FONT_FAMILY, size=11, color=PALETTE["rose"]),
                    marker=dict(
                        symbol="diamond",
                        size=9.5,
                        color=PALETTE["rose"],
                        line=dict(color="#0F172A", width=1.8),
                    ),
                    hovertemplate="<b>Period Peak (%{x|%b %Y})</b><br>₱%{y:,.2f}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[low_row["Period"]],
                    y=[low_row["Retail Price"]],
                    mode="markers+text",
                    name="Low",
                    text=[f"Low ₱{low_row['Retail Price']:,.2f}"],
                    textposition="bottom center",
                    textfont=dict(family=FONT_FAMILY, size=11, color=PALETTE["emerald"]),
                    marker=dict(
                        symbol="circle",
                        size=9,
                        color=PALETTE["emerald"],
                        line=dict(color="#0F172A", width=1.8),
                    ),
                    hovertemplate="<b>Period Low (%{x|%b %Y})</b><br>₱%{y:,.2f}<extra></extra>",
                )
            )

        if show_spikes and commodity_spikes is not None and not commodity_spikes.empty:
            fig.add_trace(
                go.Scatter(
                    x=commodity_spikes["Period"],
                    y=commodity_spikes["Retail Price"],
                    mode="markers",
                    name="Price Spike",
                    marker=dict(
                        symbol="triangle-up",
                        size=11,
                        color=PALETTE["amber"],
                        line=dict(color="#0F172A", width=1.5),
                    ),
                    customdata=commodity_spikes["Trigger Reason"],
                    hovertemplate=(
                        "<b>Spike Alert (%{x|%b %Y})</b><br>"
                        "Price: ₱%{y:,.2f}<br>"
                        "%{customdata}<extra></extra>"
                    ),
                )
            )

        y_min = float(primary_df["Retail Price"].min())
        y_max = float(primary_df["Retail Price"].max())
        y_span = max(y_max - y_min, y_max * 0.1, 1.0)
        fig.update_yaxes(
            range=[max(0.0, y_min - y_span * 0.22), y_max + y_span * 0.22],
            tickprefix="₱",
        )

        yaxis_label = f"Retail Price ({unit_lbl})"
        chart_title = "Monthly Retail Price Trend"
    else:
        all_selected = [selected_commodity] + compare_commodities
        series_colors = [PALETTE["blue"]] + COMPARISON_SERIES_COLORS

        for idx, comm in enumerate(all_selected):
            sub = prices_df[
                (prices_df["Commodity"] == comm)
                & (prices_df["Period"] >= pd.Timestamp(start_date))
                & (prices_df["Period"] <= pd.Timestamp(end_date))
            ].sort_values("Period")

            if sub.empty:
                continue

            y_vals = sub["Retail Price"].copy()
            if indexed_mode:
                base_val = y_vals.dropna().iloc[0] if not y_vals.dropna().empty else None
                if base_val and base_val != 0:
                    y_vals = (y_vals / base_val) * 100.0
                hover_tpl = "<b>" + comm + "</b>: %{y:.1f} (idx)<extra></extra>"
            else:
                hover_tpl = "<b>" + comm + "</b>: ₱%{y:,.2f}<extra></extra>"

            is_primary = idx == 0
            fig.add_trace(
                go.Scatter(
                    x=sub["Period"],
                    y=y_vals,
                    mode="lines+markers" if is_primary else "lines",
                    name=comm,
                    line=dict(
                        color=series_colors[idx % len(series_colors)],
                        width=2.6 if is_primary else 2.0,
                    ),
                    marker=dict(size=5) if is_primary else None,
                    hovertemplate=hover_tpl,
                )
            )

        if indexed_mode:
            fig.add_hline(
                y=100,
                line_dash="dot",
                line_width=1.2,
                line_color=PALETTE["ink_muted"],
                annotation_text=" Baseline = 100 ",
                annotation_position="bottom left",
                annotation_bgcolor="rgba(15,23,42,0.88)",
                annotation_font=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_secondary"]),
            )
            yaxis_label = "Indexed Price (Start = 100)"
            chart_title = "Indexed Peer Comparison"
        else:
            fig.update_yaxes(tickprefix="₱")
            yaxis_label = "Retail Price (₱/kg)"
            chart_title = "Retail Price Comparison"

    apply_saas_chart_theme(
        fig,
        title=chart_title,
        xaxis_title="Month",
        yaxis_title=yaxis_label,
        height=410,
        show_legend=True,
        margin=dict(l=80, r=30, t=98, b=62),
        legend_x=1.0,
        legend_xanchor="right",
    )

    fig.update_xaxes(
        rangeselector=dict(
            x=0.0,
            xanchor="left",
            y=1.03,
            yanchor="bottom",
            bgcolor="rgba(15, 23, 42, 0.85)",
            activecolor="rgba(56, 189, 248, 0.25)",
            bordercolor="rgba(148, 163, 184, 0.30)",
            borderwidth=1,
            font=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_primary"]),
            buttons=[
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
        )
    )
    return fig


def _build_seasonality_heatmap(pivot_df: pd.DataFrame, commodity: str) -> go.Figure:
    z_vals = pivot_df.values
    text_matrix = [
        [f"₱{v:,.0f}" if pd.notna(v) else "" for v in row]
        for row in z_vals
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=list(pivot_df.columns),
            y=[str(yr) for yr in pivot_df.index],
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(family=FONT_FAMILY, size=10.5, color="#F8FAFC"),
            colorscale=[
                [0.0, "#0F172A"],
                [0.32, "#0C4A6E"],
                [0.62, "#0284C7"],
                [0.82, "#D97706"],
                [1.0, "#E11D48"],
            ],
            hoverongaps=False,
            hovertemplate="<b>%{x} %{y}</b><br>Avg Price: ₱%{z:,.2f}<extra></extra>",
            colorbar=dict(
                title=dict(text="₱", font=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_muted"])),
                tickprefix="₱",
                thickness=12,
                len=0.85,
                tickfont=dict(family=FONT_FAMILY, size=10.5, color=PALETTE["ink_muted"]),
            ),
        )
    )

    apply_saas_chart_theme(
        fig,
        title=f"Monthly Price Heatmap — {commodity}",
        xaxis_title="Calendar Month",
        yaxis_title="Year",
        height=max(300, len(pivot_df) * 38 + 115),
        show_legend=False,
        margin=dict(l=64, r=36, t=68, b=58),
    )
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    fig.update_xaxes(showgrid=False)
    return fig


def _build_yoy_overlay_chart(pivot_df: pd.DataFrame, commodity: str) -> go.Figure:
    fig = go.Figure()
    years = list(pivot_df.index)
    latest_year = years[-1] if years else None
    prev_year = years[-2] if len(years) >= 2 else None

    muted_palette = ["#475569", "#64748B", "#94A3B8", "#0EA5E9", "#2DD4BF"]

    for idx, yr in enumerate(years):
        row_vals = pivot_df.loc[yr]
        if yr == latest_year:
            color, width, opacity = PALETTE["blue"], 2.8, 1.0
        elif yr == prev_year:
            color, width, opacity = PALETTE["emerald"], 2.2, 0.9
        else:
            color = muted_palette[idx % len(muted_palette)]
            width, opacity = 1.5, 0.65

        fig.add_trace(
            go.Scatter(
                x=MONTH_NAMES,
                y=row_vals.values,
                mode="lines+markers" if yr in (latest_year, prev_year) else "lines",
                name=str(yr),
                opacity=opacity,
                line=dict(color=color, width=width),
                marker=dict(size=5) if yr in (latest_year, prev_year) else None,
                hovertemplate=f"<b>{yr} %{{x}}</b>: ₱%{{y:,.2f}}<extra></extra>",
            )
        )

    apply_saas_chart_theme(
        fig,
        title=f"Year-over-Year Seasonal Overlay — {commodity}",
        xaxis_title="Calendar Month",
        yaxis_title=f"Retail Price ({get_unit_label(commodity)})",
        height=350,
        show_legend=True,
        margin=dict(l=80, r=28, t=92, b=58),
        legend_x=1.0,
        legend_xanchor="right",
    )
    fig.update_yaxes(tickprefix="₱")
    return fig


def _build_forecast_suite_chart(
    suite: ForecastSuite,
    commodity: str,
    view_mode: str,
    show_band: bool,
) -> go.Figure:
    fig = go.Figure()
    actual_x = suite.monthly_prices.index.to_timestamp()
    actual_y = suite.monthly_prices.values
    last_actual_ts = suite.monthly_prices.index[-1].to_timestamp()
    last_actual_val = suite.latest_actual
    next_ts = suite.forecast_month.to_timestamp()

    # Determine which primary model drives the ±MAE band
    if view_mode == "Compare 3M SMA vs EWMA":
        primary_key = suite.best_model_key if suite.best_model_key in ("3M SMA", "EWMA") else "3M SMA"
        keys_to_plot = [k for k in ("3M SMA", "EWMA") if k in suite.models]
    else:
        primary_key = view_mode if view_mode in suite.models else next(iter(suite.models))
        keys_to_plot = [primary_key]

    primary_model = suite.models[primary_key]

    # Optional shaded ±MAE historical confidence band
    if show_band:
        bt_s = primary_model["backtest"].dropna()
        mae = primary_model["mae"]
        band_x = list(bt_s.index.to_timestamp()) + [next_ts]
        band_mid = list(bt_s.values) + [primary_model["next_forecast"]]
        upper = [v + mae for v in band_mid]
        lower = [max(0.0, v - mae) for v in band_mid]

        fig.add_trace(
            go.Scatter(
                x=band_x + band_x[::-1],
                y=upper + lower[::-1],
                fill="toself",
                fillcolor="rgba(56, 189, 248, 0.13)",
                line=dict(color="rgba(0,0,0,0)"),
                name=f"±MAE Band ({primary_key}: ±₱{mae:,.2f})",
                hoverinfo="skip",
            )
        )

    # Actual series
    fig.add_trace(
        go.Scatter(
            x=actual_x,
            y=actual_y,
            mode="lines+markers",
            name="Actual Price",
            line=dict(color=PALETTE["blue"], width=2.4),
            marker=dict(size=4.2, color=PALETTE["blue"]),
            hovertemplate="<b>Actual (%{x|%b %Y})</b>: ₱%{y:,.2f}<extra></extra>",
        )
    )

    model_styles = {
        "3M SMA": (PALETTE["amber"], "dot"),
        "EWMA": (PALETTE["emerald"], "dashdot"),
        "Seasonal 12M": (PALETTE["indigo"], "dash"),
    }

    for k in keys_to_plot:
        m = suite.models[k]
        bt = m["backtest"].dropna()
        col, dash = model_styles.get(k, (PALETTE["slate"], "dot"))
        fig.add_trace(
            go.Scatter(
                x=bt.index.to_timestamp(),
                y=bt.values,
                mode="lines",
                name=f"{k} Backtest",
                line=dict(color=col, width=2.0, dash=dash),
                hovertemplate=f"<b>{k} Est. (%{{x|%b %Y}})</b>: ₱%{{y:,.2f}}<extra></extra>",
            )
        )

    # Highlighted next-month projection for the primary model
    next_val = primary_model["next_forecast"]
    next_mae = primary_model["mae"]

    fig.add_trace(
        go.Scatter(
            x=[last_actual_ts, next_ts],
            y=[last_actual_val, next_val],
            mode="lines",
            showlegend=False,
            line=dict(color=PALETTE["rose"], width=2.2, dash="dash"),
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[next_ts],
            y=[next_val],
            mode="markers+text",
            name=f"{primary_key} Forecast ({suite.forecast_month.strftime('%b %Y')})",
            text=[f"₱{next_val:,.2f}"],
            textposition="top center",
            textfont=dict(family=FONT_FAMILY, size=11.5, color=PALETTE["rose"]),
            marker=dict(
                symbol="diamond",
                size=11,
                color=PALETTE["rose"],
                line=dict(color="#0F172A", width=2),
            ),
            error_y=dict(
                type="constant",
                value=next_mae if show_band else 0,
                visible=show_band,
                color="rgba(251, 113, 133, 0.65)",
                thickness=1.6,
                width=6,
            ),
            hovertemplate=(
                f"<b>{primary_key} ({suite.forecast_month.strftime('%B %Y')})</b><br>"
                f"Estimate: ₱%{{y:,.2f}}<br>"
                f"±MAE Range: ₱{max(0.0, next_val - next_mae):,.2f} – ₱{next_val + next_mae:,.2f}"
                "<extra></extra>"
            ),
        )
    )

    all_vals = pd.concat([suite.monthly_prices.dropna(), pd.Series([next_val + next_mae, max(0.0, next_val - next_mae)])])
    y_min, y_max = float(all_vals.min()), float(all_vals.max())
    y_span = max(y_max - y_min, y_max * 0.1, 1.0)
    fig.update_yaxes(
        range=[max(0.0, y_min - y_span * 0.15), y_max + y_span * 0.22],
        tickprefix="₱",
    )

    apply_saas_chart_theme(
        fig,
        title=f"Forecast & Backtesting Comparison — {commodity}",
        xaxis_title="Month",
        yaxis_title=f"Retail Price ({get_unit_label(commodity)})",
        height=430,
        show_legend=True,
        margin=dict(l=80, r=42, t=98, b=62),
        legend_x=0.0,
        legend_xanchor="left",
    )
    return fig


def _build_residuals_chart(evaluation: pd.DataFrame, model_label: str) -> go.Figure:
    residuals = evaluation["Actual Price"] - evaluation["Forecast Price"]
    x_ts = residuals.index.to_timestamp()
    colors = [
        PALETTE["rose"] if v >= 0 else PALETTE["emerald"]
        for v in residuals.values
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_ts,
                y=residuals.values,
                marker_color=colors,
                marker_line_width=0,
                opacity=0.84,
                hovertemplate="<b>%{x|%b %Y}</b><br>Error (Actual − Forecast): ₱%{y:+,.2f}<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=0, line_color=PALETTE["axis_line"], line_width=1.2)

    apply_saas_chart_theme(
        fig,
        title=f"Monthly Backtesting Residuals — {model_label}",
        xaxis_title="Month",
        yaxis_title="Price Error (₱)",
        height=295,
        show_legend=False,
        margin=dict(l=76, r=30, t=68, b=60),
    )
    fig.update_yaxes(tickprefix="₱")
    return fig


def _build_basket_chart(basket_df: pd.DataFrame, mode: str) -> go.Figure:
    fig = go.Figure()
    is_cost = mode == "Total Basket Cost (₱)"
    y_col = "Basket Cost" if is_cost else "Basket Index"

    fig.add_trace(
        go.Scatter(
            x=basket_df["Period"],
            y=basket_df[y_col],
            mode="lines+markers",
            name=mode,
            line=dict(color=PALETTE["blue"], width=2.5),
            marker=dict(size=4.5, color=PALETTE["blue"]),
            fill="tozeroy",
            fillcolor=PALETTE["blue_fill"],
            hovertemplate=(
                "<b>%{x|%b %Y}</b><br>Basket Cost: ₱%{y:,.2f}<extra></extra>"
                if is_cost
                else "<b>%{x|%b %Y}</b><br>Basket Index: %{y:.1f}<extra></extra>"
            ),
        )
    )

    if not is_cost:
        fig.add_hline(
            y=100,
            line_dash="dot",
            line_width=1.2,
            line_color=PALETTE["ink_muted"],
            annotation_text=" Baseline = 100 ",
            annotation_position="bottom left",
            annotation_bgcolor="rgba(15,23,42,0.88)",
            annotation_font=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_secondary"]),
        )

    apply_saas_chart_theme(
        fig,
        title="Philippine Household Food Basket Trajectory",
        xaxis_title="Month",
        yaxis_title="1-Unit Basket Cost (₱)" if is_cost else "Basket Index (Start = 100)",
        height=320,
        show_legend=False,
        margin=dict(l=80, r=28, t=68, b=58),
    )
    if is_cost:
        fig.update_yaxes(tickprefix="₱")
    return fig


def _short_commodity_label(name: str) -> str:
    cleaned = str(name)
    if "(" in cleaned:
        cleaned = cleaned.split("(")[0].strip()
    if "," in cleaned:
        cleaned = cleaned.split(",")[0].strip()
    return cleaned


def _build_ranking_chart(priorities_df: pd.DataFrame, selected_commodity: str) -> go.Figure:
    ranking = priorities_df.sort_values("Monitoring Priority Score", ascending=True)
    bar_colors = [priority_tier(float(s))[2] for s in ranking["Monitoring Priority Score"]]
    line_widths = [2.4 if c == selected_commodity else 0 for c in ranking["Commodity"]]
    line_colors = [
        PALETTE["ink_primary"] if c == selected_commodity else "rgba(0,0,0,0)"
        for c in ranking["Commodity"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ranking["Monitoring Priority Score"],
                y=ranking["Commodity"],
                orientation="h",
                marker=dict(
                    color=bar_colors,
                    line=dict(color=line_colors, width=line_widths),
                    cornerradius=4,
                ),
                text=[f"{s:.2f}" for s in ranking["Monitoring Priority Score"]],
                textposition="outside",
                cliponaxis=False,
                textfont=dict(family=FONT_FAMILY, size=11.5, color=PALETTE["ink_primary"]),
                hovertemplate="<b>%{y}</b><br>Monitoring Priority Score: %{x:.2f} / 100<extra></extra>",
            )
        ]
    )

    apply_saas_chart_theme(
        fig,
        title="Composite Priority Score Ranking (0–100)",
        xaxis_title="Monitoring Priority Score",
        yaxis_title="",
        height=max(440, len(ranking) * 36 + 110),
        show_legend=False,
        margin=dict(l=24, r=52, t=68, b=62),
    )
    fig.update_xaxes(range=[0, 108], showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(showgrid=False, automargin=True, ticksuffix="  ")
    return fig


def _build_priority_matrix_chart(
    priorities_df: pd.DataFrame,
    selected_commodity: str,
) -> go.Figure | None:
    required = {
        "Commodity",
        "Overall Price Change (%)",
        "Price Variability CV (%)",
        "Monitoring Priority Score",
    }
    if not required.issubset(priorities_df.columns):
        return None

    df = priorities_df.copy().reset_index(drop=True)
    colors = [priority_tier(float(s))[2] for s in df["Monitoring Priority Score"]]
    sizes = [max(13.0, float(s) * 0.34 + 10.0) for s in df["Monitoring Priority Score"]]
    border_widths = [2.8 if c == selected_commodity else 1.4 for c in df["Commodity"]]
    border_colors = [
        PALETTE["ink_primary"] if c == selected_commodity else "#0F172A"
        for c in df["Commodity"]
    ]

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["Overall Price Change (%)"],
                y=df["Price Variability CV (%)"],
                mode="markers",
                text=df["Commodity"],
                marker=dict(
                    size=sizes,
                    color=colors,
                    opacity=0.90,
                    line=dict(color=border_colors, width=border_widths),
                ),
                customdata=df["Monitoring Priority Score"],
                hovertemplate=(
                    "<b>%{text}</b><br>"
                    "Overall Price Change: %{x:+.1f}%<br>"
                    "Price Variability (CV): %{y:.1f}%<br>"
                    "Priority Score: %{customdata:.2f}/100<extra></extra>"
                ),
            )
        ]
    )

    x_min = float(df["Overall Price Change (%)"].min())
    x_max = float(df["Overall Price Change (%)"].max())
    y_min = float(df["Price Variability CV (%)"].min())
    y_max = float(df["Price Variability CV (%)"].max())

    x_pad = max((x_max - x_min) * 0.16, 15.0)
    y_pad = max((y_max - y_min) * 0.22, 4.5)
    x_lo, x_hi = x_min - x_pad, x_max + x_pad
    y_lo, y_hi = max(0.0, y_min - y_pad), y_max + y_pad

    plot_w, plot_h = 410.0, 330.0
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _to_px(xv: float, yv: float) -> tuple[float, float]:
        px = ((xv - x_lo) / max(x_hi - x_lo, 1e-6)) * plot_w
        py = ((y_hi - yv) / max(y_hi - y_lo, 1e-6)) * plot_h
        return px, py

    marker_px = [
        _to_px(float(r["Overall Price Change (%)"]), float(r["Price Variability CV (%)"]))
        for _, r in df.iterrows()
    ]

    candidate_offsets = [
        (0, -24), (0, 24), (38, 0), (-38, 0),
        (36, -22), (-36, -22), (36, 22), (-36, 22),
        (0, -40), (0, 40), (56, -18), (-56, -18),
        (56, 20), (-56, 20), (48, -38), (-48, -38),
        (48, 38), (-48, 38), (72, 0), (-72, 0),
    ]

    order = df.sort_values("Monitoring Priority Score", ascending=False).index.tolist()
    for idx in order:
        row = df.loc[idx]
        xv = float(row["Overall Price Change (%)"])
        yv = float(row["Price Variability CV (%)"])
        short_lbl = _short_commodity_label(str(row["Commodity"]))
        lbl_w = max(40.0, len(short_lbl) * 6.8 + 10.0)
        lbl_h = 18.0
        px, py = _to_px(xv, yv)

        best_offset = (0, -24)
        best_penalty = float("inf")
        best_box = (px - lbl_w / 2, px + lbl_w / 2, py - 24 - lbl_h / 2, py - 24 + lbl_h / 2)

        for ax, ay in candidate_offsets:
            cx, cy = px + ax, py + ay
            box = (cx - lbl_w / 2, cx + lbl_w / 2, cy - lbl_h / 2, cy + lbl_h / 2)

            penalty = 0.0
            if box[0] < 4:
                penalty += (4 - box[0]) * 12
            if box[1] > plot_w - 4:
                penalty += (box[1] - (plot_w - 4)) * 12
            if box[2] < 4:
                penalty += (4 - box[2]) * 12
            if box[3] > plot_h - 4:
                penalty += (box[3] - (plot_h - 4)) * 12

            for ob in placed_boxes:
                ox = max(0.0, min(box[1], ob[1]) - max(box[0], ob[0]) + 4.0)
                oy = max(0.0, min(box[3], ob[3]) - max(box[2], ob[2]) + 3.0)
                if ox > 0 and oy > 0:
                    penalty += ox * oy * 2.5

            for m_idx, (mx, my) in enumerate(marker_px):
                if m_idx == idx:
                    continue
                if box[0] - 8 <= mx <= box[1] + 8 and box[2] - 8 <= my <= box[3] + 8:
                    penalty += 350.0

            penalty += (abs(ax) + abs(ay)) * 0.15

            if penalty < best_penalty:
                best_penalty = penalty
                best_offset = (ax, ay)
                best_box = box
                if penalty < 10.0:
                    break

        placed_boxes.append(best_box)
        is_selected = str(row["Commodity"]) == selected_commodity
        dist = (best_offset[0] ** 2 + best_offset[1] ** 2) ** 0.5
        fig.add_annotation(
            x=xv,
            y=yv,
            text=f"<b>{short_lbl}</b>" if is_selected else short_lbl,
            showarrow=True,
            arrowhead=0,
            arrowwidth=1 if dist > 28 else 0.1,
            arrowcolor="rgba(148, 163, 184, 0.55)" if dist > 28 else "rgba(0, 0, 0, 0)",
            ax=best_offset[0],
            ay=best_offset[1],
            font=dict(
                family=FONT_FAMILY,
                size=10.5,
                color=PALETTE["ink_primary"] if is_selected else PALETTE["ink_secondary"],
            ),
            bgcolor="rgba(15,23,42,0.84)",
            borderpad=2,
        )

    fig.add_vline(x=0, line_dash="dot", line_color=PALETTE["axis_line"], line_width=1.2)
    avg_cv = df["Price Variability CV (%)"].mean()
    if pd.notna(avg_cv):
        fig.add_hline(
            y=avg_cv,
            line_dash="dot",
            line_color=PALETTE["axis_line"],
            line_width=1.2,
            annotation_text=f" Avg CV ({avg_cv:.1f}%) ",
            annotation_position="top right",
            annotation_bgcolor="rgba(15,23,42,0.88)",
            annotation_font=dict(family=FONT_FAMILY, size=10.5, color=PALETTE["ink_secondary"]),
        )

    apply_saas_chart_theme(
        fig,
        title="Inflation vs. Volatility Matrix",
        xaxis_title="Overall Price Change (%)",
        yaxis_title="Price Variability CV (%)",
        height=max(440, len(df) * 36 + 110),
        show_legend=False,
        margin=dict(l=72, r=28, t=68, b=62),
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[x_lo, x_hi], showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(range=[y_lo, y_hi])
    return fig


# -----------------------------------------
# SIDEBAR CONTROLS & SIMULATION SCENARIO
# -----------------------------------------

coverage_start = prices["Period"].min().strftime("%b %Y")
coverage_end = prices["Period"].max().strftime("%b %Y")
coverage_start_full = prices["Period"].min().strftime("%B %Y")
coverage_end_full = prices["Period"].max().strftime("%B %Y")

render_sidebar_brand()

render_sidebar_section_label("Focus Commodity")
commodities = sorted(prices["Commodity"].unique())
selected_commodity = st.sidebar.selectbox(
    "Select Commodity",
    commodities,
    label_visibility="collapsed",
)

# Reserve placeholder for sidebar rank card so it reflects active What-If weights & date window
sidebar_rank_placeholder = st.sidebar.empty()

render_sidebar_section_label("Analysis Period")
min_date = prices["Period"].min().date()
max_date = prices["Period"].max().date()

period_preset = st.sidebar.radio(
    "Period Preset",
    options=["All", "3Y", "2Y", "1Y", "Custom"],
    horizontal=True,
    index=0,
    label_visibility="collapsed",
)

if period_preset == "All":
    selected_dates = (min_date, max_date)
    st.sidebar.caption(f"Full range: {coverage_start} – {coverage_end}")
elif period_preset in ("3Y", "2Y", "1Y"):
    years = int(period_preset[0])
    computed_start = (pd.Timestamp(max_date) - pd.DateOffset(years=years)).date()
    effective_start = max(min_date, computed_start)
    selected_dates = (effective_start, max_date)
    st.sidebar.caption(
        f"Window: {effective_start.strftime('%b %Y')} – {max_date.strftime('%b %Y')}"
    )
else:
    selected_dates = st.sidebar.date_input(
        "Custom Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        label_visibility="collapsed",
    )

# Validate selected date window
valid_date_selection = True
start_date, end_date = min_date, max_date
if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    valid_date_selection = False
else:
    start_date, end_date = selected_dates
    if start_date > end_date:
        valid_date_selection = False

# Priority Scoring Window & What-If Weights
render_sidebar_section_label("Priority Model Controls")
scoring_window_mode = st.sidebar.radio(
    "Priority Scoring Window",
    options=["Baseline Window", "Selected Period"],
    horizontal=True,
    index=0,
    help="Baseline uses the common PSA comparison window; Selected Period recalculates scores for your chosen dates.",
)
use_selected_window = scoring_window_mode == "Selected Period" and valid_date_selection

with st.sidebar.expander("What-If Priority Weights", expanded=False):
    st.caption("Adjust factor weights to test monitoring scenarios (auto-normalized to 100%).")
    w_ov_raw = st.slider("Overall Price Increase", 0, 100, key="w_overall", step=5)
    w_rec_raw = st.slider("Recent 3-Month Movement", 0, 100, key="w_recent", step=5)
    w_var_raw = st.slider("Price Variability (CV)", 0, 100, key="w_variability", step=5)

    w_ov_n, w_rec_n, w_var_n = normalize_weights(w_ov_raw, w_rec_raw, w_var_raw)
    st.caption(
        f"Effective weights: **{w_ov_n * 100:.0f}%** Overall · "
        f"**{w_rec_n * 100:.0f}%** Recent 3M · **{w_var_n * 100:.0f}%** CV"
    )
    st.button("Reset to Default (40/30/30)", on_click=_reset_weights, width="stretch")

active_weights_raw = (
    st.session_state["w_overall"],
    st.session_state["w_recent"],
    st.session_state["w_variability"],
)
w_ov_norm, w_rec_norm, w_var_norm = normalize_weights(*active_weights_raw)
weights_pct = (w_ov_norm * 100.0, w_rec_norm * 100.0, w_var_norm * 100.0)
is_custom_scenario = (
    round(weights_pct[0]) != 40
    or round(weights_pct[1]) != 30
    or round(weights_pct[2]) != 30
    or use_selected_window
)

# Compute live priorities with active weights & window
priorities, priority_window_desc = compute_priority_table(
    prices_df=prices,
    base_priorities_df=raw_priorities,
    weights=active_weights_raw,
    use_selected_window=use_selected_window,
    start_date=start_date,
    end_date=end_date,
)

selected_priority = (
    priorities[priorities["Commodity"] == selected_commodity]
    if not priorities.empty
    else pd.DataFrame()
)
sel_score = (
    float(selected_priority.iloc[0]["Monitoring Priority Score"])
    if not selected_priority.empty
    else None
)
sel_rank = (
    int(selected_priority.iloc[0]["Priority Rank"])
    if not selected_priority.empty
    else None
)
sel_shift = (
    int(selected_priority.iloc[0]["Rank Shift"])
    if not selected_priority.empty and "Rank Shift" in selected_priority.columns
    else 0
)

# Populate sidebar rank card with live values
with sidebar_rank_placeholder.container():
    render_sidebar_rank_card(
        commodity=selected_commodity,
        score=sel_score,
        rank=sel_rank,
        total=len(priorities),
        rank_shift=sel_shift if is_custom_scenario else 0,
        window_label=priority_window_desc if is_custom_scenario else None,
    )

render_sidebar_section_label("Peer Comparison")
peer_options = [c for c in commodities if c != selected_commodity]
compare_commodities = st.sidebar.multiselect(
    "Overlay commodities on trend chart",
    options=peer_options,
    default=[],
    max_selections=3,
    placeholder="Compare up to 3 commodities...",
    label_visibility="collapsed",
)

indexed_comparison = False
if compare_commodities:
    indexed_comparison = st.sidebar.toggle(
        "Normalize to Base 100",
        value=True,
        help="Scales each commodity to 100 at the start of the selected window for direct % trajectory comparison.",
    )

render_sidebar_section_label("Dataset Status")
render_sidebar_status(
    preview_active=preview_active,
    commodity_count=int(prices["Commodity"].nunique()),
    record_count=len(prices),
    coverage_start=coverage_start,
    coverage_end=coverage_end,
)

if preview_active:
    st.sidebar.write("")
    if st.sidebar.button("Reset Session Preview", key="sidebar_reset_preview", width="stretch"):
        _reset_session_preview()
        st.session_state["flash_message"] = "Reset to the saved project dataset."
        st.rerun()


# -----------------------------------------
# COMPUTE SHARED ANALYTICS (ANOMALIES & BASKET)
# -----------------------------------------

anomalies_all = detect_price_anomalies(
    prices,
    mom_threshold_pct=float(st.session_state["spike_mom_threshold"]),
    z_threshold=2.0,
)

max_period_ts = prices["Period"].max()
recent_12m_cutoff = max_period_ts - pd.DateOffset(months=12)
recent_spikes_df = (
    anomalies_all[(anomalies_all["Is Spike"]) & (anomalies_all["Period"] >= recent_12m_cutoff)]
    .sort_values("Period", ascending=False)
    if not anomalies_all.empty
    else pd.DataFrame()
)

basket_df, basket_meta = compute_basket_index(
    prices,
    start_date=start_date if valid_date_selection else None,
    end_date=end_date if valid_date_selection else None,
)

filtered = pd.DataFrame()
if valid_date_selection:
    filtered = prices[
        (prices["Commodity"] == selected_commodity)
        & (prices["Period"] >= pd.Timestamp(start_date))
        & (prices["Period"] <= pd.Timestamp(end_date))
    ].sort_values("Period")


# -----------------------------------------
# STREAMLINED TOP HEADER
# -----------------------------------------

render_page_header(
    coverage_start=coverage_start,
    coverage_end=coverage_end,
    commodity_count=int(prices["Commodity"].nunique()),
    record_count=len(prices),
    preview_active=preview_active,
)

if "flash_message" in st.session_state:
    st.success(st.session_state.pop("flash_message"))

if preview_active:
    banner_col1, banner_col2 = st.columns([4.5, 1.2], vertical_alignment="center")
    with banner_col1:
        preview_detail = st.session_state.get("preview_summary_text", "")
        detail_str = f" ({preview_detail})" if preview_detail else ""
        render_callout(
            "Session Preview Mode Active",
            "Displaying merged CSV data in memory only. Project CSV files on disk have not been modified."
            + detail_str,
            tone="amber",
        )
    with banner_col2:
        if st.button("Reset to Saved Data", key="banner_reset_preview", width="stretch"):
            _reset_session_preview()
            st.session_state["flash_message"] = "Reset to the saved project dataset."
            st.rerun()

if is_custom_scenario:
    render_weights_active_banner(
        weights_pct[0], weights_pct[1], weights_pct[2], priority_window_desc
    )


# -----------------------------------------
# NAVIGATION TABS
# -----------------------------------------

tab_overview, tab_forecast, tab_rankings, tab_import = st.tabs(
    [
        "Commodity Overview",
        "Forecast & Backtesting",
        "Market Rankings",
        "CSV Import & Audit",
    ]
)


# =========================================
# TAB 1: COMMODITY OVERVIEW
# =========================================

with tab_overview:
    if not valid_date_selection:
        if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
            st.warning("Please select both a start date and an end date in the sidebar.")
        else:
            st.error("The start date cannot be later than the end date.")
    elif filtered.empty:
        st.warning("No price records are available for this commodity and period selection.")
    else:
        unit_label = get_unit_label(selected_commodity)
        period_str = (
            f"{filtered.iloc[0]['Period'].strftime('%b %Y')} – "
            f"{filtered.iloc[-1]['Period'].strftime('%b %Y')}"
        )

        render_commodity_bar(
            commodity=selected_commodity,
            period_label=period_str,
            unit_label=unit_label,
            score=sel_score,
            rank=sel_rank,
            total=len(priorities),
            rank_shift=sel_shift if is_custom_scenario else 0,
        )

        first_price = float(filtered.iloc[0]["Retail Price"])
        latest_price = float(filtered.iloc[-1]["Retail Price"])
        latest_month_str = filtered.iloc[-1]["Period"].strftime("%b %Y")
        first_month_str = filtered.iloc[0]["Period"].strftime("%b %Y")

        mom_delta_str = None
        mom_tone = "neutral"
        if len(filtered) >= 2:
            prev_price = float(filtered.iloc[-2]["Retail Price"])
            if prev_price != 0:
                mom_pct = ((latest_price - prev_price) / prev_price) * 100
                mom_delta_str = f"{mom_pct:+.1f}% MoM"
                mom_tone = "up" if mom_pct > 0.25 else ("down" if mom_pct < -0.25 else "neutral")

        period_change = (
            ((latest_price - first_price) / first_price) * 100
            if first_price != 0
            else None
        )
        period_change_str = f"{period_change:+.2f}%" if period_change is not None else "N/A"
        period_delta_tone = (
            "up"
            if (period_change is not None and period_change > 0)
            else ("down" if (period_change is not None and period_change < 0) else "neutral")
        )

        average_price = float(filtered["Retail Price"].mean())
        min_price = float(filtered["Retail Price"].min())
        max_price = float(filtered["Retail Price"].max())

        variability = (
            (float(filtered["Retail Price"].std()) / average_price) * 100
            if len(filtered) > 1 and average_price != 0
            else None
        )
        if variability is None:
            vol_str, vol_tag, vol_tone = "N/A", None, "neutral"
        elif variability >= 20:
            vol_str, vol_tag, vol_tone = f"{variability:.2f}%", "High swing", "up"
        elif variability >= 12:
            vol_str, vol_tag, vol_tone = f"{variability:.2f}%", "Moderate", "ochre"
        else:
            vol_str, vol_tag, vol_tone = f"{variability:.2f}%", "Steady", "down"

        # Spikes within filtered window for this commodity
        commodity_window_spikes = (
            anomalies_all[
                (anomalies_all["Commodity"] == selected_commodity)
                & (anomalies_all["Is Spike"])
                & (anomalies_all["Period"] >= pd.Timestamp(start_date))
                & (anomalies_all["Period"] <= pd.Timestamp(end_date))
            ]
            if not anomalies_all.empty
            else pd.DataFrame()
        )
        spike_count = len(commodity_window_spikes)
        spike_foot = (
            f"{len(filtered):,} obs · {spike_count} price spike{'s' if spike_count != 1 else ''}"
            if spike_count > 0
            else f"{len(filtered):,} obs · No spikes flagged"
        )

        render_kpi_row(
            [
                {
                    "label": f"Latest Retail Price ({unit_label})",
                    "value": format_php(latest_price),
                    "delta": mom_delta_str,
                    "delta_tone": mom_tone,
                    "foot": f"As of {latest_month_str} (PSA national avg)",
                },
                {
                    "label": "Period Price Change",
                    "value": period_change_str,
                    "delta": f"{latest_price - first_price:+,.2f} ₱",
                    "delta_tone": period_delta_tone,
                    "foot": f"From {format_php(first_price)} in {first_month_str}",
                },
                {
                    "label": "Period Average",
                    "value": format_php(average_price),
                    "delta": f"₱{min_price:,.0f}–₱{max_price:,.0f}",
                    "delta_tone": "neutral",
                    "foot": "Observed min–max range",
                },
                {
                    "label": "Price Variability (CV)",
                    "value": vol_str,
                    "delta": vol_tag,
                    "delta_tone": vol_tone,
                    "foot": spike_foot,
                },
            ],
            cols=4,
        )

        show_spikes_overlay = True
        if not compare_commodities and spike_count > 0:
            sp_col1, sp_col2 = st.columns([3.5, 1.2], vertical_alignment="center")
            with sp_col1:
                st.caption(
                    f"Detected **{spike_count}** abnormal upward price spike(s) for {selected_commodity} "
                    f"in this window (≥{st.session_state['spike_mom_threshold']:.0f}% MoM or ≥2.0σ above 6M average)."
                )
            with sp_col2:
                show_spikes_overlay = st.toggle(
                    "Highlight spikes", value=True, key="toggle_spike_markers"
                )

        trend_fig = _build_trend_chart(
            prices_df=prices,
            selected_commodity=selected_commodity,
            start_date=start_date,
            end_date=end_date,
            compare_commodities=compare_commodities,
            indexed_mode=indexed_comparison,
            commodity_spikes=commodity_window_spikes,
            show_spikes=show_spikes_overlay,
        )
        st.plotly_chart(trend_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        # Seasonality & Year-over-Year Patterns
        seas_pivot, seas_monthly = compute_seasonality(prices, selected_commodity)
        if not seas_pivot.empty and len(seas_pivot) >= 2:
            seas_head_col, seas_ctrl_col = st.columns([2.6, 1.4], vertical_alignment="bottom")
            with seas_head_col:
                render_section_header(
                    title="Seasonality & Year-over-Year Patterns",
                    subtitle="Identify recurring harvest dips and peak-season price surges across calendar months.",
                )
            with seas_ctrl_col:
                seas_view = st.radio(
                    "Seasonality View",
                    options=["Month × Year Heatmap", "Year-over-Year Overlay"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="seasonality_view_radio",
                )

            valid_m = seas_monthly.dropna(subset=["mean"])
            if not valid_m.empty:
                high_m = valid_m.loc[valid_m["mean"].idxmax()]
                low_m = valid_m.loc[valid_m["mean"].idxmin()]
                spread_pct = (
                    ((float(high_m["mean"]) - float(low_m["mean"])) / float(low_m["mean"])) * 100.0
                    if float(low_m["mean"]) > 0
                    else 0.0
                )
                render_kpi_row(
                    [
                        {
                            "label": "Historically Priciest Month",
                            "value": str(high_m["Month"]),
                            "delta": f"{float(high_m['Vs Avg (%)']):+.1f}% vs avg",
                            "delta_tone": "up",
                            "foot": f"Avg {format_php(high_m['mean'])} across all years",
                        },
                        {
                            "label": "Historically Lowest Month",
                            "value": str(low_m["Month"]),
                            "delta": f"{float(low_m['Vs Avg (%)']):+.1f}% vs avg",
                            "delta_tone": "down",
                            "foot": f"Avg {format_php(low_m['mean'])} across all years",
                        },
                        {
                            "label": "Typical Seasonal Swing",
                            "value": f"+{spread_pct:.1f}%",
                            "delta": f"{low_m['Month']} → {high_m['Month']}",
                            "delta_tone": "ochre" if spread_pct >= 12 else "neutral",
                            "foot": "Peak-to-trough average monthly gap",
                        },
                    ],
                    cols=3,
                )

            if seas_view == "Month × Year Heatmap":
                st.plotly_chart(
                    _build_seasonality_heatmap(seas_pivot, selected_commodity),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )
            else:
                st.plotly_chart(
                    _build_yoy_overlay_chart(seas_pivot, selected_commodity),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        # Priority Assessment & Decision Support Advisory
        render_section_header(
            title="Priority Assessment & Advisory",
            subtitle=f"Weighted evaluation ({priority_window_desc}) combining long-term appreciation, 3-month momentum, and volatility.",
        )

        if not selected_priority.empty:
            priority_row = selected_priority.iloc[0]
            overall_score = float(priority_row.get("Overall Increase Score", 0.0))
            recent_score = float(priority_row.get("Recent Increase Score", 0.0))
            variability_score = float(priority_row.get("Variability Score", 0.0))

            advisory_items: list[tuple[str, str, str]] = []

            # Add early-warning spike alert if commodity spiked in the last 12 months
            comm_recent_spikes = (
                recent_spikes_df[recent_spikes_df["Commodity"] == selected_commodity]
                if not recent_spikes_df.empty
                else pd.DataFrame()
            )
            if not comm_recent_spikes.empty:
                latest_sp = comm_recent_spikes.iloc[0]
                advisory_items.append(
                    (
                        f"Recent Spike Alert · {latest_sp['Period'].strftime('%b %Y')}",
                        f"Flagged abnormal price jump to {format_php(latest_sp['Retail Price'])} "
                        f"({latest_sp['Trigger Reason']}). Cross-check regional supply or weather disruptions.",
                        "high",
                    )
                )

            if overall_score >= 50:
                advisory_items.append(
                    (
                        "Long-Term Pressure",
                        "Review the commodity's sustained price appreciation and maintain closer routine price tracking.",
                        "high",
                    )
                )
            if recent_score >= 50:
                advisory_items.append(
                    (
                        "Recent Momentum",
                        "Examine recent monthly price movements more frequently to verify whether upward pressure persists.",
                        "ochre",
                    )
                )
            if variability_score >= 50:
                advisory_items.append(
                    (
                        "Volatility Watch",
                        "Pay attention to recurring historical price swings and compare against seasonal harvest cycles.",
                        "ochre",
                    )
                )
            if not advisory_items:
                advisory_items.append(
                    (
                        "Routine Cadence",
                        "Continue standard monthly monitoring and review periodically for emerging shifts in price level or volatility.",
                        "emerald",
                    )
                )

            assess_col, advice_col = st.columns([1.05, 1.0], gap="medium")
            with assess_col:
                render_priority_assessment_card(
                    commodity=selected_commodity,
                    score=float(priority_row["Monitoring Priority Score"]),
                    rank=int(priority_row["Priority Rank"]),
                    total=len(priorities),
                    overall_score=overall_score,
                    recent_score=recent_score,
                    variability_score=variability_score,
                    weights_pct=weights_pct,
                    window_desc=priority_window_desc,
                )
            with advice_col:
                render_recommendations_card(advisory_items)
        else:
            st.warning("Priority assessment is unavailable for this commodity.")


# =========================================
# TAB 2: FORECAST & BACKTESTING
# =========================================

with tab_forecast:
    render_section_header(
        title=f"Multi-Model Forecast & Backtesting — {selected_commodity}",
        subtitle=(
            "Compare 3-Month Simple Moving Average against Exponential Smoothing (EWMA) and "
            "12-Month Seasonal Naive benchmarks with historical ±MAE accuracy bands."
        ),
        tight=True,
    )

    suite = compute_forecast_suite(prices, selected_commodity)

    if suite is None:
        st.warning(
            "A forecast cannot be generated because the selected commodity does not have "
            "three consecutive monthly price observations at the end of its available history."
        )
    else:
        available_views = ["Compare 3M SMA vs EWMA"] + list(suite.models.keys())
        fc_col1, fc_col2 = st.columns([2.8, 1.2], vertical_alignment="center")
        with fc_col1:
            forecast_view = st.radio(
                "Forecast Model View",
                options=available_views,
                horizontal=True,
                index=0,
                label_visibility="collapsed",
                key="forecast_model_view",
            )
        with fc_col2:
            show_mae_band = st.toggle(
                "Show ±MAE Error Band",
                value=True,
                key="toggle_mae_band",
            )

        active_model_key = (
            suite.best_model_key
            if forecast_view == "Compare 3M SMA vs EWMA" and suite.best_model_key in ("3M SMA", "EWMA")
            else (forecast_view if forecast_view in suite.models else "3M SMA")
        )
        active_m = suite.models[active_model_key]
        best_m = suite.models[suite.best_model_key]

        est_val = active_m["next_forecast"]
        est_diff = active_m["diff_vs_latest_pct"]
        est_tone = "up" if est_diff > 0.2 else ("down" if est_diff < -0.2 else "neutral")
        mae_val = active_m["mae"]
        mape_val = active_m["mape"]

        if mape_val <= 5.0:
            acc_badge, acc_tone = "Tight fit", "down"
        elif mape_val <= 12.0:
            acc_badge, acc_tone = "Moderate error", "ochre"
        else:
            acc_badge, acc_tone = "High variance", "up"

        render_kpi_row(
            [
                {
                    "label": f"{active_model_key} Est. · {suite.forecast_month.strftime('%b %Y')}",
                    "value": format_php(est_val),
                    "delta": f"{est_diff:+.2f}% vs latest",
                    "delta_tone": est_tone,
                    "foot": f"±MAE range: {format_php(max(0.0, est_val - mae_val))} – {format_php(est_val + mae_val)}",
                },
                {
                    "label": f"Backtesting MAE ({active_model_key})",
                    "value": format_php(mae_val),
                    "delta": f"RMSE {format_php(active_m['rmse'])}",
                    "delta_tone": "neutral",
                    "foot": f"Across {active_m['n_eval']:,} monthly evaluations",
                },
                {
                    "label": f"Backtesting MAPE ({active_model_key})",
                    "value": f"{mape_val:.2f}%",
                    "delta": acc_badge,
                    "delta_tone": acc_tone,
                    "foot": "Lower values reflect stronger accuracy",
                },
                {
                    "label": "Best Historical Model",
                    "value": best_m["key"],
                    "delta": f"{best_m['mape']:.2f}% MAPE",
                    "delta_tone": "down",
                    "foot": f"Next mo: {format_php(best_m['next_forecast'])}",
                },
            ],
            cols=4,
        )

        forecast_fig = _build_forecast_suite_chart(
            suite=suite,
            commodity=selected_commodity,
            view_mode=forecast_view,
            show_band=show_mae_band,
        )
        st.plotly_chart(forecast_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        # Model Comparison Table
        render_section_header(
            title="Model Accuracy Comparison",
            subtitle="One-month-ahead historical backtest errors across all evaluated statistical models.",
        )
        comp_display = suite.comparison_df.drop(columns=["Key"]).copy()
        est_col_name = f"Est. ({suite.forecast_month.strftime('%b %Y')})"
        st.dataframe(
            comp_display,
            width="stretch",
            hide_index=True,
            column_config={
                est_col_name: st.column_config.NumberColumn(est_col_name, format="₱%.2f"),
                "vs Latest (%)": st.column_config.NumberColumn("vs Latest", format="%+.2f%%"),
                "MAE (₱)": st.column_config.NumberColumn("MAE", format="₱%.2f"),
                "MAPE (%)": st.column_config.NumberColumn("MAPE", format="%.2f%%"),
                "RMSE (₱)": st.column_config.NumberColumn("RMSE", format="₱%.2f"),
            },
        )

        residuals_fig = _build_residuals_chart(active_m["evaluation"], active_m["label"])
        st.plotly_chart(residuals_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        render_callout(
            "Forecasting Method & Interpretation",
            "Compares the baseline 3-Month Simple Moving Average (equal weight on the latest 3 months) against "
            "Exponential Smoothing (EWMA, span=3, reacting faster to recent turning points) and a 12-Month Seasonal "
            "Naive benchmark. The shaded ribbon spans ±1 historical MAE. Forecasts are analytical estimates, not official PSA observations.",
            tone="blue",
        )


# =========================================
# TAB 3: MARKET RANKINGS & MACRO VIEW
# =========================================

with tab_rankings:
    render_market_pulse(
        _build_market_pulse_cards(priorities, prices, len(recent_spikes_df))
    )

    # Household Food Basket Index
    if not basket_df.empty and basket_meta:
        bk_head_col, bk_mode_col = st.columns([2.6, 1.4], vertical_alignment="bottom")
        with bk_head_col:
            render_section_header(
                title="Household Food Basket Index",
                subtitle=(
                    f"Aggregate cost of buying 1 unit (1 kg) of all {basket_meta['commodity_count']} "
                    f"monitored staples across common complete months ({basket_meta['start_period']} – {basket_meta['end_period']})."
                ),
                tight=True,
            )
        with bk_mode_col:
            basket_mode = st.radio(
                "Basket View",
                options=["Total Basket Cost (₱)", "Indexed (Base = 100)"],
                horizontal=True,
                label_visibility="collapsed",
                key="basket_view_radio",
            )

        yoy_val = basket_meta.get("latest_yoy_pct")
        render_kpi_row(
            [
                {
                    "label": f"Latest Basket Cost ({basket_meta['end_period']})",
                    "value": format_php(basket_meta["latest_cost"]),
                    "delta": f"{basket_meta['cost_diff']:+,.2f} ₱",
                    "delta_tone": "up" if basket_meta["cost_diff"] > 0 else "down",
                    "foot": f"From {format_php(basket_meta['start_cost'])} in {basket_meta['start_period']}",
                },
                {
                    "label": "Cumulative Basket Inflation",
                    "value": f"{basket_meta['total_change_pct']:+.2f}%",
                    "delta": f"{basket_meta['commodity_count']} staples",
                    "delta_tone": "up" if basket_meta["total_change_pct"] > 0 else "down",
                    "foot": "Equal-unit composite price change",
                },
                {
                    "label": "Latest Year-over-Year Change",
                    "value": f"{yoy_val:+.2f}%" if yoy_val is not None else "N/A",
                    "delta": "12-month pace",
                    "delta_tone": (
                        "up" if (yoy_val is not None and yoy_val > 3.0)
                        else ("down" if (yoy_val is not None and yoy_val < 0) else "neutral")
                    ),
                    "foot": f"Compared to same month prior year",
                },
            ],
            cols=3,
        )

        st.plotly_chart(
            _build_basket_chart(basket_df, basket_mode),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
        )

    # All-Commodities Monitoring Priority Ranking
    render_section_header(
        title="All Commodities: Monitoring Priority Ranking",
        subtitle=(
            f"Relative urgency across the PSA basket ({priority_window_desc}). "
            f"Currently selected: {selected_commodity}."
        ),
    )

    if not priorities.empty:
        rank_col, matrix_col = st.columns([1.18, 1.0], gap="medium")
        with rank_col:
            ranking_fig = _build_ranking_chart(priorities, selected_commodity)
            st.plotly_chart(ranking_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
        with matrix_col:
            matrix_fig = _build_priority_matrix_chart(priorities, selected_commodity)
            if matrix_fig is not None:
                st.plotly_chart(matrix_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        standings = priorities.copy()
        standings["Monitoring Tier"] = standings["Monitoring Priority Score"].apply(
            lambda s: priority_tier(float(s))[0]
        )
        if "Rank Shift" in standings.columns:
            standings["vs Baseline"] = standings["Rank Shift"].apply(
                lambda d: f"↑{d}" if d > 0 else (f"↓{abs(d)}" if d < 0 else "—")
            )

        preferred_cols = [
            "Priority Rank",
            "Commodity",
            "Monitoring Tier",
            "Monitoring Priority Score",
            *(["vs Baseline"] if is_custom_scenario and "vs Baseline" in standings.columns else []),
            "Overall Price Change (%)",
            "Recent 3-Month Change (%)",
            "Price Variability CV (%)",
        ]
        display_cols = [c for c in preferred_cols if c in standings.columns]

        st.dataframe(
            standings[display_cols],
            width="stretch",
            hide_index=True,
            column_config={
                "Priority Rank": st.column_config.NumberColumn("Rank", format="#%d", width="small"),
                "Monitoring Priority Score": st.column_config.ProgressColumn(
                    "Priority Score",
                    min_value=0,
                    max_value=100,
                    format="%.2f",
                ),
                "Overall Price Change (%)": st.column_config.NumberColumn(
                    "Overall Change", format="%+.2f%%"
                ),
                "Recent 3-Month Change (%)": st.column_config.NumberColumn(
                    "Recent 3M", format="%+.2f%%"
                ),
                "Price Variability CV (%)": st.column_config.NumberColumn(
                    "Volatility (CV)", format="%.2f%%"
                ),
            },
        )
    else:
        st.info("No priority rankings available for the current dataset.")

    # Early-Warning Price Spike Alerts Feed
    render_section_header(
        title="Automated Price Spike Alerts",
        subtitle="Flags unusual monthly price surges across all commodities (≥MoM threshold or ≥2.0σ above prior 6-month average).",
    )

    alert_ctrl1, alert_ctrl2 = st.columns([1.8, 1.4], vertical_alignment="center")
    with alert_ctrl1:
        st.slider(
            "MoM Spike Alert Threshold (%)",
            min_value=5.0,
            max_value=40.0,
            step=1.0,
            key="spike_mom_threshold",
        )
    with alert_ctrl2:
        alert_scope = st.radio(
            "Alert Horizon",
            options=["Latest 12 Months", "Full History"],
            horizontal=True,
            key="alert_horizon_radio",
        )

    if not anomalies_all.empty:
        alert_pool = (
            recent_spikes_df
            if alert_scope == "Latest 12 Months"
            else anomalies_all[anomalies_all["Is Spike"]].sort_values("Period", ascending=False)
        )
        if alert_pool.empty:
            st.success(
                f"No abnormal price spikes detected in {alert_scope.lower()} at the "
                f"≥{st.session_state['spike_mom_threshold']:.0f}% MoM / ≥2.0σ threshold."
            )
        else:
            alert_display = alert_pool[
                [
                    "Period",
                    "Commodity",
                    "Retail Price",
                    "MoM Change (%)",
                    "Z-Score",
                    "Severity",
                    "Trigger Reason",
                ]
            ].copy()
            alert_display["Period"] = alert_display["Period"].dt.strftime("%b %Y")
            st.dataframe(
                alert_display,
                width="stretch",
                hide_index=True,
                column_config={
                    "Retail Price": st.column_config.NumberColumn("Price", format="₱%.2f"),
                    "MoM Change (%)": st.column_config.NumberColumn("MoM Change", format="%+.1f%%"),
                    "Z-Score": st.column_config.NumberColumn("Z-Score", format="%.2fσ"),
                },
            )

    # Filtered Price Records & Export Reports
    render_section_header(
        title=f"Filtered Price Records & Reports — {selected_commodity}",
        subtitle="Inspect national monthly observations or export CSV datasets and an Executive Summary Brief.",
    )

    if valid_date_selection and not filtered.empty:
        display_data = filtered[
            ["Geolocation", "Commodity", "Period", "Retail Price"]
        ].copy()
        display_data["Period"] = display_data["Period"].dt.strftime("%B %Y")

        st.dataframe(
            display_data,
            width="stretch",
            hide_index=True,
            column_config={
                "Retail Price": st.column_config.NumberColumn(
                    f"Retail Price ({get_unit_label(selected_commodity)})", format="₱%.2f"
                ),
            },
        )

        brief_md = build_executive_brief_markdown(
            priorities_df=priorities,
            prices_df=prices,
            anomalies_df=anomalies_all,
            basket_meta=basket_meta,
            weights=active_weights_raw,
            window_desc=priority_window_desc,
            preview_active=preview_active,
        )

        dl_col1, dl_col2, dl_col3 = st.columns(3)
        with dl_col1:
            st.download_button(
                label="Download Filtered Records (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name=f"{selected_commodity}_price_records.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            st.download_button(
                label="Download Priority Rankings (CSV)",
                data=priorities.to_csv(index=False).encode("utf-8"),
                file_name="commodity_priority_rankings.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col3:
            st.download_button(
                label="Download Executive Brief (Markdown)",
                data=brief_md.encode("utf-8"),
                file_name="ph_food_price_executive_brief.md",
                mime="text/markdown",
                type="primary",
                width="stretch",
            )
    else:
        st.info("Adjust your sidebar date selection to view and download filtered price records.")

    # Methodology & About
    render_section_header(title="Methodology & Documentation")

    doc_col1, doc_col2 = st.columns(2, gap="medium")
    with doc_col1:
        with st.expander("Methodology and Data Limitations", expanded=False):
            st.markdown(
                """
                **Data source:** Philippine Statistics Authority (PSA) national retail price datasets (`₱/kg` for baseline agricultural commodities).

                **Priority formula (default weights, customizable via What-If sliders):**
                - Overall price increase: **40%**
                - Recent three-month price increase: **30%**
                - Price variability (CV): **30%**

                Negative price changes are clipped at zero before min–max normalization (0–100). You can switch between the common **Baseline Window** and your **Selected Period** in the sidebar.

                **Spike / Anomaly Detection:** Flags months with a month-over-month jump at or above the configured threshold (default 15%), or a price ≥ 2.0 standard deviations above its prior 6-month rolling average (with ≥ 5% MoM increase).

                **Forecasting Models:** Compares 3-Month Simple Moving Average (`3M SMA`), Exponential Smoothing (`EWMA`, span=3), and 12-Month Seasonal Naive (`Seasonal 12M`) using 1-month-ahead backtesting (MAE, MAPE, RMSE) with shaded `± MAE` ribbons.

                **Limitations:**
                - Data represent national-level PSA averages, not city- or regional-level market prices.
                - Bangus has no November 2026 observation in the baseline dataset.
                - Priority scores, spike alerts, and statistical forecasts support human decision-making and are not official government classifications.
                """
            )

    with doc_col2:
        with st.expander("About This Decision Support System", expanded=False):
            st.markdown(
                """
                **Project Overview**

                The Philippine Food Commodity Price Monitoring DSS is an academic decision-support application designed to monitor national retail food prices, detect abnormal spikes, compare seasonal patterns, evaluate short-term forecasts, and reconcile external PSA CSV datasets.

                **Key Capabilities**
                - Live What-If priority weight simulation & window switching
                - Automated price spike early-warning detection
                - Calendar seasonality heatmaps & year-over-year overlays
                - Equal-unit Household Food Basket inflation tracking
                - Multi-model 1-month-ahead forecast comparison with `± MAE` bands
                - Auto-detecting PSA wide & clean long CSV importer with audit reconciliation and Executive Brief export
                """
            )


# =========================================
# TAB 4: CSV IMPORT & AUDIT
# =========================================

with tab_import:
    render_section_header(
        title="Import CSV & Match Against Existing Dataset",
        subtitle=(
            "Upload one or more CSV files to audit records against food_commodity_prices_clean.csv. "
            "Runs in safe Compare / Audit Mode by default—nothing changes until you preview or save."
        ),
        tight=True,
    )

    with st.expander("Supported CSV Formats & Sample Template", expanded=False):
        st.markdown(
            """
            The importer **auto-detects** both formats:
            1. **PSA Raw Wide Format** *(same layout as `RICE-JAN2020-2026NOV.csv`)*:
               - Optional title/blank rows followed by header row: `Geolocation, Commodity, 2020 January, 2020 February, ...`
               - Supports single or multiple commodity rows in one file.
            2. **Clean Long Table Format** *(same layout as `food_commodity_prices_clean.csv`)*:
               - Required columns: `Commodity` (or `Item`/`Product`), `Period` (or `Date`/`Month`, or separate `Year` + `Month`), and `Retail Price` (or `Price`).
               - Optional columns: `Geolocation`, `PSA Commodity Label`, `Source File`.
            """
        )
        st.download_button(
            label="Download Sample Clean CSV Template",
            data=build_sample_long_csv().encode("utf-8"),
            file_name="sample_commodity_import.csv",
            mime="text/csv",
            key="download_sample_template",
        )

    upload_col, tol_col = st.columns([3.2, 1.0], gap="medium")
    with upload_col:
        uploaded_files = st.file_uploader(
            "Upload CSV file(s) to match",
            type=["csv"],
            accept_multiple_files=True,
            help="Upload PSA raw wide-format CSVs, clean long-format CSVs, or a mix of both.",
        )
    with tol_col:
        price_tolerance = st.number_input(
            "Exact Match Tolerance (₱)",
            min_value=0.0,
            max_value=10.0,
            value=0.01,
            step=0.01,
            format="%.2f",
            help="Price differences within this threshold count as Exact Matches.",
        )

    if uploaded_files:
        parse_results = []
        parse_errors = []

        for uploaded_file in uploaded_files:
            try:
                result = parse_uploaded_csv(uploaded_file.getvalue(), uploaded_file.name)
                parse_results.append(result)
            except Exception as exc:
                parse_errors.append(f"**{uploaded_file.name}:** {exc}")

        for err in parse_errors:
            st.error(err)

        if parse_results:
            render_step_header(
                1,
                "Uploaded File Summary",
                "Auto-detected schema and parsing quality for each uploaded file.",
            )
            file_summary_rows = [
                {
                    "File Name": r.filename,
                    "Detected Format": r.detected_format,
                    "Valid Records Parsed": r.total_rows_parsed,
                    "Missing Cells Skipped": r.missing_or_blank_skipped,
                    "Invalid Rows Skipped": r.invalid_rows_skipped,
                }
                for r in parse_results
            ]
            st.dataframe(pd.DataFrame(file_summary_rows), width="stretch", hide_index=True)

            all_warnings = [w for r in parse_results for w in r.warnings]
            if all_warnings:
                with st.expander(f"Parsing Notes ({len(all_warnings)})"):
                    for w in all_warnings:
                        st.caption(f"- {w}")

            combined_upload = pd.concat([r.records for r in parse_results], ignore_index=True)

            initial_summary = compare_datasets(
                combined_upload,
                base_prices,
                price_tolerance=price_tolerance,
            )

            render_step_header(
                2,
                "Commodity Matching",
                "Verify automatic label reconciliation or manually override individual mappings.",
            )
            existing_commodity_options = sorted(base_prices["Commodity"].unique())
            mapping_overrides = {}

            with st.expander("Adjust Commodity Mappings (Optional)", expanded=False):
                st.caption(
                    "Override how an uploaded commodity label matches an existing commodity, "
                    "or keep it as a separate new commodity."
                )
                dropdown_options = ["Keep as New Commodity"] + existing_commodity_options

                for idx, mrow in initial_summary.commodity_mapping_df.iterrows():
                    up_label = mrow["Uploaded Commodity"]
                    default_choice = (
                        "Keep as New Commodity"
                        if mrow["Is New Commodity"]
                        else mrow["Matched Commodity"]
                    )
                    default_index = (
                        dropdown_options.index(default_choice)
                        if default_choice in dropdown_options
                        else 0
                    )
                    chosen = st.selectbox(
                        f"Uploaded label: `{up_label}` ({mrow['Match Method']})",
                        options=dropdown_options,
                        index=default_index,
                        key=f"map_override_{idx}_{up_label}",
                    )
                    mapping_overrides[up_label] = (
                        "__NEW__" if chosen == "Keep as New Commodity" else chosen
                    )

            match_summary = compare_datasets(
                combined_upload,
                base_prices,
                mapping_overrides=mapping_overrides if mapping_overrides else None,
                price_tolerance=price_tolerance,
            )

            mapping_display = match_summary.commodity_mapping_df.copy()
            mapping_display["Confidence (%)"] = mapping_display["Confidence"].map(
                lambda x: f"{x:.1f}%" if x > 0 else "—"
            )
            mapping_display["Classification"] = mapping_display["Is New Commodity"].map(
                lambda is_new: "New Commodity" if is_new else "Matched Existing"
            )
            st.dataframe(
                mapping_display[
                    [
                        "Uploaded Commodity",
                        "Matched Commodity",
                        "Classification",
                        "Match Method",
                        "Confidence (%)",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )

            render_step_header(
                3,
                "Compare & Audit Summary",
                f"Audited against food_commodity_prices_clean.csv ({len(base_prices):,} records across {base_prices['Commodity'].nunique()} commodities).",
            )

            render_kpi_row(
                [
                    {
                        "label": "Uploaded Records",
                        "value": f"{match_summary.uploaded_records:,}",
                        "foot": "Total valid observations parsed",
                    },
                    {
                        "label": "Matched Existing",
                        "value": f"{match_summary.matched_records:,}",
                        "delta": f"{match_summary.match_rate_pct:.1f}% of upload",
                        "delta_tone": "neutral",
                        "foot": "Overlapping commodity & period keys",
                    },
                    {
                        "label": "Exact Matches",
                        "value": f"{match_summary.exact_matches:,}",
                        "delta": (
                            f"{match_summary.exact_agreement_pct:.1f}% agreement"
                            if match_summary.matched_records > 0
                            else None
                        ),
                        "delta_tone": "down",
                        "foot": f"Within ±₱{price_tolerance:.2f} tolerance",
                    },
                    {
                        "label": "Price Differences",
                        "value": f"{match_summary.price_differences:,}",
                        "delta": (
                            f"Max diff ₱{match_summary.max_abs_diff:,.2f}"
                            if match_summary.max_abs_diff is not None
                            else "No discrepancies"
                        ),
                        "delta_tone": "up" if match_summary.price_differences > 0 else "down",
                        "foot": "Records exceeding match tolerance",
                    },
                ],
                cols=4,
            )

            render_kpi_row(
                [
                    {
                        "label": "New Periods (Existing Item)",
                        "value": f"{match_summary.new_period_records:,}",
                        "foot": "Additional months for existing commodities",
                    },
                    {
                        "label": "New Commodity Records",
                        "value": f"{match_summary.new_commodity_records:,}",
                        "foot": "Records for newly introduced commodities",
                    },
                    {
                        "label": "Existing Only",
                        "value": f"{match_summary.existing_only_records:,}",
                        "foot": "Baseline records absent from upload",
                    },
                ],
                cols=3,
            )

            comp_df = match_summary.comparison_df
            comparable_rows = comp_df[
                comp_df["Match Status"].isin(["Exact Match", "Price Difference"])
            ]

            if not comparable_rows.empty:
                render_step_header(
                    4,
                    "Visual Comparison: Existing vs. Uploaded Prices",
                    "Inspect side-by-side series alignment for any matched commodity.",
                )
                matched_commodities = sorted(comparable_rows["Commodity"].unique())
                chart_commodity = st.selectbox(
                    "Select matched commodity to compare",
                    options=matched_commodities,
                    key="audit_chart_commodity",
                )

                chart_subset = comp_df[comp_df["Commodity"] == chart_commodity].sort_values("Period")

                compare_fig = go.Figure()
                existing_pts = chart_subset.dropna(subset=["Existing Price"])
                uploaded_pts = chart_subset.dropna(subset=["Uploaded Price"])

                compare_fig.add_trace(
                    go.Scatter(
                        x=existing_pts["Period"],
                        y=existing_pts["Existing Price"],
                        mode="lines+markers",
                        name="Existing Dataset",
                        line=dict(color=PALETTE["blue"], width=2.4),
                        marker=dict(size=5, color=PALETTE["blue"]),
                        hovertemplate="<b>Existing (%{x|%b %Y})</b>: ₱%{y:,.2f}<extra></extra>",
                    )
                )
                compare_fig.add_trace(
                    go.Scatter(
                        x=uploaded_pts["Period"],
                        y=uploaded_pts["Uploaded Price"],
                        mode="lines+markers",
                        name="Uploaded CSV",
                        line=dict(color=PALETTE["rose"], width=2.2, dash="dash"),
                        marker=dict(symbol="diamond", size=6, color=PALETTE["rose"]),
                        hovertemplate="<b>Uploaded (%{x|%b %Y})</b>: ₱%{y:,.2f}<extra></extra>",
                    )
                )

                apply_saas_chart_theme(
                    compare_fig,
                    title=f"Existing vs. Uploaded Price Comparison — {chart_commodity}",
                    xaxis_title="Month",
                    yaxis_title="Retail Price (₱)",
                    height=370,
                    show_legend=True,
                    margin=dict(l=78, r=30, t=94, b=62),
                    legend_x=0.0,
                    legend_xanchor="left",
                )
                compare_fig.update_yaxes(tickprefix="₱")
                st.plotly_chart(compare_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

            render_step_header(
                5,
                "Detailed Record-by-Record Match Report",
                "Filter discrepancies, new periods, and exact matches, or export the full audit.",
            )

            all_statuses_order = [
                "Price Difference",
                "New Record (New Period)",
                "New Record (New Commodity)",
                "Exact Match",
                "Existing Only (Missing in Upload)",
            ]
            available_statuses = [
                s for s in all_statuses_order if s in comp_df["Match Status"].values
            ]
            default_statuses = [
                s for s in available_statuses if s != "Existing Only (Missing in Upload)"
            ] or available_statuses

            filter_col1, filter_col2 = st.columns(2)
            with filter_col1:
                selected_statuses = st.multiselect(
                    "Filter by Match Status",
                    options=available_statuses,
                    default=default_statuses,
                    key="audit_status_filter",
                )
            with filter_col2:
                audit_commodities = sorted(comp_df["Commodity"].unique())
                selected_audit_commodities = st.multiselect(
                    "Filter by Commodity",
                    options=audit_commodities,
                    default=audit_commodities,
                    key="audit_commodity_filter",
                )

            filtered_comp = comp_df[
                comp_df["Match Status"].isin(selected_statuses)
                & comp_df["Commodity"].isin(selected_audit_commodities)
            ].copy()

            if filtered_comp.empty:
                st.info("No records match the current audit filters.")
            else:
                display_comp = filtered_comp.copy()
                display_comp["Period"] = display_comp["Period"].dt.strftime("%B %Y")

                st.dataframe(
                    display_comp[
                        [
                            "Match Status",
                            "Commodity",
                            "Uploaded Commodity",
                            "Period",
                            "Existing Price",
                            "Uploaded Price",
                            "Price Difference",
                            "Difference (%)",
                            "Uploaded Source",
                        ]
                    ],
                    width="stretch",
                    hide_index=True,
                )

            audit_export = comp_df.copy()
            audit_export["Period"] = audit_export["Period"].dt.strftime("%Y-%m-%d")
            st.download_button(
                label="Download Full Match & Audit Report (CSV)",
                data=audit_export.to_csv(index=False).encode("utf-8"),
                file_name="csv_match_audit_report.csv",
                mime="text/csv",
                key="download_audit_report",
            )

            render_step_header(
                6,
                "Optional: Apply Imported Data to the System",
                "Preview merged data in memory first, or save permanently with an automatic baseline backup.",
            )

            merge_mode_label = st.radio(
                "Merge rule when applying imported records",
                options=[
                    "Update existing prices & add new records (Upsert)",
                    "Add new records only (Keep all existing prices unchanged)",
                ],
                index=0,
                key="merge_strategy_radio",
            )
            merge_strategy = "upsert" if merge_mode_label.startswith("Update") else "add_only"

            records_to_add = match_summary.new_period_records + match_summary.new_commodity_records
            records_to_update = match_summary.price_differences if merge_strategy == "upsert" else 0
            has_changes = (records_to_add + records_to_update) > 0

            if has_changes:
                render_callout(
                    "Merge Impact Preview",
                    f"Under the selected rule, {records_to_update:,} existing record(s) would be updated "
                    f"and {records_to_add:,} new record(s) would be added. Indicators and monitoring "
                    "priority rankings will recalculate automatically.",
                    tone="blue",
                )
            else:
                st.success(
                    "All uploaded records already match the existing dataset under the selected rule "
                    "(0 updates, 0 new records)."
                )

            action_col1, action_col2 = st.columns(2, gap="medium")
            with action_col1:
                if st.button(
                    "Preview Merged Data in Current Session",
                    type="secondary",
                    width="stretch",
                    disabled=not has_changes,
                    key="btn_preview_merge",
                ):
                    merged_prices = merge_datasets(
                        base_prices,
                        match_summary.mapped_upload_df,
                        strategy=merge_strategy,
                    )
                    new_indicators, new_priorities, period_note = recalculate_indicators_and_priorities(
                        merged_prices
                    )
                    st.session_state["preview_active"] = True
                    st.session_state["preview_prices"] = merged_prices
                    st.session_state["preview_indicators"] = new_indicators
                    st.session_state["preview_priorities"] = new_priorities
                    st.session_state["preview_period_note"] = period_note
                    st.session_state["preview_summary_text"] = (
                        f"{records_to_update} updated, {records_to_add} added"
                    )
                    st.session_state["flash_message"] = (
                        f"Session preview activated ({records_to_update} updated, {records_to_add} added). "
                        "Explore the updated charts and rankings across the tabs."
                    )
                    st.rerun()

            with action_col2:
                confirm_permanent = st.checkbox(
                    "Confirm permanent save to project CSV files (automatic backup created first)",
                    value=False,
                    key="confirm_permanent_save",
                    disabled=not has_changes,
                )
                if st.button(
                    "Save Permanently to Project CSVs",
                    type="primary",
                    width="stretch",
                    disabled=(not has_changes) or (not confirm_permanent),
                    key="btn_permanent_save",
                ):
                    merged_prices = merge_datasets(
                        base_prices,
                        match_summary.mapped_upload_df,
                        strategy=merge_strategy,
                    )
                    new_indicators, new_priorities, _ = recalculate_indicators_and_priorities(
                        merged_prices
                    )
                    try:
                        save_merged_dataset_permanently(
                            merged_prices,
                            new_indicators,
                            new_priorities,
                        )
                    except PermissionError as err:
                        st.error(
                            f"{err} You can also use **Preview Merged Data in Current Session** "
                            "while the file is open."
                        )
                    else:
                        _reset_session_preview()
                        load_data.clear()
                        st.session_state["flash_message"] = (
                            f"Saved permanently ({records_to_update} updated, {records_to_add} added) "
                            "and recalculated commodity indicators and monitoring priorities."
                        )
                        st.rerun()

    render_section_header(title="Dataset Reset & Backup Controls")
    ctrl_col1, ctrl_col2 = st.columns(2, gap="medium")

    with ctrl_col1:
        if preview_active:
            if st.button(
                "Reset Session Preview to Saved Dataset",
                width="stretch",
                key="tab_reset_preview",
            ):
                _reset_session_preview()
                st.session_state["flash_message"] = (
                    "Session preview cleared. Showing saved project CSVs."
                )
                st.rerun()
        else:
            st.caption(
                "No active session preview. Dashboard is currently reading saved project CSV files."
            )

    with ctrl_col2:
        if has_original_backup():
            confirm_restore = st.checkbox(
                "Confirm restoring original baseline CSV files",
                value=False,
                key="confirm_restore_backup",
            )
            if st.button(
                "Restore Original Baseline CSVs",
                width="stretch",
                disabled=not confirm_restore,
                key="btn_restore_backup",
            ):
                try:
                    restored = restore_original_backup()
                except PermissionError as err:
                    st.error(str(err))
                else:
                    if restored:
                        _reset_session_preview()
                        load_data.clear()
                        st.session_state["flash_message"] = (
                            "Original baseline CSV files have been restored."
                        )
                        st.rerun()
        else:
            st.caption(
                "Original dataset is intact. A backup will be created automatically before any permanent save."
            )


# -----------------------------------------
# FOOTER
# -----------------------------------------

render_footer(coverage_start_full, coverage_end_full)
