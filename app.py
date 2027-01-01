"""Philippine Food Commodity Price Monitoring Decision Support System (DSS)."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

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
    PALETTE,
    apply_editorial_chart_theme,
    inject_styles,
    priority_tier,
    render_editorial_note,
    render_footer,
    render_kpi_row,
    render_market_pulse,
    render_masthead,
    render_priority_assessment_card,
    render_recommendations_card,
    render_section_header,
    render_sidebar_brand,
    render_sidebar_rank_card,
    render_sidebar_section_label,
    render_sidebar_status,
    render_spotlight_banner,
    render_step_header,
)

# -----------------------------------------
# PAGE CONFIGURATION & THEME
# -----------------------------------------

st.set_page_config(
    page_title="Philippine Food Commodity Price Monitoring DSS",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()

PLOTLY_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}


# -----------------------------------------
# DATA LOADING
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


# Determine active dataset (saved on disk vs. temporary session preview)
preview_active = bool(st.session_state.get("preview_active", False))

if preview_active:
    prices = st.session_state["preview_prices"].copy()
    indicators = st.session_state["preview_indicators"].copy()
    priorities = st.session_state["preview_priorities"].copy()
else:
    prices = base_prices.copy()
    indicators = base_indicators.copy()
    priorities = base_priorities.copy()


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


def _build_market_pulse_cards(
    priorities_df: pd.DataFrame,
    indicators_df: pd.DataFrame,
    prices_df: pd.DataFrame,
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
        cards.append(
            {
                "label": "Top Priority Watch",
                "headline": "Unavailable",
                "sub": "No priority data",
                "tone": "",
            }
        )

    if not indicators_df.empty and "Overall Price Change (%)" in indicators_df.columns:
        climber = indicators_df.sort_values(
            "Overall Price Change (%)", ascending=False
        ).iloc[0]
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
        cards.append(
            {
                "label": "Largest Long-Term Surge",
                "headline": "Unavailable",
                "sub": "No indicator data",
                "tone": "",
            }
        )

    if not indicators_df.empty and "Recent 3-Month Change (%)" in indicators_df.columns:
        recent_mover = indicators_df.sort_values(
            "Recent 3-Month Change (%)", ascending=False
        ).iloc[0]
        recent_pct = float(recent_mover["Recent 3-Month Change (%)"])
        cards.append(
            {
                "label": "Steepest 3-Month Rise",
                "headline": str(recent_mover["Commodity"]),
                "sub": f"{recent_pct:+.1f}% recent 3M momentum",
                "tone": "ochre" if recent_pct > 0 else "emerald",
            }
        )
    else:
        cards.append(
            {
                "label": "Steepest 3-Month Rise",
                "headline": "Unavailable",
                "sub": "No indicator data",
                "tone": "",
            }
        )

    if not indicators_df.empty and "Price Variability CV (%)" in indicators_df.columns:
        volatile = indicators_df.sort_values(
            "Price Variability CV (%)", ascending=False
        ).iloc[0]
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
        cards.append(
            {
                "label": "Monitored Basket",
                "headline": f"{prices_df['Commodity'].nunique()} Commodities",
                "sub": f"{len(prices_df):,} monthly records",
                "tone": "emerald",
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
) -> go.Figure:
    fig = go.Figure()

    primary_df = prices_df[
        (prices_df["Commodity"] == selected_commodity)
        & (prices_df["Period"] >= pd.Timestamp(start_date))
        & (prices_df["Period"] <= pd.Timestamp(end_date))
    ].sort_values("Period")

    if not compare_commodities:
        # Rich single-commodity editorial area chart with average reference & peak/trough markers
        fig.add_trace(
            go.Scatter(
                x=primary_df["Period"],
                y=primary_df["Retail Price"],
                mode="lines+markers",
                name=selected_commodity,
                line=dict(color=PALETTE["emerald"], width=2.7),
                marker=dict(
                    size=5.5,
                    color=PALETTE["emerald"],
                    line=dict(color="#FFFFFF", width=1.2),
                ),
                fill="tozeroy",
                fillcolor=PALETTE["emerald_fill"],
                hovertemplate="<b>%{x|%b %Y}</b><br>Retail Price: %{y:,.2f}<extra></extra>",
            )
        )

        avg_val = primary_df["Retail Price"].mean()
        if pd.notna(avg_val):
            fig.add_hline(
                y=avg_val,
                line_dash="dot",
                line_width=1.5,
                line_color=PALETTE["ink_muted"],
                annotation_text=f" Period Avg: {avg_val:,.2f} ",
                annotation_position="top left",
                annotation_bgcolor="rgba(255,255,255,0.88)",
                annotation_font=dict(size=11, color=PALETTE["ink_muted"]),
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
                    text=[f"Peak {peak_row['Retail Price']:,.2f}"],
                    textposition="top center",
                    textfont=dict(size=11, color=PALETTE["terracotta"]),
                    marker=dict(
                        symbol="diamond",
                        size=10,
                        color=PALETTE["terracotta"],
                        line=dict(color="#FFFFFF", width=1.8),
                    ),
                    hovertemplate="<b>Period Peak (%{x|%b %Y})</b><br>%{y:,.2f}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[low_row["Period"]],
                    y=[low_row["Retail Price"]],
                    mode="markers+text",
                    name="Low",
                    text=[f"Low {low_row['Retail Price']:,.2f}"],
                    textposition="bottom center",
                    textfont=dict(size=11, color=PALETTE["slate"]),
                    marker=dict(
                        symbol="circle",
                        size=9,
                        color=PALETTE["slate"],
                        line=dict(color="#FFFFFF", width=1.8),
                    ),
                    hovertemplate="<b>Period Low (%{x|%b %Y})</b><br>%{y:,.2f}<extra></extra>",
                )
            )

        y_min = float(primary_df["Retail Price"].min())
        y_max = float(primary_df["Retail Price"].max())
        y_span = max(y_max - y_min, y_max * 0.1, 1.0)
        fig.update_yaxes(range=[max(0.0, y_min - y_span * 0.22), y_max + y_span * 0.22])

        yaxis_label = "Retail Price (PSA Unit)"
        chart_title = "Monthly Retail Price Trajectory"
    else:
        # Multi-commodity comparison
        all_selected = [selected_commodity] + compare_commodities
        series_colors = [PALETTE["emerald"]] + COMPARISON_SERIES_COLORS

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
                hover_tpl = "<b>" + comm + "</b>: %{y:,.2f}<extra></extra>"

            is_primary = idx == 0
            fig.add_trace(
                go.Scatter(
                    x=sub["Period"],
                    y=y_vals,
                    mode="lines+markers" if is_primary else "lines",
                    name=comm,
                    line=dict(
                        color=series_colors[idx % len(series_colors)],
                        width=2.8 if is_primary else 2.0,
                        dash="solid",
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
                annotation_bgcolor="rgba(255,255,255,0.88)",
                annotation_font=dict(size=11, color=PALETTE["ink_muted"]),
            )
            yaxis_label = "Indexed Price (Start = 100)"
            chart_title = "Indexed Peer Comparison"
        else:
            yaxis_label = "Retail Price (PSA Unit)"
            chart_title = "Retail Price Comparison"

    apply_editorial_chart_theme(
        fig,
        title=chart_title,
        xaxis_title="Month",
        yaxis_title=yaxis_label,
        height=445,
        show_legend=True,
        margin=dict(l=78, r=32, t=104, b=66),
        legend_x=1.0,
        legend_xanchor="right",
    )

    fig.update_xaxes(
        rangeselector=dict(
            x=0.0,
            xanchor="left",
            y=1.03,
            yanchor="bottom",
            bgcolor=PALETTE["surface_soft"],
            activecolor="#D6E9DF",
            bordercolor=PALETTE["axis_line"],
            borderwidth=1,
            font=dict(size=11, color=PALETTE["ink_primary"]),
            buttons=[
                dict(count=6, label="6M", step="month", stepmode="backward"),
                dict(count=1, label="1Y", step="year", stepmode="backward"),
                dict(count=3, label="3Y", step="year", stepmode="backward"),
                dict(step="all", label="All"),
            ],
        )
    )
    return fig


def _build_forecast_chart(
    monthly_prices: pd.Series,
    backtest_forecast: pd.Series,
    forecast_month: pd.Period,
    next_month_forecast: float,
    selected_commodity: str,
) -> go.Figure:
    fig = go.Figure()

    actual_x = monthly_prices.index.to_timestamp()
    actual_y = monthly_prices.values

    bt_valid = backtest_forecast.dropna()
    bt_x = bt_valid.index.to_timestamp()
    bt_y = bt_valid.values

    last_actual_ts = monthly_prices.index[-1].to_timestamp()
    last_actual_val = float(monthly_prices.iloc[-1])
    next_ts = forecast_month.to_timestamp()

    # Actual series
    fig.add_trace(
        go.Scatter(
            x=actual_x,
            y=actual_y,
            mode="lines+markers",
            name="Actual Price",
            line=dict(color=PALETTE["emerald"], width=2.5),
            marker=dict(size=4.5, color=PALETTE["emerald"]),
            fill="tozeroy",
            fillcolor="rgba(27, 94, 67, 0.07)",
            hovertemplate="<b>Actual (%{x|%b %Y})</b>: %{y:,.2f}<extra></extra>",
        )
    )

    # Historical 1-month-ahead backtest series
    fig.add_trace(
        go.Scatter(
            x=bt_x,
            y=bt_y,
            mode="lines",
            name="3-Month MA Backtest",
            line=dict(color=PALETTE["ochre"], width=2.0, dash="dot"),
            hovertemplate="<b>Backtest Est. (%{x|%b %Y})</b>: %{y:,.2f}<extra></extra>",
        )
    )

    # Dotted bridge into next-month projection
    fig.add_trace(
        go.Scatter(
            x=[last_actual_ts, next_ts],
            y=[last_actual_val, next_month_forecast],
            mode="lines",
            showlegend=False,
            line=dict(color=PALETTE["terracotta"], width=2.2, dash="dash"),
            hoverinfo="skip",
        )
    )

    # Next-month forecast marker
    fig.add_trace(
        go.Scatter(
            x=[next_ts],
            y=[next_month_forecast],
            mode="markers+text",
            name=f"Forecast ({forecast_month.strftime('%b %Y')})",
            text=[f"{next_month_forecast:,.2f}"],
            textposition="top center",
            textfont=dict(size=11.5, color=PALETTE["terracotta"]),
            marker=dict(
                symbol="diamond",
                size=11.5,
                color=PALETTE["terracotta"],
                line=dict(color="#FFFFFF", width=2),
            ),
            hovertemplate=(
                f"<b>Estimated {forecast_month.strftime('%B %Y')}</b>: "
                "%{y:,.2f}<extra></extra>"
            ),
        )
    )

    all_vals = pd.concat([monthly_prices.dropna(), pd.Series([next_month_forecast])])
    y_min, y_max = float(all_vals.min()), float(all_vals.max())
    y_span = max(y_max - y_min, y_max * 0.1, 1.0)
    fig.update_yaxes(range=[max(0.0, y_min - y_span * 0.16), y_max + y_span * 0.22])

    apply_editorial_chart_theme(
        fig,
        title="Actual Retail Price vs. 3-Month Moving Average",
        xaxis_title="Month",
        yaxis_title="Retail Price (PSA Unit)",
        height=445,
        show_legend=True,
        margin=dict(l=78, r=42, t=102, b=66),
        legend_x=0.0,
        legend_xanchor="left",
    )
    return fig


def _build_residuals_chart(evaluation: pd.DataFrame) -> go.Figure:
    residuals = evaluation["Actual Price"] - evaluation["Forecast Price"]
    x_ts = residuals.index.to_timestamp()
    colors = [
        PALETTE["terracotta"] if v >= 0 else PALETTE["emerald"]
        for v in residuals.values
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=x_ts,
                y=residuals.values,
                marker_color=colors,
                marker_line_width=0,
                opacity=0.86,
                hovertemplate="<b>%{x|%b %Y}</b><br>Error (Actual − Forecast): %{y:+,.2f}<extra></extra>",
            )
        ]
    )
    fig.add_hline(y=0, line_color=PALETTE["axis_line"], line_width=1.2)

    apply_editorial_chart_theme(
        fig,
        title="Monthly Backtesting Residuals (Actual − Forecast)",
        xaxis_title="Month",
        yaxis_title="Price Error",
        height=320,
        show_legend=False,
        margin=dict(l=78, r=32, t=72, b=64),
    )
    return fig


def _short_commodity_label(name: str) -> str:
    """Compact label for scatter plots while full names remain in hover tooltips."""
    cleaned = str(name)
    if "(" in cleaned:
        cleaned = cleaned.split("(")[0].strip()
    if "," in cleaned:
        cleaned = cleaned.split(",")[0].strip()
    return cleaned


def _build_ranking_chart(priorities_df: pd.DataFrame, selected_commodity: str) -> go.Figure:
    ranking = priorities_df.sort_values("Monitoring Priority Score", ascending=True)
    bar_colors = [priority_tier(float(s))[2] for s in ranking["Monitoring Priority Score"]]
    line_widths = [
        2.5 if c == selected_commodity else 0
        for c in ranking["Commodity"]
    ]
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
                textfont=dict(
                    family="JetBrains Mono, monospace",
                    size=11.5,
                    color=PALETTE["ink_primary"],
                ),
                hovertemplate="<b>%{y}</b><br>Monitoring Priority Score: %{x:.2f} / 100<extra></extra>",
            )
        ]
    )

    apply_editorial_chart_theme(
        fig,
        title="Composite Priority Score Ranking (0–100)",
        xaxis_title="Monitoring Priority Score",
        yaxis_title="",
        height=max(460, len(ranking) * 38 + 115),
        show_legend=False,
        margin=dict(l=24, r=54, t=72, b=66),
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
    border_widths = [3.0 if c == selected_commodity else 1.4 for c in df["Commodity"]]
    border_colors = [
        PALETTE["ink_primary"] if c == selected_commodity else "#FFFFFF"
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
                    opacity=0.88,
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

    # Collision-avoiding label annotations in approximate pixel space
    plot_w, plot_h = 410.0, 340.0
    placed_boxes: list[tuple[float, float, float, float]] = []

    def _to_px(xv: float, yv: float) -> tuple[float, float]:
        px = ((xv - x_lo) / max(x_hi - x_lo, 1e-6)) * plot_w
        py = ((y_hi - yv) / max(y_hi - y_lo, 1e-6)) * plot_h
        return px, py

    # Register marker circles as soft obstacles so labels don't sit on other dots
    marker_px = [
        _to_px(float(r["Overall Price Change (%)"]), float(r["Price Variability CV (%)"]))
        for _, r in df.iterrows()
    ]

    candidate_offsets = [
        (0, -22),
        (0, 22),
        (36, 0),
        (-36, 0),
        (34, -22),
        (-34, -22),
        (34, 22),
        (-34, 22),
        (0, -38),
        (0, 38),
        (54, -18),
        (-54, -18),
        (54, 20),
        (-54, 20),
        (46, -38),
        (-46, -38),
        (46, 38),
        (-46, 38),
        (70, 0),
        (-70, 0),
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

        best_offset = (0, -22)
        best_penalty = float("inf")
        best_box = (px - lbl_w / 2, px + lbl_w / 2, py - 22 - lbl_h / 2, py - 22 + lbl_h / 2)

        for ax, ay in candidate_offsets:
            cx, cy = px + ax, py + ay
            box = (cx - lbl_w / 2, cx + lbl_w / 2, cy - lbl_h / 2, cy + lbl_h / 2)

            penalty = 0.0
            # Keep inside plot bounds
            if box[0] < 4:
                penalty += (4 - box[0]) * 12
            if box[1] > plot_w - 4:
                penalty += (box[1] - (plot_w - 4)) * 12
            if box[2] < 4:
                penalty += (4 - box[2]) * 12
            if box[3] > plot_h - 4:
                penalty += (box[3] - (plot_h - 4)) * 12

            # Avoid overlapping already-placed labels
            for ob in placed_boxes:
                ox = max(0.0, min(box[1], ob[1]) - max(box[0], ob[0]) + 4.0)
                oy = max(0.0, min(box[3], ob[3]) - max(box[2], ob[2]) + 3.0)
                if ox > 0 and oy > 0:
                    penalty += ox * oy * 2.5

            # Avoid sitting on top of any marker center
            for m_idx, (mx, my) in enumerate(marker_px):
                if m_idx == idx:
                    continue
                if box[0] - 8 <= mx <= box[1] + 8 and box[2] - 8 <= my <= box[3] + 8:
                    penalty += 350.0

            # Slight preference for shorter offset distance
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
            arrowwidth=1 if dist > 26 else 0.1,
            arrowcolor="rgba(138, 152, 145, 0.65)" if dist > 26 else "rgba(0, 0, 0, 0)",
            ax=best_offset[0],
            ay=best_offset[1],
            font=dict(
                size=10.5,
                color=PALETTE["ink_primary"] if is_selected else PALETTE["ink_secondary"],
            ),
            bgcolor="rgba(255,255,255,0.82)",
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
            annotation_bgcolor="rgba(255,255,255,0.88)",
            annotation_font=dict(size=10.5, color=PALETTE["ink_muted"]),
        )

    apply_editorial_chart_theme(
        fig,
        title="Inflation vs. Volatility Matrix",
        xaxis_title="Overall Price Change (%)",
        yaxis_title="Price Variability CV (%)",
        height=max(460, len(df) * 38 + 115),
        show_legend=False,
        margin=dict(l=74, r=28, t=72, b=66),
    )
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(range=[x_lo, x_hi], showgrid=True, gridcolor=PALETTE["grid"])
    fig.update_yaxes(range=[y_lo, y_hi])
    return fig


# -----------------------------------------
# SIDEBAR CONTROLS & STATUS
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

# Priority standing preview inside sidebar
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

render_sidebar_rank_card(
    commodity=selected_commodity,
    score=sel_score,
    rank=sel_rank,
    total=len(priorities),
)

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
    st.sidebar.caption(f"Showing full coverage: {coverage_start} – {coverage_end}")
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

render_sidebar_section_label("Peer Comparison (Optional)")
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
        "Normalize to Base 100 (Indexed Growth)",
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
    if st.sidebar.button(
        "Reset Session Preview",
        key="sidebar_reset_preview",
        width="stretch",
    ):
        _reset_session_preview()
        st.session_state["flash_message"] = "Reset to the saved project dataset."
        st.rerun()


# -----------------------------------------
# MAIN HEADER & MARKET PULSE
# -----------------------------------------

render_masthead(
    coverage_start=coverage_start_full,
    coverage_end=coverage_end_full,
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
        render_editorial_note(
            "Session Preview Mode Active",
            "Displaying merged CSV data in memory only. Project CSV files on disk have not been modified."
            + detail_str,
            tone="ochre",
        )
    with banner_col2:
        if st.button(
            "Reset to Saved Data",
            key="banner_reset_preview",
            width="stretch",
        ):
            _reset_session_preview()
            st.session_state["flash_message"] = "Reset to the saved project dataset."
            st.rerun()

render_market_pulse(_build_market_pulse_cards(priorities, indicators, prices))


# -----------------------------------------
# VALIDATE DATE SELECTION ONCE
# -----------------------------------------

valid_date_selection = True
start_date, end_date = min_date, max_date

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    valid_date_selection = False
else:
    start_date, end_date = selected_dates
    if start_date > end_date:
        valid_date_selection = False

filtered = pd.DataFrame()
if valid_date_selection:
    filtered = prices[
        (prices["Commodity"] == selected_commodity)
        & (prices["Period"] >= pd.Timestamp(start_date))
        & (prices["Period"] <= pd.Timestamp(end_date))
    ].sort_values("Period")


# -----------------------------------------
# NAVIGATION TABS
# -----------------------------------------

tab_spotlight, tab_forecast, tab_rankings, tab_import = st.tabs(
    [
        "Commodity Spotlight",
        "Forecast & Backtesting",
        "Market Rankings & Data",
        "CSV Import & Audit",
    ]
)


# =========================================
# TAB 1: COMMODITY SPOTLIGHT
# =========================================

with tab_spotlight:
    if not valid_date_selection:
        if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
            st.warning("Please select both a start date and an end date in the sidebar.")
        else:
            st.error("The start date cannot be later than the end date.")
    elif filtered.empty:
        st.warning("No price records are available for this commodity and period selection.")
    else:
        period_str = (
            f"{filtered.iloc[0]['Period'].strftime('%B %Y')} – "
            f"{filtered.iloc[-1]['Period'].strftime('%B %Y')}"
        )

        render_spotlight_banner(
            commodity=selected_commodity,
            period_label=period_str,
            score=sel_score,
            rank=sel_rank,
            total=len(priorities),
        )

        first_price = float(filtered.iloc[0]["Retail Price"])
        latest_price = float(filtered.iloc[-1]["Retail Price"])
        latest_month_str = filtered.iloc[-1]["Period"].strftime("%B %Y")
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
            vol_str, vol_tag, vol_tone = f"{variability:.2f}%", "Relatively steady", "down"

        render_kpi_row(
            [
                {
                    "label": "Latest Retail Price",
                    "value": f"{latest_price:,.2f}",
                    "delta": mom_delta_str,
                    "delta_tone": mom_tone,
                    "foot": f"As of {latest_month_str} (PSA unit)",
                },
                {
                    "label": "Period Price Change",
                    "value": period_change_str,
                    "delta": f"{latest_price - first_price:+,.2f}",
                    "delta_tone": period_delta_tone,
                    "foot": f"From {first_price:,.2f} in {first_month_str}",
                },
                {
                    "label": "Period Average",
                    "value": f"{average_price:,.2f}",
                    "delta": f"{min_price:,.1f}–{max_price:,.1f}",
                    "delta_tone": "neutral",
                    "foot": "Min–max observed range in window",
                },
                {
                    "label": "Price Variability (CV)",
                    "value": vol_str,
                    "delta": vol_tag,
                    "delta_tone": vol_tone,
                    "foot": f"{len(filtered):,} monthly observations",
                },
            ],
            cols=4,
        )

        # Historical Price Trend Chart
        trend_fig = _build_trend_chart(
            prices_df=prices,
            selected_commodity=selected_commodity,
            start_date=start_date,
            end_date=end_date,
            compare_commodities=compare_commodities,
            indexed_mode=indexed_comparison,
        )
        st.plotly_chart(trend_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        st.caption(
            "Price values are displayed as recorded in the Philippine Statistics Authority (PSA) dataset. "
            "Refer to original PSA metadata for the applicable retail unit."
        )

        # Two-Column Priority Assessment & Decision Support Advisory
        render_section_header(
            eyebrow="Monitoring Intelligence",
            title="Priority Assessment & Advisory",
            subtitle="Weighted evaluation of long-term appreciation, recent momentum, and historical price dispersion.",
        )

        if not selected_priority.empty:
            priority_row = selected_priority.iloc[0]
            overall_score = float(priority_row.get("Overall Increase Score", 0.0))
            recent_score = float(priority_row.get("Recent Increase Score", 0.0))
            variability_score = float(priority_row.get("Variability Score", 0.0))

            advisory_items: list[tuple[str, str, str]] = []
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
                        "Pay attention to recurring historical price swings and cross-check seasonal supply observations.",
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
        eyebrow="Predictive Analysis",
        title=f"3-Month Moving Average Forecast — {selected_commodity}",
        subtitle=(
            "Estimates the next month's retail price from the latest three consecutive monthly "
            "observations and validates historical accuracy via one-month-ahead backtesting."
        ),
        tight=True,
    )

    commodity_history = prices[prices["Commodity"] == selected_commodity].copy()
    if commodity_history.empty:
        st.warning("No historical records available for this commodity.")
    else:
        commodity_history["Month"] = commodity_history["Period"].dt.to_period("M")
        monthly_prices = commodity_history.groupby("Month")["Retail Price"].mean()

        all_months = pd.period_range(
            start=monthly_prices.index.min(),
            end=monthly_prices.index.max(),
            freq="M",
        )
        monthly_prices = monthly_prices.reindex(all_months)

        backtest_forecast = (
            monthly_prices.rolling(window=3, min_periods=3).mean().shift(1)
        )

        evaluation = pd.DataFrame(
            {
                "Actual Price": monthly_prices,
                "Forecast Price": backtest_forecast,
            }
        ).dropna()

        last_three_months = monthly_prices.tail(3)

        if len(last_three_months) == 3 and last_three_months.notna().all():
            next_month_forecast = float(last_three_months.mean())
            forecast_month = monthly_prices.index[-1] + 1
            latest_actual = float(monthly_prices.iloc[-1])

            est_diff_pct = (
                ((next_month_forecast - latest_actual) / latest_actual) * 100
                if latest_actual != 0
                else 0.0
            )
            est_tone = "up" if est_diff_pct > 0.2 else ("down" if est_diff_pct < -0.2 else "neutral")

            mae = (
                float((evaluation["Actual Price"] - evaluation["Forecast Price"]).abs().mean())
                if not evaluation.empty
                else None
            )
            mape = (
                float(
                    (
                        (evaluation["Actual Price"] - evaluation["Forecast Price"]).abs()
                        / evaluation["Actual Price"].abs()
                    ).mean()
                    * 100
                )
                if not evaluation.empty
                else None
            )

            if mape is None:
                acc_badge, acc_tone = None, "neutral"
            elif mape <= 5.0:
                acc_badge, acc_tone = "Tight fit", "down"
            elif mape <= 12.0:
                acc_badge, acc_tone = "Moderate error", "ochre"
            else:
                acc_badge, acc_tone = "High variance", "up"

            render_kpi_row(
                [
                    {
                        "label": f"Estimate · {forecast_month.strftime('%b %Y')}",
                        "value": f"{next_month_forecast:,.2f}",
                        "delta": f"{est_diff_pct:+.2f}% vs latest",
                        "delta_tone": est_tone,
                        "foot": f"Mean of last 3 months (latest actual: {latest_actual:,.2f})",
                    },
                    {
                        "label": "Backtesting MAE",
                        "value": f"{mae:,.2f}" if mae is not None else "N/A",
                        "delta": "Avg abs error",
                        "delta_tone": "neutral",
                        "foot": "Mean absolute deviation in price units",
                    },
                    {
                        "label": "Backtesting MAPE",
                        "value": f"{mape:.2f}%" if mape is not None else "N/A",
                        "delta": acc_badge,
                        "delta_tone": acc_tone,
                        "foot": "Lower values reflect stronger historical accuracy",
                    },
                    {
                        "label": "Evaluated Periods",
                        "value": f"{len(evaluation):,}",
                        "delta": "1-month ahead",
                        "delta_tone": "neutral",
                        "foot": "Historical backtesting checkpoints",
                    },
                ],
                cols=4,
            )

            forecast_fig = _build_forecast_chart(
                monthly_prices=monthly_prices,
                backtest_forecast=backtest_forecast,
                forecast_month=forecast_month,
                next_month_forecast=next_month_forecast,
                selected_commodity=selected_commodity,
            )
            st.plotly_chart(forecast_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

            if not evaluation.empty:
                residuals_fig = _build_residuals_chart(evaluation)
                st.plotly_chart(residuals_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

            render_editorial_note(
                "Forecasting Method & Interpretation",
                "Uses a simple three-month moving average across the commodity's full continuous monthly "
                "series. Earlier dashed points represent historical one-month-ahead backtests; the terracotta "
                "diamond marks the projected next-month estimate. Forecasts are analytical estimates, not "
                "actual PSA observations or guaranteed market prices.",
                tone="emerald",
            )
        else:
            st.warning(
                "A forecast cannot be generated because the selected commodity does not have "
                "three consecutive monthly price observations at the end of its available history."
            )


# =========================================
# TAB 3: MARKET RANKINGS & DATA
# =========================================

with tab_rankings:
    render_section_header(
        eyebrow="Cross-Commodity Comparison",
        title="All Commodities: Monitoring Priority Ranking",
        subtitle=(
            "Compare relative monitoring urgency across the full PSA commodity basket. "
            f"Currently highlighted: {selected_commodity}."
        ),
        tight=True,
    )

    if not priorities.empty:
        rank_col, matrix_col = st.columns([1.22, 1.0], gap="medium")
        with rank_col:
            ranking_fig = _build_ranking_chart(priorities, selected_commodity)
            st.plotly_chart(ranking_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
        with matrix_col:
            matrix_fig = _build_priority_matrix_chart(priorities, selected_commodity)
            if matrix_fig is not None:
                st.plotly_chart(matrix_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

        # Enriched Priority Standings Table
        standings = priorities.copy()
        standings["Monitoring Tier"] = standings["Monitoring Priority Score"].apply(
            lambda s: priority_tier(float(s))[0]
        )

        preferred_cols = [
            "Priority Rank",
            "Commodity",
            "Monitoring Tier",
            "Monitoring Priority Score",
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

    # Filtered Price Records & Export
    render_section_header(
        eyebrow="Underlying Observations",
        title=f"Filtered Price Records — {selected_commodity}",
        subtitle="National monthly retail prices matching your sidebar commodity and period selection.",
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
                "Retail Price": st.column_config.NumberColumn("Retail Price", format="%.2f"),
            },
        )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            price_csv = filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Filtered Price Records (CSV)",
                data=price_csv,
                file_name=f"{selected_commodity}_price_records.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl_col2:
            priority_csv = priorities.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Priority Rankings (CSV)",
                data=priority_csv,
                file_name="commodity_priority_rankings.csv",
                mime="text/csv",
                width="stretch",
            )
    else:
        st.info("Adjust your sidebar date selection to view and download filtered price records.")

    # Methodology & About
    render_section_header(
        eyebrow="Documentation",
        title="Methodology, Scope & Governance",
    )

    doc_col1, doc_col2 = st.columns(2, gap="medium")
    with doc_col1:
        with st.expander("Methodology and Data Limitations", expanded=False):
            st.markdown(
                """
                **Data source:** Philippine Statistics Authority (PSA) retail price datasets used in this project.

                **Coverage:** Selected food commodities, January 2020 to November 2026 (or updated range if CSV data is imported), subject to data availability.

                **Comparison period for priority indicators:** Common comparison period across monitored commodities (January 2020 to October 2026 for the baseline commodities).

                **Priority formula:**
                - Overall price increase: **40%**
                - Recent three-month price increase: **30%**
                - Price variability (CV): **30%**

                Negative price changes are assigned zero increase scores before normalization. The scores are relative to the selected commodities and are not official government classifications.

                **Limitations:**
                - Data represent national-level observations, not individual cities or municipalities.
                - Bangus has no November 2026 observation in the baseline dataset.
                - The priority score supports monitoring decisions and does not establish the causes of price changes.
                - One-month-ahead forecasts use a simple three-month moving average and are estimates, not actual future market prices.
                - Forecast accuracy is evaluated using historical backtesting with MAE and MAPE.
                - Interpret prices using the original PSA unit and methodology.
                """
            )

    with doc_col2:
        with st.expander("About This Decision Support System", expanded=False):
            st.markdown(
                """
                **Project Overview**

                The Philippine Food Commodity Price Monitoring DSS is an academic prototype designed to analyze historical retail prices of selected food commodities in the Philippines.

                **Dataset Coverage**
                - Selected food commodities (baseline PSA commodities, expandable via CSV import)
                - Monthly national-level retail price observations
                - Publicly available PSA data

                **Decision Support Purpose**

                Identifies commodities that may require closer monitoring based on long-term appreciation (40%), recent three-month movement (30%), and historical price variability (30%).

                **Responsible Use**

                The monitoring priority score is a project-defined analytical measure, not an official government classification. All forecasts and recommendations support human decision-making and do not automatically determine government policy actions.
                """
            )


# =========================================
# TAB 4: CSV IMPORT & AUDIT
# =========================================

with tab_import:
    render_section_header(
        eyebrow="Dataset Ingestion & Reconciliation",
        title="Import CSV & Match Against Existing Dataset",
        subtitle=(
            "Upload one or more CSV files to match and audit records against food_commodity_prices_clean.csv. "
            "Runs in safe Compare / Audit Mode by default—nothing is modified until you explicitly preview or save."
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
            "Exact Match Tolerance",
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
            # Step 1: Uploaded File Summary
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

            # Step 2: Commodity Matching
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

            # Step 3: Compare & Audit Summary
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
                        "foot": f"Within ±{price_tolerance:.2f} tolerance",
                    },
                    {
                        "label": "Price Differences",
                        "value": f"{match_summary.price_differences:,}",
                        "delta": (
                            f"Max diff {match_summary.max_abs_diff:,.2f}"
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

            # Step 4: Visual Comparison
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
                        line=dict(color=PALETTE["emerald"], width=2.4),
                        marker=dict(size=5.5, color=PALETTE["emerald"]),
                    )
                )
                compare_fig.add_trace(
                    go.Scatter(
                        x=uploaded_pts["Period"],
                        y=uploaded_pts["Uploaded Price"],
                        mode="lines+markers",
                        name="Uploaded CSV",
                        line=dict(color=PALETTE["terracotta"], width=2.2, dash="dash"),
                        marker=dict(symbol="diamond", size=6, color=PALETTE["terracotta"]),
                    )
                )

                apply_editorial_chart_theme(
                    compare_fig,
                    title=f"Existing vs. Uploaded Price Comparison — {chart_commodity}",
                    xaxis_title="Month",
                    yaxis_title="Retail Price",
                    height=380,
                    show_legend=True,
                )
                st.plotly_chart(compare_fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

            # Step 5: Filterable Audit Table
            render_step_header(
                5,
                "Detailed Record-by-Record Match Report",
                "Filter discrepancies, new periods, and exact matches, or export the full reconciliation audit.",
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

            # Step 6: Optional Apply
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
                render_editorial_note(
                    "Merge Impact Preview",
                    f"Under the selected rule, {records_to_update:,} existing record(s) would be updated "
                    f"and {records_to_add:,} new record(s) would be added. Indicators and monitoring "
                    "priority rankings will recalculate automatically.",
                    tone="emerald",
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

    # Always-accessible Dataset Reset & Backup Controls
    render_section_header(
        eyebrow="Safety & Recovery",
        title="Dataset Reset & Backup Controls",
    )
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
# EDITORIAL FOOTER
# -----------------------------------------

render_footer(coverage_start_full, coverage_end_full)
