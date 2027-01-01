"""Modern SaaS Light UI components and unified Inter Plotly theming for the Food Price DSS."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Mapping, Sequence

import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PALETTE = {
    "canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "subtle": "#F1F5F9",
    "ink_primary": "#0F172A",
    "ink_secondary": "#334155",
    "ink_muted": "#64748B",
    "grid": "#EEF2F6",
    "axis_line": "#CBD5E1",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "blue_fill": "rgba(37, 99, 235, 0.09)",
    "emerald": "#059669",
    "emerald_fill": "rgba(5, 150, 105, 0.09)",
    "amber": "#D97706",
    "amber_fill": "rgba(217, 119, 6, 0.10)",
    "rose": "#E11D48",
    "rose_fill": "rgba(225, 29, 72, 0.10)",
    "slate": "#475569",
    "indigo": "#4F46E5",
    "teal": "#0D9488",
}

COMPARISON_SERIES_COLORS = [
    PALETTE["emerald"],
    PALETTE["amber"],
    PALETTE["rose"],
    PALETTE["teal"],
]


def _esc(value: object) -> str:
    return html.escape("" if value is None else str(value))


def inject_styles() -> None:
    """Inject the Modern SaaS Light CSS with unified Inter typography."""
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def priority_tier(score: float | None) -> tuple[str, str, str]:
    """Classify a 0-100 monitoring priority score into (label, css_class, hex_color)."""
    if score is None:
        return ("Unscored", "tier-neutral", PALETTE["ink_muted"])
    if score >= 60:
        return ("High Priority", "tier-high", PALETTE["rose"])
    if score >= 30:
        return ("Elevated Watch", "tier-elevated", PALETTE["amber"])
    return ("Routine Monitoring", "tier-routine", PALETTE["emerald"])


def render_sidebar_brand() -> None:
    svg_icon = (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M3 17l6-6 4 4 8-8"/>'
        '<path d="M17 7h4v4"/>'
        '<path d="M3 21h18"/>'
        '</svg>'
    )
    markup = (
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-row">'
        f'<div class="sidebar-emblem">{svg_icon}</div>'
        '<div>'
        '<div class="sidebar-brand-title">PH Food Price DSS</div>'
        '<div class="sidebar-brand-sub">PSA Retail Monitor</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.sidebar.markdown(markup, unsafe_allow_html=True)


def render_sidebar_section_label(text: str) -> None:
    st.sidebar.markdown(
        f'<div class="sidebar-section-label">{_esc(text)}</div>',
        unsafe_allow_html=True,
    )


def render_sidebar_rank_card(
    commodity: str,
    score: float | None,
    rank: int | None,
    total: int,
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)
    score_html = (
        f'<div class="sidebar-rank-score">{score:.2f}<span class="sidebar-rank-denom"> / 100</span></div>'
        if score is not None
        else '<div class="sidebar-rank-score">N/A</div>'
    )
    rank_str = (
        f"Rank #{rank} of {total} commodities"
        if rank is not None
        else "Priority score unavailable"
    )
    markup = (
        '<div class="sidebar-rank-card">'
        '<div class="sidebar-rank-label">Priority Standing</div>'
        '<div class="sidebar-rank-mid">'
        f'{score_html}'
        f'<span class="tier-badge {tier_cls}">{_esc(tier_label)}</span>'
        '</div>'
        f'<div class="sidebar-rank-meta">{_esc(rank_str)}</div>'
        '</div>'
    )
    st.sidebar.markdown(markup, unsafe_allow_html=True)


def render_sidebar_status(
    preview_active: bool,
    commodity_count: int,
    record_count: int,
    coverage_start: str,
    coverage_end: str,
) -> None:
    dot_cls = "status-dot-preview" if preview_active else "status-dot-saved"
    mode_label = "Session Preview" if preview_active else "Saved Project CSVs"
    markup = (
        '<div class="sidebar-status-card">'
        '<div class="status-mode-row">'
        f'<span class="status-dot {dot_cls}"></span>'
        f'<span>{_esc(mode_label)}</span>'
        '</div>'
        f'<div class="status-coverage">{_esc(coverage_start)} &ndash; {_esc(coverage_end)}</div>'
        '<div class="status-meta-grid">'
        '<div>'
        f'<div class="status-meta-val">{commodity_count:,}</div>'
        '<div class="status-meta-lbl">Commodities</div>'
        '</div>'
        '<div>'
        f'<div class="status-meta-val">{record_count:,}</div>'
        '<div class="status-meta-lbl">Records</div>'
        '</div>'
        '</div>'
        '</div>'
    )
    st.sidebar.markdown(markup, unsafe_allow_html=True)


def render_page_header(
    coverage_start: str,
    coverage_end: str,
    commodity_count: int,
    record_count: int,
    preview_active: bool,
) -> None:
    dot_cls = "meta-pill-dot meta-pill-dot-preview" if preview_active else "meta-pill-dot"
    mode_text = "Session Preview" if preview_active else "PSA Baseline"
    markup = (
        '<div class="page-header">'
        '<div>'
        '<h1 class="page-header-title">Philippine Food Commodity Price Monitor</h1>'
        '<p class="page-header-sub">'
        'Decision support dashboard for national retail price tracking, short-term forecasting, and CSV dataset auditing.'
        '</p>'
        '</div>'
        '<div class="page-header-pills">'
        f'<span class="meta-pill"><span class="{dot_cls}"></span>{_esc(mode_text)}</span>'
        f'<span class="meta-pill">{_esc(coverage_start)} &ndash; {_esc(coverage_end)}</span>'
        f'<span class="meta-pill">{commodity_count} items &middot; {record_count:,} records</span>'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_market_pulse(cards: Sequence[Mapping[str, str]]) -> None:
    """Render the 4-column market-wide snapshot bar."""
    items_html = []
    for card in cards:
        tone = card.get("tone", "")
        sub_cls = f"pulse-sub pulse-sub-{tone}" if tone else "pulse-sub"
        items_html.append(
            '<div class="pulse-item">'
            f'<div class="pulse-label">{_esc(card.get("label", ""))}</div>'
            f'<div class="pulse-headline" title="{_esc(card.get("headline", ""))}">{_esc(card.get("headline", ""))}</div>'
            f'<div class="{sub_cls}">{_esc(card.get("sub", ""))}</div>'
            '</div>'
        )
    st.markdown(f'<div class="pulse-grid">{"".join(items_html)}</div>', unsafe_allow_html=True)


def render_commodity_bar(
    commodity: str,
    period_label: str,
    score: float | None,
    rank: int | None,
    total: int,
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)
    rank_html = (
        f'<span class="rank-pill">Rank #{rank} of {total}</span>'
        if rank is not None
        else '<span class="rank-pill">Unranked</span>'
    )
    score_html = (
        f'<span class="rank-pill">Score {score:.2f}</span>'
        if score is not None
        else ""
    )
    markup = (
        '<div class="commodity-bar">'
        '<div class="commodity-bar-left">'
        f'<h2 class="commodity-bar-name">{_esc(commodity)}</h2>'
        f'<span class="commodity-bar-window">{_esc(period_label)}</span>'
        '</div>'
        '<div class="commodity-bar-badges">'
        f'<span class="tier-badge {tier_cls}">{_esc(tier_label)}</span>'
        f'{rank_html}'
        f'{score_html}'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_kpi_row(items: Sequence[Mapping[str, str | None]], cols: int | None = None) -> None:
    """Render a responsive row of crisp SaaS KPI cards."""
    col_count = cols or max(1, len(items))
    cards_html = []
    for item in items:
        delta = item.get("delta")
        delta_tone = item.get("delta_tone", "neutral")
        delta_html = (
            f'<span class="kpi-delta kpi-delta-{_esc(delta_tone)}">{_esc(delta)}</span>'
            if delta
            else ""
        )
        foot = item.get("foot")
        foot_html = f'<div class="kpi-foot">{_esc(foot)}</div>' if foot else ""
        cards_html.append(
            '<div class="kpi-card">'
            f'<div class="kpi-label">{_esc(item.get("label", ""))}</div>'
            '<div class="kpi-value-row">'
            f'<div class="kpi-value">{_esc(item.get("value", "—"))}</div>'
            f'{delta_html}'
            '</div>'
            f'{foot_html}'
            '</div>'
        )
    st.markdown(
        f'<div class="kpi-grid" style="--kpi-cols:{col_count};">{"".join(cards_html)}</div>',
        unsafe_allow_html=True,
    )


def render_section_header(
    title: str,
    subtitle: str | None = None,
    tight: bool = False,
) -> None:
    extra_cls = " section-header-tight" if tight else ""
    sub_html = f'<p class="section-subtitle">{_esc(subtitle)}</p>' if subtitle else ""
    markup = (
        f'<div class="section-header{extra_cls}">'
        f'<h3 class="section-title">{_esc(title)}</h3>'
        f'{sub_html}'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_priority_assessment_card(
    commodity: str,
    score: float,
    rank: int,
    total: int,
    overall_score: float,
    recent_score: float,
    variability_score: float,
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)

    def _bar(name: str, weight: str, value: float, color: str) -> str:
        clamped = max(0.0, min(100.0, float(value)))
        return (
            '<div class="score-bar-group">'
            '<div class="score-bar-header">'
            f'<div><span class="score-bar-name">{_esc(name)}</span>'
            f'<span class="score-bar-weight">({_esc(weight)})</span></div>'
            f'<span class="score-bar-num">{value:.2f} / 100</span>'
            '</div>'
            '<div class="score-bar-track">'
            f'<div class="score-bar-fill" style="width:{clamped:.1f}%;background:{color};"></div>'
            '</div>'
            '</div>'
        )

    bars_html = (
        _bar("Overall Price Increase", "40% weight", overall_score, PALETTE["blue"])
        + _bar("Recent 3-Month Movement", "30% weight", recent_score, PALETTE["amber"])
        + _bar("Historical Price Variability", "30% weight", variability_score, PALETTE["emerald"])
    )

    markup = (
        '<div class="card-panel">'
        '<div class="panel-eyebrow">Priority Assessment</div>'
        '<div class="panel-title">Composite Monitoring Score</div>'
        '<div class="priority-hero-row">'
        '<div>'
        f'<span class="priority-big-score">{score:.2f}</span>'
        '<span class="priority-big-denom"> / 100</span>'
        '</div>'
        '<div style="display:flex;gap:0.4rem;align-items:center;flex-wrap:wrap;">'
        f'<span class="tier-badge {tier_cls}">{_esc(tier_label)}</span>'
        f'<span class="rank-pill">#{rank} of {total}</span>'
        '</div>'
        '</div>'
        f'<p style="font-size:0.83rem;color:#475569;line-height:1.5;margin:0 0 0.95rem 0;">'
        f'<strong style="color:#0F172A;">{_esc(commodity)}</strong> ranks <strong style="color:#0F172A;">#{rank}</strong> among '
        f'{total} monitored commodities under the weighted priority index.'
        '</p>'
        f'{bars_html}'
        '<div class="formula-caption">'
        'Formula: (Overall &times; 40%) + (Recent 3M &times; 30%) + (Variability CV &times; 30%)'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_recommendations_card(
    items: Sequence[tuple[str, str, str]],
) -> None:
    """Render decision support advisory cards.

    Each item is (tag, text, tone) where tone is 'high', 'ochre', or 'emerald'.
    """
    rows_html = []
    for tag, text, tone in items:
        dot_cls = "advisory-dot"
        if tone == "high":
            dot_cls += " advisory-dot-high"
        elif tone == "ochre":
            dot_cls += " advisory-dot-ochre"
        rows_html.append(
            '<div class="advisory-item">'
            '<div class="advisory-item-head">'
            f'<span class="{dot_cls}"></span>'
            f'<span class="advisory-item-tag">{_esc(tag)}</span>'
            '</div>'
            f'<div class="advisory-item-text">{_esc(text)}</div>'
            '</div>'
        )

    markup = (
        '<div class="card-panel">'
        '<div class="panel-eyebrow">Decision Support Advisory</div>'
        '<div class="panel-title">Suggested Monitoring Actions</div>'
        f'<div class="advisory-list">{"".join(rows_html)}</div>'
        '<div class="callout-note callout-note-neutral" style="margin-bottom:0;">'
        '<div class="callout-note-title">Responsible Use</div>'
        '<div class="callout-note-body">'
        'Suggestions are generated from the project\'s monitoring priority indicators. '
        'They assist human analysts and are not official government classifications '
        'or automated price-control mandates.'
        '</div>'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_callout(title: str, body: str, tone: str = "blue") -> None:
    extra = (
        " callout-note-amber"
        if tone == "amber"
        else (" callout-note-neutral" if tone == "neutral" else "")
    )
    markup = (
        f'<div class="callout-note{extra}">'
        f'<div class="callout-note-title">{_esc(title)}</div>'
        f'<div class="callout-note-body">{_esc(body)}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_step_header(step_num: int, title: str, subtitle: str | None = None) -> None:
    sub_html = f'<div class="step-subtitle">{_esc(subtitle)}</div>' if subtitle else ""
    markup = (
        '<div class="step-header">'
        f'<div class="step-badge">{step_num}</div>'
        '<div>'
        f'<div class="step-title">{_esc(title)}</div>'
        f'{sub_html}'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_footer(coverage_start: str, coverage_end: str) -> None:
    markup = (
        '<div class="app-footer">'
        '<div><strong style="color:#334155;">Philippine Food Commodity Price Monitoring DSS</strong> &middot; Academic Decision Support Prototype</div>'
        f'<div>Data source: Philippine Statistics Authority (PSA) &middot; {_esc(coverage_start)} &ndash; {_esc(coverage_end)}</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def apply_saas_chart_theme(
    fig: go.Figure,
    title: str | None = None,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
    height: int = 420,
    show_legend: bool = True,
    margin: dict | None = None,
    legend_x: float = 1.0,
    legend_xanchor: str = "right",
) -> go.Figure:
    """Apply unified Inter typography and Modern SaaS Light styling to any Plotly figure."""
    default_top = 94 if (title and show_legend) else (68 if title else 28)
    effective_margin = margin or dict(l=74, r=30, t=default_top, b=62)

    layout_kwargs: dict = dict(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(
            family=FONT_FAMILY,
            size=12,
            color=PALETTE["ink_secondary"],
        ),
        margin=effective_margin,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor=PALETTE["axis_line"],
            font=dict(
                family=FONT_FAMILY,
                size=12,
                color=PALETTE["ink_primary"],
            ),
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.03,
            xanchor=legend_xanchor,
            x=legend_x,
            title_text="",
            bgcolor="rgba(255,255,255,0)",
            font=dict(family=FONT_FAMILY, size=11.5, color=PALETTE["ink_secondary"]),
        ),
        xaxis=dict(
            title=dict(
                text=xaxis_title or "",
                standoff=14,
                font=dict(family=FONT_FAMILY, size=11.5, color=PALETTE["ink_muted"]),
            ),
            automargin=True,
            showgrid=False,
            showline=True,
            linecolor=PALETTE["axis_line"],
            linewidth=1,
            tickfont=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_muted"]),
            zeroline=False,
        ),
        yaxis=dict(
            title=dict(
                text=yaxis_title or "",
                standoff=14,
                font=dict(family=FONT_FAMILY, size=11.5, color=PALETTE["ink_muted"]),
            ),
            automargin=True,
            showgrid=True,
            gridcolor=PALETTE["grid"],
            gridwidth=1,
            showline=False,
            tickfont=dict(family=FONT_FAMILY, size=11, color=PALETTE["ink_muted"]),
            zeroline=False,
        ),
    )

    if title:
        layout_kwargs["title"] = dict(
            text=f"<b>{title}</b>",
            x=0.02,
            xanchor="left",
            xref="container",
            y=0.955,
            yanchor="top",
            yref="container",
            font=dict(
                family=FONT_FAMILY,
                size=14.5,
                color=PALETTE["ink_primary"],
            ),
        )

    fig.update_layout(**layout_kwargs)
    return fig
