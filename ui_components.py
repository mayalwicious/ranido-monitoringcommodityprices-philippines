"""Modern SaaS Light UI components and unified Inter Plotly theming for the Food Price DSS."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Mapping, Sequence

import plotly.graph_objects as go
import streamlit as st

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

PALETTE = {
    "canvas": "#070B14",
    "surface": "#0F172A",
    "subtle": "#1E293B",
    "ink_primary": "#F8FAFC",
    "ink_secondary": "#CBD5E1",
    "ink_muted": "#94A3B8",
    "grid": "rgba(148, 163, 184, 0.13)",
    "axis_line": "rgba(148, 163, 184, 0.28)",
    "blue": "#38BDF8",
    "blue_soft": "rgba(56, 189, 248, 0.15)",
    "blue_fill": "rgba(56, 189, 248, 0.13)",
    "emerald": "#34D399",
    "emerald_fill": "rgba(52, 211, 153, 0.12)",
    "amber": "#FBBF24",
    "amber_fill": "rgba(251, 191, 36, 0.12)",
    "rose": "#FB7185",
    "rose_fill": "rgba(251, 113, 133, 0.12)",
    "slate": "#94A3B8",
    "indigo": "#2DD4BF",
    "teal": "#2DD4BF",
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
    """Inject the Dark Mode CSS with unified Inter typography and moving smoke backdrop."""
    css_path = Path(__file__).resolve().parent / "styles.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)

    smoke_markup = (
        '<div class="smoke-backdrop" aria-hidden="true">'
        '<div class="smoke-layer smoke-wisp-a"></div>'
        '<div class="smoke-layer smoke-wisp-b"></div>'
        '<div class="smoke-plume smoke-plume-1"></div>'
        '<div class="smoke-plume smoke-plume-2"></div>'
        '<div class="smoke-plume smoke-plume-3"></div>'
        '<div class="smoke-plume smoke-plume-4"></div>'
        '</div>'
    )
    st.markdown(smoke_markup, unsafe_allow_html=True)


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
    rank_shift: int = 0,
    window_label: str | None = None,
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)
    score_html = (
        f'<div class="sidebar-rank-score">{score:.2f}<span class="sidebar-rank-denom"> / 100</span></div>'
        if score is not None
        else '<div class="sidebar-rank-score">N/A</div>'
    )
    shift_str = ""
    if rank_shift > 0:
        shift_str = f" · ↑{rank_shift} vs default"
    elif rank_shift < 0:
        shift_str = f" · ↓{abs(rank_shift)} vs default"

    rank_str = (
        f"Rank #{rank} of {total} commodities{shift_str}"
        if rank is not None
        else "Priority score unavailable"
    )
    win_html = (
        f'<div style="font-size:0.7rem;color:#64748B;margin-top:0.2rem;">{_esc(window_label)}</div>'
        if window_label
        else ""
    )
    markup = (
        '<div class="sidebar-rank-card">'
        '<div class="sidebar-rank-label">Priority Standing</div>'
        '<div class="sidebar-rank-mid">'
        f'{score_html}'
        f'<span class="tier-badge {tier_cls}">{_esc(tier_label)}</span>'
        '</div>'
        f'<div class="sidebar-rank-meta">{_esc(rank_str)}</div>'
        f'{win_html}'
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
        'Decision support dashboard for national retail price tracking, anomaly alerts, forecasting, and CSV dataset auditing.'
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
    unit_label: str,
    score: float | None,
    rank: int | None,
    total: int,
    rank_shift: int = 0,
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)
    rank_html = (
        f'<span class="rank-pill">Rank #{rank} of {total}</span>'
        if rank is not None
        else '<span class="rank-pill">Unranked</span>'
    )
    shift_html = ""
    if rank_shift > 0:
        shift_html = f'<span class="rank-pill shift-up">&uarr;{rank_shift} vs baseline</span>'
    elif rank_shift < 0:
        shift_html = f'<span class="rank-pill shift-down">&darr;{abs(rank_shift)} vs baseline</span>'
    score_html = (
        f'<span class="rank-pill">Score {score:.2f}</span>'
        if score is not None
        else ""
    )
    markup = (
        '<div class="commodity-bar">'
        '<div class="commodity-bar-left">'
        f'<h2 class="commodity-bar-name">{_esc(commodity)}</h2>'
        f'<span class="unit-pill">{_esc(unit_label)}</span>'
        f'<span class="commodity-bar-window">{_esc(period_label)}</span>'
        '</div>'
        '<div class="commodity-bar-badges">'
        f'<span class="tier-badge {tier_cls}">{_esc(tier_label)}</span>'
        f'{rank_html}'
        f'{shift_html}'
        f'{score_html}'
        '</div>'
        '</div>'
    )
    st.markdown(markup, unsafe_allow_html=True)


def render_weights_active_banner(
    w_ov_pct: float,
    w_rec_pct: float,
    w_var_pct: float,
    window_desc: str,
) -> None:
    markup = (
        '<div class="weights-banner">'
        '<div><strong>Active Simulation Scenario:</strong> '
        f'Weights {w_ov_pct:.0f}% Overall &middot; {w_rec_pct:.0f}% Recent 3M &middot; {w_var_pct:.0f}% Volatility'
        '</div>'
        f'<div>Window: <strong>{_esc(window_desc)}</strong></div>'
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
    weights_pct: tuple[float, float, float] = (40.0, 30.0, 30.0),
    window_desc: str = "Baseline common comparison window",
) -> None:
    tier_label, tier_cls, _ = priority_tier(score)
    w_ov, w_rec, w_var = weights_pct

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
        _bar("Overall Price Increase", f"{w_ov:.0f}% weight", overall_score, PALETTE["blue"])
        + _bar("Recent 3-Month Movement", f"{w_rec:.0f}% weight", recent_score, PALETTE["amber"])
        + _bar("Historical Price Variability", f"{w_var:.0f}% weight", variability_score, PALETTE["emerald"])
    )

    markup = (
        '<div class="card-panel">'
        f'<div class="panel-eyebrow">Priority Assessment &middot; {_esc(window_desc)}</div>'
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
        f'<p style="font-size:0.83rem;color:#CBD5E1;line-height:1.5;margin:0 0 0.95rem 0;">'
        f'<strong style="color:#F8FAFC;">{_esc(commodity)}</strong> ranks <strong style="color:#F8FAFC;">#{rank}</strong> among '
        f'{total} monitored commodities under the active weighted priority index.'
        '</p>'
        f'{bars_html}'
        '<div class="formula-caption">'
        f'Formula: (Overall &times; {w_ov:.0f}%) + (Recent 3M &times; {w_rec:.0f}%) + (Variability CV &times; {w_var:.0f}%)'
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
        '<div><strong style="color:#E2E8F0;">Philippine Food Commodity Price Monitoring DSS</strong> &middot; Academic Decision Support Prototype</div>'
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
    """Apply unified Inter typography and Dark Mode SaaS styling to any Plotly figure."""
    default_top = 94 if (title and show_legend) else (68 if title else 28)
    effective_margin = margin or dict(l=74, r=30, t=default_top, b=62)

    layout_kwargs: dict = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family=FONT_FAMILY,
            size=12,
            color=PALETTE["ink_secondary"],
        ),
        margin=effective_margin,
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(148, 163, 184, 0.35)",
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
            bgcolor="rgba(0,0,0,0)",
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
