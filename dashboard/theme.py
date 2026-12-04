"""Shared dark surveillance-control-room theme and Plotly helpers for MultiVision."""

from __future__ import annotations

import html
from typing import Any, Dict, List

import streamlit as st
import plotly.graph_objects as go

from analytics.tabular import get_pandas


CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B0F17;
        color: #E6EDF7;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F1521;
        border-right: 1px solid #1E293B;
    }
    .mv-header {
        background: linear-gradient(135deg, #111927 0%, #162235 100%);
        border: 1px solid #24344D;
        border-left: 4px solid #00D4FF;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 18px;
    }
    .mv-header h1 {
        margin: 0;
        font-size: 1.55rem;
        font-weight: 700;
        color: #F0F6FC;
        letter-spacing: 0.02em;
    }
    .mv-header p {
        margin: 4px 0 0 0;
        color: #94A3B8;
        font-size: 0.92rem;
    }
    .mv-card {
        background-color: #131A26;
        border: 1px solid #1F2B3E;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .mv-kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .mv-kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .mv-kpi-sub {
        font-size: 0.8rem;
        color: #38BDF8;
        margin-top: 2px;
    }
    .mv-badge-ok {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        font-size: 0.75rem;
        font-weight: 600;
    }
    .mv-badge-warn {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        background-color: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.35);
        font-size: 0.75rem;
        font-weight: 600;
    }
    .mv-badge-alert {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        background-color: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        font-size: 0.75rem;
        font-weight: 600;
    }
    .mv-badge-idle {
        display: inline-block;
        padding: 2px 9px;
        border-radius: 999px;
        background-color: rgba(148, 163, 184, 0.16);
        color: #CBD5E1;
        border: 1px solid rgba(148, 163, 184, 0.3);
        font-size: 0.75rem;
        font-weight: 600;
    }
    .mv-table-wrap {
        overflow-x: auto;
        border: 1px solid #1F2B3E;
        border-radius: 10px;
        background-color: #131A26;
        margin-bottom: 12px;
    }
    table.mv-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        color: #E2E8F0;
    }
    table.mv-table th {
        background-color: #0F1521;
        color: #94A3B8;
        text-transform: uppercase;
        font-size: 0.74rem;
        letter-spacing: 0.05em;
        text-align: left;
        padding: 10px 12px;
        border-bottom: 1px solid #24344D;
        white-space: nowrap;
    }
    table.mv-table td {
        padding: 9px 12px;
        border-bottom: 1px solid #1B2536;
        vertical-align: middle;
    }
    table.mv-table tr:hover td {
        background-color: #182233;
    }
</style>
"""


def inject_theme() -> None:
    """Inject MultiVision dark control-room CSS styles."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_page_banner(title: str, subtitle: str) -> None:
    """Render a consistent top control-room banner."""
    st.markdown(
        f"""
        <div class="mv-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "") -> None:
    """Render a dark metric card."""
    sub_html = f'<div class="mv-kpi-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="mv-card">
            <div class="mv-kpi-label">{label}</div>
            <div class="mv-kpi-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge(status: str) -> str:
    """Return HTML badge matching camera/processing status."""
    s = (status or "Unknown").strip()
    lower = s.lower()
    if any(k in lower for k in ("completed", "ok", "uploaded", "ready", "detected")):
        cls = "mv-badge-ok"
    elif any(k in lower for k in ("alert", "error", "critical", "missing", "blocked")):
        cls = "mv-badge-alert"
    elif any(k in lower for k in ("running", "processing", "warning")):
        cls = "mv-badge-warn"
    else:
        cls = "mv-badge-idle"
    return f'<span class="{cls}">{s}</span>'


def apply_dark_plotly_layout(fig: go.Figure, title: str = "", height: int = 360) -> go.Figure:
    """Apply consistent dark surveillance control-room styling to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F1F5F9"), x=0.01),
        paper_bgcolor="#131A26",
        plot_bgcolor="#0E141E",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=45, r=20, t=48, b=40),
        legend=dict(
            bgcolor="rgba(19, 26, 38, 0.75)",
            bordercolor="#24344D",
            borderwidth=1,
        ),
        xaxis=dict(gridcolor="#1E293B", zerolinecolor="#24344D"),
        yaxis=dict(gridcolor="#1E293B", zerolinecolor="#24344D"),
    )
    return fig


def render_data_table(rows: List[Dict[str, Any]]) -> None:
    """Render structured rows as a Streamlit dataframe or dark HTML table fallback.

    Streamlit's st.dataframe imports pandas internally, so when Windows
    Application Control blocks pandas DLLs, this renders an interactive-styled
    dark HTML table directly without importing pandas.
    """
    if not rows:
        st.info("No records to display.")
        return

    pd_mod, _ = get_pandas()
    if pd_mod is not None:
        st.dataframe(pd_mod.DataFrame(rows), use_container_width=True, hide_index=True)
        return

    headers: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in headers:
                headers.append(str(key))

    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    body_rows: List[str] = []
    for row in rows:
        tds = "".join(
            f"<td>{html.escape(str(row.get(h, '')))}</td>" for h in headers
        )
        body_rows.append(f"<tr>{tds}</tr>")

    table_html = (
        '<div class="mv-table-wrap"><table class="mv-table">'
        f"<thead><tr>{th_html}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
