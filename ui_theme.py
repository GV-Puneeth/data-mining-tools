"""Reusable SaaS Design System & Theme Helpers (Light / Dark Mode + Indian INR Formatting)."""

from __future__ import annotations

from typing import Any

import streamlit as st


def format_inr(amount: float, decimals: int = 2) -> str:
    """Format a number in Indian numbering style, e.g. ₹ 1,25,000.00."""
    try:
        val = float(amount)
    except (TypeError, ValueError):
        return "₹ 0.00"
    neg = val < 0
    val = abs(val)
    if decimals == 0:
        int_part = str(int(round(val)))
        frac_part = ""
    else:
        formatted = f"{val:.{decimals}f}"
        int_part, frac_part = formatted.split(".")

    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        int_grouped = ",".join(groups) + "," + last3
    else:
        int_grouped = int_part

    sign = "-" if neg else ""
    if frac_part:
        return f"{sign}₹ {int_grouped}.{frac_part}"
    return f"{sign}₹ {int_grouped}"


def get_plotly_layout(is_dark: bool, height: int = 340, title: str | None = None) -> dict[str, Any]:
    """Return consistent theme-aware Plotly layout settings."""
    layout: dict[str, Any] = {
        "template": "plotly_dark" if is_dark else "plotly_white",
        "paper_bgcolor": "#1E293B" if is_dark else "#FFFFFF",
        "plot_bgcolor": "#1E293B" if is_dark else "#FFFFFF",
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": "#F1F5F9" if is_dark else "#0F172A",
            "size": 12,
        },
        "margin": {"l": 20, "r": 20, "t": 44, "b": 24},
        "height": height,
        "hoverlabel": {
            "bgcolor": "#0F172A" if is_dark else "#FFFFFF",
            "font_color": "#F8FAFC" if is_dark else "#0F172A",
            "bordercolor": "#3B82F6" if is_dark else "#CBD5E1",
        },
    }
    if title:
        layout["title"] = {"text": title, "font": {"size": 14}}
    return layout


def get_palette(is_dark: bool) -> list[str]:
    """Return cohesive Royal Blue & Navy palette adapted to current theme."""
    if is_dark:
        return ["#3B82F6", "#60A5FA", "#2563EB", "#93C5FD", "#1D4ED8", "#BFDBFE"]
    return ["#2563EB", "#0F172A", "#3B82F6", "#1D4ED8", "#60A5FA", "#93C5FD"]


def inject_theme_css(is_dark: bool) -> None:
    """Inject Stripe/Linear/Vercel-inspired SaaS CSS for Light or Dark mode."""
    if is_dark:
        bg = "#0B1120"
        surface = "#1E293B"
        sidebar_bg = "#0F172A"
        border = "#334155"
        text_primary = "#F1F5F9"
        text_secondary = "#94A3B8"
        pill_bg = "#1E3A8A"
        pill_fg = "#DBEAFE"
        pill_border = "#2563EB"
        tab_active_bg = "#1E3A8A"
        tab_active_fg = "#FFFFFF"
        code_bg = "#1E3A8A"
        code_fg = "#DBEAFE"
        shadow = "0 2px 10px rgba(0, 0, 0, 0.35)"
    else:
        bg = "#F8FAFC"
        surface = "#FFFFFF"
        sidebar_bg = "#FFFFFF"
        border = "#E2E8F0"
        text_primary = "#0F172A"
        text_secondary = "#64748B"
        pill_bg = "#EFF6FF"
        pill_fg = "#1D4ED8"
        pill_border = "#BFDBFE"
        tab_active_bg = "#EFF6FF"
        tab_active_fg = "#1D4ED8"
        code_bg = "#EFF6FF"
        code_fg = "#1D4ED8"
        shadow = "0 1px 6px rgba(15, 23, 42, 0.04)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text_primary};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {border};
        }}
        [data-testid="stSidebar"] * {{
            color: {text_primary};
        }}
        .block-container {{
            padding-top: 2.0rem;
            padding-bottom: 2.6rem;
            max-width: 1420px;
        }}
        /* Top SaaS Header Bar */
        .saas-header {{
            background: {surface};
            border: 1px solid {border};
            border-top: 3px solid #2563EB;
            border-radius: 12px;
            padding: 1rem 1.4rem;
            box-shadow: {shadow};
            margin-bottom: 1.15rem;
        }}
        .saas-breadcrumb {{
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #2563EB;
            margin-bottom: 0.2rem;
        }}
        .saas-header-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.6rem;
        }}
        .saas-header h1 {{
            margin: 0;
            font-size: 1.38rem;
            font-weight: 700;
            color: {text_primary};
            letter-spacing: -0.015em;
        }}
        .saas-header p {{
            margin: 0.3rem 0 0 0;
            font-size: 0.84rem;
            color: {text_secondary};
            line-height: 1.45;
        }}
        .badge-row {{ display: flex; gap: 0.4rem; flex-wrap: wrap; }}
        .saas-badge {{
            background-color: {pill_bg};
            color: {pill_fg};
            border: 1px solid {pill_border};
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
        }}
        .saas-badge-navy {{
            background-color: #0F172A;
            color: #FFFFFF;
            border: 1px solid #334155;
        }}
        /* KPI Metric Cards */
        [data-testid="stMetric"] {{
            background-color: {surface};
            border: 1px solid {border};
            border-top: 3px solid #2563EB;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            box-shadow: {shadow};
        }}
        [data-testid="stMetricLabel"] {{
            color: {text_secondary} !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
        }}
        [data-testid="stMetricValue"] {{
            color: {text_primary} !important;
            font-weight: 700 !important;
            font-size: 1.38rem !important;
        }}
        /* Tabs */
        [data-baseweb="tab-list"] {{
            background-color: {surface};
            padding: 0.35rem 0.65rem;
            gap: 0.3rem;
            border: 1px solid {border};
            border-radius: 10px;
            margin-bottom: 0.75rem;
        }}
        [data-baseweb="tab-list"] button[role="tab"] {{
            color: {text_secondary} !important;
            font-weight: 500;
            border-radius: 7px;
            padding: 0.35rem 0.72rem;
        }}
        [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {{
            background-color: {tab_active_bg} !important;
            color: {tab_active_fg} !important;
            font-weight: 600;
            border-bottom-color: transparent !important;
        }}
        /* Buttons */
        div.stButton > button[kind="primary"] {{
            background-color: #2563EB !important;
            border-color: #2563EB !important;
            color: #FFFFFF !important;
            border-radius: 8px;
            font-weight: 600;
        }}
        div.stButton > button[kind="primary"]:hover {{
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
        }}
        div.stButton > button[kind="secondary"] {{
            background-color: {surface} !important;
            border: 1px solid {border} !important;
            color: {text_primary} !important;
            border-radius: 8px;
            font-weight: 600;
        }}
        /* Inline badges */
        :not(pre) > code, [data-testid="stSidebar"] code {{
            background-color: {code_bg} !important;
            color: {code_fg} !important;
            font-weight: 600;
            padding: 0.12rem 0.4rem;
            border-radius: 5px;
        }}
        .sidebar-brand {{
            background-color: #0F172A;
            border: 1px solid #1E293B;
            color: #FFFFFF;
            padding: 0.85rem 1rem;
            border-radius: 10px;
            margin-bottom: 0.9rem;
        }}
        .sidebar-brand h3 {{ margin: 0; font-size: 1.02rem; color: #FFFFFF !important; font-weight: 700; }}
        .sidebar-brand p {{ margin: 0.2rem 0 0 0; font-size: 0.76rem; color: #94A3B8 !important; }}
        .tool-card {{
            background-color: {surface};
            border: 1px solid {border};
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.75rem 1.05rem;
            margin-bottom: 0.85rem;
            box-shadow: {shadow};
        }}
        .tool-card-title {{ font-size: 1.04rem; font-weight: 700; color: {text_primary}; }}
        .tool-card-desc {{ font-size: 0.84rem; color: {text_secondary}; margin-top: 0.15rem; }}
        [data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}

        /* Responsive adjustments for tablet/mobile */
        @media (max-width: 900px) {{
            .block-container {{ padding-top: 1.2rem; padding-left: 0.9rem; padding-right: 0.9rem; }}
            .saas-header h1 {{ font-size: 1.18rem; }}
            [data-testid="stMetricValue"] {{ font-size: 1.15rem !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(page_title: str, page_desc: str, breadcrumb: str, fx_rate: float, fx_date: str) -> None:
    """Render consistent top SaaS header with breadcrumb and status pills."""
    st.markdown(
        f"""
        <div class="saas-header">
            <div class="saas-breadcrumb">Workspace / {breadcrumb}</div>
            <div class="saas-header-row">
                <h1>{page_title}</h1>
                <div class="badge-row">
                    <span class="saas-badge saas-badge-navy">₹ INR</span>
                    <span class="saas-badge">Olist Kaggle Base</span>
                    <span class="saas-badge">SQLite Ready</span>
                </div>
            </div>
            <p>{page_desc} &middot; <em>Original transaction data is from the Brazilian Olist marketplace; values are converted to INR (1 BRL = ₹{fx_rate:.2f} INR, {fx_date}) and Indian state labels are simulated for demonstration.</em></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_tool_card(icon: str, name: str, desc: str) -> None:
    """Render a consistent themed tool header card."""
    st.markdown(
        f"""
        <div class="tool-card">
            <div class="tool-card-title">{icon} {name}</div>
            <div class="tool-card-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
