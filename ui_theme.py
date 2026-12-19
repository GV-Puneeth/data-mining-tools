"""Premium SaaS Design System & Theme Helpers (Linear / Vercel / Stripe / Datadog inspired)."""

from __future__ import annotations

from typing import Any

import streamlit as st


TOOL_ACCENTS: dict[str, str] = {
    "Pandas": "#2563EB",
    "SQLite": "#0891B2",
    "Scikit-learn": "#7C3AED",
    "MLxtend": "#D97706",
    "VADER": "#059669",
    "Plotly": "#0284C7",
    "Streamlit": "#E11D48",
}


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
    surface = "#0F172A" if is_dark else "#FFFFFF"
    grid_color = "rgba(148, 163, 184, 0.14)" if is_dark else "rgba(15, 23, 42, 0.06)"
    layout: dict[str, Any] = {
        "template": "plotly_dark" if is_dark else "plotly_white",
        "paper_bgcolor": surface,
        "plot_bgcolor": surface,
        "font": {
            "family": "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            "color": "#E2E8F0" if is_dark else "#0F172A",
            "size": 12,
        },
        "margin": {"l": 20, "r": 20, "t": 46, "b": 24},
        "height": height,
        "xaxis": {"gridcolor": grid_color, "zerolinecolor": grid_color},
        "yaxis": {"gridcolor": grid_color, "zerolinecolor": grid_color},
        "hoverlabel": {
            "bgcolor": "#020617" if is_dark else "#0F172A",
            "font_color": "#F8FAFC",
            "bordercolor": "#3B82F6",
        },
    }
    if title:
        layout["title"] = {
            "text": title,
            "font": {"size": 14, "color": "#F8FAFC" if is_dark else "#0F172A"},
        }
    return layout


def get_palette(is_dark: bool) -> list[str]:
    """Return vibrant yet controlled Electric Blue / Violet / Cyan SaaS palette."""
    if is_dark:
        return ["#3B82F6", "#8B5CF6", "#06B6D4", "#60A5FA", "#A78BFA", "#22D3EE"]
    return ["#2563EB", "#7C3AED", "#0891B2", "#0F172A", "#3B82F6", "#6366F1"]


def inject_theme_css(is_dark: bool) -> None:
    """Inject punchy Linear / Vercel / Stripe-inspired SaaS CSS."""
    if is_dark:
        bg = "#060A14"
        bg_glow = "radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.16), transparent 42%), radial-gradient(circle at 90% 8%, rgba(124, 58, 237, 0.12), transparent 38%)"
        surface = "#0F172A"
        surface_elev = "#131C31"
        sidebar_bg = "#080D1A"
        border = "#1E293B"
        border_hover = "#3B82F6"
        text_primary = "#F8FAFC"
        text_secondary = "#94A3B8"
        hero_bg = "linear-gradient(135deg, #0F172A 0%, #131C31 55%, #17203A 100%)"
        pill_bg = "rgba(59, 130, 246, 0.14)"
        pill_fg = "#93C5FD"
        pill_border = "rgba(59, 130, 246, 0.35)"
        tab_active_bg = "linear-gradient(135deg, rgba(37, 99, 235, 0.25), rgba(124, 58, 237, 0.20))"
        tab_active_fg = "#FFFFFF"
        code_bg = "rgba(59, 130, 246, 0.16)"
        code_fg = "#93C5FD"
        shadow = "0 4px 20px rgba(0, 0, 0, 0.45)"
        shadow_hover = "0 8px 28px rgba(37, 99, 235, 0.20)"
    else:
        bg = "#F4F6FB"
        bg_glow = "radial-gradient(circle at 8% 0%, rgba(37, 99, 235, 0.06), transparent 40%), radial-gradient(circle at 92% 4%, rgba(124, 58, 237, 0.05), transparent 36%)"
        surface = "#FFFFFF"
        surface_elev = "#FFFFFF"
        sidebar_bg = "#FFFFFF"
        border = "#E2E8F0"
        border_hover = "#93C5FD"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        hero_bg = "linear-gradient(135deg, #FFFFFF 0%, #F8FAFF 60%, #F3F0FF 100%)"
        pill_bg = "#EFF6FF"
        pill_fg = "#1D4ED8"
        pill_border = "#BFDBFE"
        tab_active_bg = "linear-gradient(135deg, #EFF6FF, #EEF2FF)"
        tab_active_fg = "#1D4ED8"
        code_bg = "#EEF2FF"
        code_fg = "#1D4ED8"
        shadow = "0 2px 10px rgba(15, 23, 42, 0.05)"
        shadow_hover = "0 8px 24px rgba(37, 99, 235, 0.10)"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            background-image: {bg_glow};
            color: {text_primary};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        }}
        [data-testid="stHeader"] {{
            background-color: {bg} !important;
            height: 3.2rem;
        }}
        [data-testid="stToolbar"] * {{
            color: {text_primary} !important;
        }}
        [data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {border};
        }}
        [data-testid="stSidebar"] * {{
            color: {text_primary};
        }}
        .block-container {{
            padding-top: 4.2rem;
            padding-bottom: 2.8rem;
            max-width: 1440px;
        }}

        /* Bold SaaS Hero Header */
        .saas-header {{
            background: {hero_bg};
            border: 1px solid {border};
            border-radius: 14px;
            padding: 1.3rem 1.6rem;
            box-shadow: {shadow};
            margin-bottom: 1.3rem;
            position: relative;
            overflow: hidden;
        }}
        .saas-header::before {{
            content: "";
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 3px;
            background: linear-gradient(90deg, #2563EB 0%, #7C3AED 55%, #06B6D4 100%);
        }}
        .saas-top-meta {{
            display: flex;
            align-items: center;
            gap: 0.7rem;
            margin-bottom: 0.35rem;
            flex-wrap: wrap;
        }}
        .saas-breadcrumb {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #3B82F6;
        }}
        .live-dot {{
            display: inline-flex;
            align-items: center;
            gap: 0.32rem;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: #10B981;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.28);
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
        }}
        .saas-header-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.65rem;
        }}
        .saas-header h1 {{
            margin: 0;
            font-size: 1.52rem;
            font-weight: 800;
            color: {text_primary};
            letter-spacing: -0.025em;
        }}
        .saas-header p {{
            margin: 0.4rem 0 0 0;
            font-size: 0.85rem;
            color: {text_secondary};
            line-height: 1.5;
        }}
        .badge-row {{ display: flex; gap: 0.4rem; flex-wrap: wrap; }}
        .saas-badge {{
            background-color: {pill_bg};
            color: {pill_fg};
            border: 1px solid {pill_border};
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
        }}
        .saas-badge-navy {{
            background: linear-gradient(135deg, #2563EB, #7C3AED);
            color: #FFFFFF;
            border: none;
        }}

        /* Elevated KPI Metric Cards with Hover Lift */
        [data-testid="stMetric"] {{
            background-color: {surface_elev};
            border: 1px solid {border};
            border-top: 3px solid #2563EB;
            padding: 0.95rem 1.1rem;
            border-radius: 12px;
            box-shadow: {shadow};
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
        }}
        [data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            box-shadow: {shadow_hover};
            border-color: {border_hover};
        }}
        [data-testid="stMetricLabel"] {{
            color: {text_secondary} !important;
            font-weight: 600 !important;
            font-size: 0.78rem !important;
            letter-spacing: 0.01em;
        }}
        [data-testid="stMetricValue"] {{
            color: {text_primary} !important;
            font-weight: 800 !important;
            font-size: 1.48rem !important;
            letter-spacing: -0.02em;
        }}

        /* Sophisticated Pill Tabs */
        [data-baseweb="tab-list"] {{
            background-color: {surface};
            padding: 0.35rem 0.55rem;
            gap: 0.32rem;
            border: 1px solid {border};
            border-radius: 11px;
            box-shadow: {shadow};
            margin-bottom: 0.85rem;
        }}
        [data-baseweb="tab-list"] button[role="tab"] {{
            color: {text_secondary} !important;
            font-weight: 500;
            border-radius: 8px;
            padding: 0.38rem 0.78rem;
            transition: background 0.15s ease, color 0.15s ease;
        }}
        [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {{
            background: {tab_active_bg} !important;
            color: {tab_active_fg} !important;
            font-weight: 700;
            border-bottom-color: transparent !important;
        }}

        /* Buttons */
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #2563EB 0%, #4F46E5 100%) !important;
            border: none !important;
            color: #FFFFFF !important;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.48rem 1.15rem;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.28);
            transition: transform 0.14s ease, box-shadow 0.14s ease;
        }}
        div.stButton > button[kind="primary"]:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 14px rgba(79, 70, 229, 0.42);
        }}
        div.stButton > button[kind="secondary"],
        [data-testid="stDownloadButton"] button,
        div.stDownloadButton > button {{
            background-color: {surface_elev} !important;
            border: 1px solid {border} !important;
            color: {text_primary} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.44rem 1.05rem !important;
            transition: border-color 0.15s ease, transform 0.14s ease;
        }}
        div.stButton > button[kind="secondary"]:hover,
        [data-testid="stDownloadButton"] button:hover,
        div.stDownloadButton > button:hover {{
            border-color: #3B82F6 !important;
            color: {text_primary} !important;
            transform: translateY(-1px);
        }}
        [data-testid="stExpander"] {{
            background-color: {surface_elev} !important;
            border: 1px solid {border} !important;
            border-radius: 10px !important;
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }}
        [data-testid="stExpander"]:hover {{
            border-color: {border_hover} !important;
        }}
        /* Sleek custom scrollbars */
        ::-webkit-scrollbar {{ width: 7px; height: 7px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{
            background: {border};
            border-radius: 999px;
        }}
        ::-webkit-scrollbar-thumb:hover {{ background: {border_hover}; }}
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary * {{
            color: {text_primary} !important;
        }}
        [data-testid="stSelectbox"] label,
        [data-testid="stMultiSelect"] label,
        [data-testid="stTextInput"] label,
        [data-testid="stNumberInput"] label,
        [data-testid="stDateInput"] label,
        [data-testid="stSlider"] label,
        [data-testid="stRadio"] label,
        [data-testid="stCheckbox"] label,
        [data-testid="stTextArea"] label {{
            color: {text_primary} !important;
        }}

        /* Branded Sidebar Card */
        .sidebar-brand {{
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border: 1px solid #334155;
            border-left: 3px solid #3B82F6;
            color: #FFFFFF;
            padding: 0.9rem 1rem;
            border-radius: 11px;
            margin-bottom: 0.95rem;
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.25);
        }}
        .sidebar-brand h3 {{ margin: 0; font-size: 1.02rem; color: #FFFFFF !important; font-weight: 800; letter-spacing: -0.01em; }}
        .sidebar-brand p {{ margin: 0.2rem 0 0 0; font-size: 0.74rem; color: #94A3B8 !important; }}

        /* Tool & Section Identity Cards */
        .tool-card {{
            background-color: {surface_elev};
            border: 1px solid {border};
            border-left: 4px solid #2563EB;
            border-radius: 11px;
            padding: 0.85rem 1.15rem;
            margin-bottom: 0.9rem;
            box-shadow: {shadow};
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }}
        .tool-card:hover {{
            box-shadow: {shadow_hover};
        }}
        .tool-card-title {{ font-size: 1.05rem; font-weight: 700; color: {text_primary}; }}
        .tool-card-desc {{ font-size: 0.84rem; color: {text_secondary}; margin-top: 0.18rem; }}

        /* Inline badges */
        :not(pre) > code, [data-testid="stSidebar"] code {{
            background-color: {code_bg} !important;
            color: {code_fg} !important;
            font-weight: 600;
            padding: 0.12rem 0.42rem;
            border-radius: 5px;
        }}

        [data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}

        /* Responsive Layout */
        @media (max-width: 900px) {{
            .block-container {{ padding-top: 1.2rem; padding-left: 0.85rem; padding-right: 0.85rem; }}
            .saas-header h1 {{ font-size: 1.2rem; }}
            [data-testid="stMetricValue"] {{ font-size: 1.18rem !important; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(page_title: str, page_desc: str, breadcrumb: str, fx_rate: float, fx_date: str) -> None:
    """Render bold SaaS hero header with gradient accent strip, live dot, and badges."""
    st.markdown(
        f"""
        <div class="saas-header">
            <div class="saas-top-meta">
                <span class="saas-breadcrumb">Workspace / {breadcrumb}</span>
                <span class="live-dot">● LIVE WAREHOUSE</span>
            </div>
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


def render_tool_card(icon: str, name: str, desc: str, accent: str | None = None) -> None:
    """Render a consistent themed tool/section card with optional distinct accent color."""
    if accent is None:
        accent = next((color for key, color in TOOL_ACCENTS.items() if key.lower() in name.lower()), "#2563EB")
    st.markdown(
        f"""
        <div class="tool-card" style="border-left-color: {accent};">
            <div class="tool-card-title">{icon} {name}</div>
            <div class="tool-card-desc">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
