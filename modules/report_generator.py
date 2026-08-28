"""
EDA Promo - Report Generator Module
===================================

Builds a self-contained HTML report summarizing the dataset.  The
report includes:

- Executive summary (shape, types, missing, duplicates)
- Column cards with per-column stats
- Embedded Plotly charts (auto-visualization gallery)
- AI-generated insights
- Data-quality recommendations

The report is generated as a single HTML file that can be downloaded
and shared without any dependencies.
"""

from __future__ import annotations

import base64
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from modules import config, insights, utils, visualization


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def generate_html_report(
    df: pd.DataFrame,
    insights_list: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    Generate a complete self-contained HTML report.

    Parameters
    ----------
    df : pd.DataFrame
        The dataset to report on.
    insights_list : list, optional
        Pre-computed insights.  If ``None``, they are computed here.

    Returns
    -------
    str
        Full HTML document as a string.
    """
    if insights_list is None:
        insights_list = insights.generate_insights(df)

    # Compute once and reuse
    types = utils.detect_column_types(df)
    numeric_cols = types.get(config.NUMERICAL_TYPE, [])
    categorical_cols = (
        types.get(config.CATEGORICAL_TYPE, []) + types.get(config.BOOLEAN_TYPE, [])
    )

    # --- Executive summary metrics -----------------------------------
    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    missing_pct = missing_total / (n_rows * n_cols) * 100 if n_rows * n_cols else 0
    dup_count = int(df.duplicated().sum())
    mem_bytes = utils.get_memory_usage(df)

    # --- Static chart images (base64 PNG) ----------------------------
    chart_blocks: List[str] = []

    # Correlation heatmap
    if len(numeric_cols) >= 2:
        chart_blocks.append(_chart_block(
            visualization.correlation_heatmap(df),
            "Correlation Heatmap",
            "Pearson correlation between all numeric features.",
        ))

    # Histograms for up to 4 numeric columns
    for col in numeric_cols[:4]:
        try:
            chart_blocks.append(_chart_block(
                visualization.histogram_chart(df, col),
                f"Distribution of {col}",
                f"Histogram with box plot for '{col}'.",
            ))
        except Exception:
            continue

    # Category frequency for up to 2 categorical columns
    for col in categorical_cols[:2]:
        try:
            chart_blocks.append(_chart_block(
                visualization.count_plot(df, col),
                f"Frequency of {col}",
                f"Top categories in '{col}'.",
            ))
        except Exception:
            continue

    # Missing value heatmap
    if missing_total > 0:
        chart_blocks.append(_chart_block(
            visualization.missing_value_heatmap(df),
            "Missing Value Pattern",
            "Red cells indicate missing values (sampled rows).",
        ))

    # --- Build column type HTML --------------------------------------
    type_sections = ""
    for type_name in config.COLUMN_TYPE_ORDER:
        cols = types.get(type_name, [])
        if not cols:
            continue
        color = config.COLUMN_TYPE_COLORS.get(type_name, "#64748B")
        icon = config.COLUMN_TYPE_ICONS.get(type_name, "📄")
        badges = "".join(
            f'<span class="badge" style="background:{color}1A;color:{color};'
            f'border-color:{color}55">{icon} {col}</span>'
            for col in cols
        )
        type_sections += f"""
        <div class="type-section">
            <h3 style="color:{color}">{icon} {type_name} ({len(cols)})</h3>
            <div class="badge-container">{badges}</div>
        </div>
        """

    # --- Insights HTML ------------------------------------------------
    insight_cards = ""
    for ins in insights_list:
        severity_color = {
            "critical": config.DANGER_COLOR,
            "warning": config.ACCENT_COLOR,
            "info": config.PRIMARY_COLOR,
            "success": config.SUCCESS_COLOR,
        }.get(ins.get("severity", "info"), config.SECONDARY_COLOR)

        insight_cards += f"""
        <div class="insight-card" style="border-left:4px solid {severity_color}">
            <div class="insight-icon">{ins.get("icon", "💡")}</div>
            <div class="insight-body">
                <div class="insight-category" style="color:{severity_color}">
                    {ins.get("category", "Insight")}
                </div>
                <div class="insight-message">{ins.get("message", "")}</div>
            </div>
        </div>
        """

    # --- Numeric stats table ------------------------------------------
    stats_df = utils.get_basic_statistics(df)
    if stats_df.empty:
        stats_html = "<p>No numeric columns available for statistics.</p>"
    else:
        stats_html = stats_df.reset_index().rename(columns={"index": "Column"}).to_html(
            index=False, classes="data-table", border=0, float_format=lambda x: f"{x:,.2f}"
        )

    # --- HTML template --------------------------------------------------
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{config.APP_NAME} Report — {datetime.now().strftime('%Y-%m-%d %H:%M')}</title>
<style>
    :root {{
        --primary: {config.PRIMARY_COLOR};
        --bg: {config.BACKGROUND_COLOR};
        --card: {config.CARD_COLOR};
        --text: {config.TEXT_COLOR};
        --muted: {config.MUTED_TEXT_COLOR};
    }}
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
        background: var(--bg);
        color: var(--text);
        line-height: 1.6;
        padding: 24px;
    }}
    .container {{ max-width: 1200px; margin: 0 auto; }}
    .header {{
        background: linear-gradient(135deg, {config.PRIMARY_COLOR}, {config.SECONDARY_COLOR});
        color: white;
        border-radius: 16px;
        padding: 40px;
        margin-bottom: 24px;
    }}
    .header h1 {{ font-size: 2.2rem; margin-bottom: 8px; }}
    .header p {{ opacity: 0.9; font-size: 1.1rem; }}
    .header .meta {{ margin-top: 12px; font-size: 0.9rem; opacity: 0.85; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .metric-card {{
        background: var(--card);
        border-radius: 12px;
        padding: 20px;
        border: 1px solid rgba(0,0,0,0.06);
        box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }}
    .metric-card .label {{ font-size: 0.85rem; color: var(--muted); margin-bottom: 4px; }}
    .metric-card .value {{ font-size: 1.6rem; font-weight: 700; color: var(--primary); }}
    .section {{ background: var(--card); border-radius: 12px; padding: 24px; margin-bottom: 24px; border: 1px solid rgba(0,0,0,0.06); }}
    .section h2 {{ font-size: 1.3rem; margin-bottom: 16px; color: var(--text); border-bottom: 2px solid var(--primary); padding-bottom: 8px; }}
    .badge-container {{ display: flex; flex-wrap: wrap; gap: 8px; }}
    .badge {{ padding: 4px 12px; border-radius: 999px; font-size: 0.85rem; border: 1px solid; }}
    .type-section {{ margin-bottom: 16px; }}
    .type-section h3 {{ margin-bottom: 8px; font-size: 1rem; }}
    .chart-card {{ margin-bottom: 20px; }}
    .chart-card img {{ width: 100%; border-radius: 8px; border: 1px solid rgba(0,0,0,0.06); }}
    .chart-card h3 {{ font-size: 1.05rem; margin-bottom: 4px; }}
    .chart-card p {{ font-size: 0.9rem; color: var(--muted); margin-bottom: 8px; }}
    .insight-card {{ display: flex; gap: 12px; background: var(--card); border-radius: 10px; padding: 16px; margin-bottom: 12px; border: 1px solid rgba(0,0,0,0.06); }}
    .insight-icon {{ font-size: 1.6rem; }}
    .insight-category {{ font-weight: 600; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 4px; }}
    .insight-message {{ font-size: 0.95rem; }}
    .data-table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
    .data-table th, .data-table td {{ padding: 8px 12px; text-align: right; border-bottom: 1px solid rgba(0,0,0,0.06); }}
    .data-table th {{ background: rgba(79,70,229,0.06); color: var(--primary); position: sticky; top: 0; }}
    .data-table tr:hover {{ background: rgba(0,0,0,0.02); }}
    .table-wrap {{ overflow-x: auto; }}
    .footer {{ text-align: center; color: var(--muted); font-size: 0.85rem; padding: 24px 0; }}
    @media (max-width: 768px) {{
        .header {{ padding: 24px; }}
        .header h1 {{ font-size: 1.5rem; }}
        .grid {{ grid-template-columns: repeat(2, 1fr); }}
    }}
</style>
</head>
<body>
<div class="container">

    <div class="header">
        <h1>📊 {config.APP_NAME} — EDA Report</h1>
        <p>Automated Exploratory Data Analysis & Insights</p>
        <div class="meta">
            Generated on {datetime.now().strftime('%B %d, %Y at %H:%M')} ·
            {config.APP_VERSION}
        </div>
    </div>

    <div class="grid">
        <div class="metric-card"><div class="label">Rows</div><div class="value">{n_rows:,}</div></div>
        <div class="metric-card"><div class="label">Columns</div><div class="value">{n_cols}</div></div>
        <div class="metric-card"><div class="label">Missing Cells</div><div class="value">{missing_total:,} ({missing_pct:.1f}%)</div></div>
        <div class="metric-card"><div class="label">Duplicates</div><div class="value">{dup_count:,}</div></div>
        <div class="metric-card"><div class="label">Memory</div><div class="value">{config.format_bytes(mem_bytes)}</div></div>
        <div class="metric-card"><div class="label">Numeric / Category</div><div class="value">{len(numeric_cols)} / {len(categorical_cols)}</div></div>
    </div>

    <div class="section">
        <h2>🧬 Column Types</h2>
        {type_sections}
    </div>

    <div class="section">
        <h2>💡 AI Insights</h2>
        {insight_cards if insight_cards else '<p>No insights generated.</p>'}
    </div>

    <div class="section">
        <h2>📈 Visualizations</h2>
        {"".join(chart_blocks) if chart_blocks else '<p>No charts could be generated.</p>'}
    </div>

    <div class="section">
        <h2>📐 Descriptive Statistics</h2>
        <div class="table-wrap">{stats_html}</div>
    </div>

    <div class="footer">
        Generated with ❤️ by <strong>{config.APP_NAME} v{config.APP_VERSION}</strong> —
        {config.APP_TAGLINE}
    </div>

</div>
</body>
</html>
"""

    return html


# ----------------------------------------------------------------------
# Internal Helpers
# ----------------------------------------------------------------------

def _chart_block(
    fig,
    title: str,
    caption: str,
) -> str:
    """
    Render a Plotly figure to base64 PNG and wrap it in a chart card.

    Parameters
    ----------
    fig : go.Figure
        The chart to embed.
    title : str
        Chart card title.
    caption : str
        Short descriptive caption.

    Returns
    -------
    str
        HTML snippet for the card.
    """
    try:
        png_bytes = utils.figure_to_png_bytes(fig)
        if png_bytes is None:
            return ""
        b64 = base64.b64encode(png_bytes).decode("utf-8")
        img_tag = f'<img src="data:image/png;base64,{b64}" alt="{title}">'
    except Exception:
        return ""

    return f"""
    <div class="chart-card">
        <h3>{title}</h3>
        <p>{caption}</p>
        {img_tag}
    </div>
    """