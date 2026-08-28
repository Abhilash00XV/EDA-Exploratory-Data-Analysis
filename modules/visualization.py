"""
EDA Promo - Visualization Module
================================

Generates all Plotly charts used by the application:

- Univariate charts: histogram, KDE, bar, pie, count
- Bivariate charts: scatter, bubble, line
- Distribution charts: box, violin, strip
- Matrix charts: correlation heatmap, pair plot, distribution matrix
- Missing-value heatmap
- Category frequency charts

Every function returns a ``plotly.graph_objects.Figure`` and never
mutates the input DataFrame.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modules import config, utils


# ----------------------------------------------------------------------
# Univariate Charts
# ----------------------------------------------------------------------

def histogram_chart(
    df: pd.DataFrame,
    column: str,
    bins: int = 30,
    color: str = config.PRIMARY_COLOR,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a histogram for a numeric column."""
    data = df[column].dropna()
    fig = px.histogram(
        data,
        x=column,
        nbins=bins,
        color_discrete_sequence=[color],
        marginal="box",
    )
    fig.update_traces(
        hovertemplate=f"<b>{column}</b>: %{{x}}<br>Count: %{{y}}<extra></extra>"
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"Distribution of {utils.humanize_column_name(column)}",
        template=template,
    )
    fig.update_xaxes(title_text=column)
    fig.update_yaxes(title_text="Frequency")
    return fig


def kde_chart(
    df: pd.DataFrame,
    column: str,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a KDE (kernel density estimate) plot for a numeric column."""
    data = df[column].dropna()
    fig = ff.create_distplot(
        [data], group_labels=[column], show_hist=False, show_rug=True
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"KDE Distribution of {utils.humanize_column_name(column)}",
        template=template,
    )
    fig.update_xaxes(title_text=column)
    fig.update_yaxes(title_text="Density")
    return fig


def bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: Optional[str] = None,
    aggregation: str = "count",
    top_n: int = 20,
    color: str = config.PRIMARY_COLOR,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Build a bar chart.

    - If ``y_col`` is None, counts the values of ``x_col``
      (aggregation is ignored).
    - Otherwise aggregates ``y_col`` against ``x_col`` using the
      requested aggregation function.
    """
    data = df.copy()

    if y_col is None:
        counts = data[x_col].value_counts().head(top_n)
        fig = px.bar(
            x=counts.index.astype(str),
            y=counts.values,
            color_discrete_sequence=[color],
        )
        fig.update_layout(
            xaxis_title=utils.humanize_column_name(x_col),
            yaxis_title="Count",
        )
        fig.update_traces(
            hovertemplate=f"<b>%{{x}}</b><br>Count: %{{y}}<extra></extra>",
            marker_line_width=0,
        )
    else:
        aggregation_key = aggregation.lower()
        if aggregation_key == "mean":
            agg_func = "mean"
        elif aggregation_key == "median":
            agg_func = "median"
        elif aggregation_key == "sum":
            agg_func = "sum"
        elif aggregation_key == "min":
            agg_func = "min"
        elif aggregation_key == "max":
            agg_func = "max"
        else:
            agg_func = "mean"

        grouped = (
            data.groupby(x_col)[y_col]
            .agg(agg_func)
            .sort_values(ascending=False)
            .head(top_n)
        )
        fig = px.bar(
            x=grouped.index.astype(str),
            y=grouped.values,
            color_discrete_sequence=[color],
        )
        fig.update_layout(
            xaxis_title=utils.humanize_column_name(x_col),
            yaxis_title=f"{aggregation.capitalize()} of {utils.humanize_column_name(y_col)}",
        )
        fig.update_traces(
            hovertemplate=f"<b>%{{x}}</b><br>{aggregation.capitalize()}: %{{y:.2f}}<extra></extra>",
            marker_line_width=0,
        )

    fig = utils.apply_chart_style(
        fig,
        title=f"{utils.humanize_column_name(x_col)} vs {utils.humanize_column_name(y_col or 'Count')}",
        template=template,
    )
    fig.update_xaxes(tickangle=35)
    return fig


def pie_chart(
    df: pd.DataFrame,
    column: str,
    top_n: int = 10,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a pie/donut chart of the value distribution of a column."""
    counts = df[column].value_counts().head(top_n)
    if counts.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title=f"{column} Distribution", template=template)

    # Merge small categories into "Other"
    total = len(df[column].dropna())
    if total > 0 and len(df[column].dropna()) > top_n:
        top = counts
        other_count = total - top.sum()
        labels = list(top.index.astype(str)) + ["Other"]
        values = list(top.values) + [other_count]
    else:
        labels = counts.index.astype(str).tolist()
        values = counts.values.tolist()

    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                textinfo="percent+label",
                hoverinfo="label+percent+value",
                marker=dict(
                    colors=config.CATEGORICAL_COLORS
                    * (max(1, (len(labels) + len(config.CATEGORICAL_COLORS) - 1) // len(config.CATEGORICAL_COLORS)))
                ),
            )
        ]
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"Distribution of {utils.humanize_column_name(column)}",
        template=template,
    )
    fig.update_layout(showlegend=False)
    return fig


def count_plot(
    df: pd.DataFrame,
    column: str,
    top_n: int = 30,
    color: str = config.SECONDARY_COLOR,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a horizontal count plot for categorical columns."""
    counts = df[column].value_counts().head(top_n)

    if counts.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title=f"{column} — Count Plot", template=template)

    fig = go.Figure(
        data=[
            go.Bar(
                x=counts.values[::-1],
                y=counts.index.astype(str)[::-1],
                orientation="h",
                marker=dict(
                    color=counts.values[::-1],
                    colorscale="Viridis",
                    line=dict(width=0),
                ),
                hovertemplate="<b>%{y}</b><br>Count: %{x}<extra></extra>",
            )
        ]
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"Frequency of {utils.humanize_column_name(column)}",
        template=template,
    )
    fig.update_xaxes(title_text="Count")
    fig.update_yaxes(title_text=utils.humanize_column_name(column))
    return fig


# ----------------------------------------------------------------------
# Bivariate Charts
# ----------------------------------------------------------------------

def scatter_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a scatter plot with optional color/size encoding."""
    data = df[[x_col, y_col] + ([color_col] if color_col else []) +
              ([size_col] if size_col else [])].dropna()

    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No valid data for scatter plot", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title=f"{x_col} vs {y_col}", template=template)

    symbol = None
    if color_col is not None:
        # Convert color column to string for discrete coloring
        data = data.copy()
        data["_color_label"] = data[color_col].astype(str)
        color_col = "_color_label"

    fig = px.scatter(
        data,
        x=x_col,
        y=y_col,
        color=color_col,
        size=size_col,
        opacity=0.7,
        marginal_x="histogram",
        marginal_y="histogram",
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"{utils.humanize_column_name(x_col)} vs {utils.humanize_column_name(y_col)}",
        template=template,
    )
    fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    return fig


def bubble_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    size_col: str,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a bubble chart where the bubble size encodes a third dimension."""
    cols = [x_col, y_col, size_col]
    if color_col:
        cols.append(color_col)
    data = df[cols].dropna()

    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No valid data for bubble chart", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title=f"{x_col} vs {y_col}", template=template)

    fig = px.scatter(
        data,
        x=x_col,
        y=y_col,
        size=size_col,
        color=color_col,
        hover_name=None,
        opacity=0.7,
        size_max=60,
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    fig.update_traces(
        hovertemplate=(
            f"<b>{x_col}</b>: %{{x}}<br>"
            f"<b>{y_col}</b>: %{{y}}<br>"
            f"<b>{size_col}</b>: %{{marker.size}}<extra></extra>"
        )
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"Bubble Chart: {utils.humanize_column_name(x_col)} vs {utils.humanize_column_name(y_col)}",
        template=template,
    )
    fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    return fig


def line_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a line chart (works well with datetime x-axes)."""
    data = df[[x_col, y_col] + ([color_col] if color_col else [])].dropna()

    if len(data) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No valid data for line chart", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title=f"{x_col} vs {y_col}", template=template)

    # Sort by x for clean lines
    try:
        data = data.sort_values(x_col)
    except TypeError:
        data = data.sort_values(x_col, key=lambda s: s.astype(str))

    fig = px.line(
        data,
        x=x_col,
        y=y_col,
        color=color_col,
        markers=True,
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    fig.update_traces(hovertemplate=f"<b>{x_col}</b>: %{{x}}<br><b>{y_col}</b>: %{{y}}<extra></extra>")
    fig = utils.apply_chart_style(
        fig,
        title=f"Trend: {utils.humanize_column_name(y_col)} over {utils.humanize_column_name(x_col)}",
        template=template,
    )
    fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    return fig


# ----------------------------------------------------------------------
# Distribution Charts
# ----------------------------------------------------------------------

def box_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a box plot for numeric columns, optionally grouped."""
    data = df[[y_col] + ([x_col] if x_col else []) +
              ([color_col] if color_col else [])].dropna()

    fig = px.box(
        data,
        x=x_col,
        y=y_col,
        color=color_col,
        points="outliers",
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    title = f"Box Plot of {utils.humanize_column_name(y_col)}"
    if x_col:
        title += f" by {utils.humanize_column_name(x_col)}"

    fig = utils.apply_chart_style(fig, title=title, template=template)
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    if x_col:
        fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    return fig


def violin_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a violin plot for numeric columns, optionally grouped."""
    data = df[[y_col] + ([x_col] if x_col else []) +
              ([color_col] if color_col else [])].dropna()

    fig = px.violin(
        data,
        x=x_col,
        y=y_col,
        color=color_col,
        box=True,
        points="outliers",
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    title = f"Violin Plot of {utils.humanize_column_name(y_col)}"
    if x_col:
        title += f" by {utils.humanize_column_name(x_col)}"

    fig = utils.apply_chart_style(fig, title=title, template=template)
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    if x_col:
        fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    return fig


def strip_plot(
    df: pd.DataFrame,
    y_col: str,
    x_col: Optional[str] = None,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a strip/jitter plot of numeric values."""
    data = df[[y_col] + ([x_col] if x_col else []) +
              ([color_col] if color_col else [])].dropna()

    fig = px.strip(
        data,
        x=x_col,
        y=y_col,
        color=color_col,
        color_discrete_sequence=config.CATEGORICAL_COLORS,
    )
    title = f"Strip Plot of {utils.humanize_column_name(y_col)}"
    if x_col:
        title += f" by {utils.humanize_column_name(x_col)}"

    fig = utils.apply_chart_style(fig, title=title, template=template)
    fig.update_yaxes(title_text=utils.humanize_column_name(y_col))
    if x_col:
        fig.update_xaxes(title_text=utils.humanize_column_name(x_col))
    return fig


# ----------------------------------------------------------------------
# Matrix Charts
# ----------------------------------------------------------------------

def correlation_heatmap(
    df: pd.DataFrame,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """Build a Pearson correlation heatmap for numeric columns."""
    corr = utils.get_correlation_matrix(df)
    if corr.empty or corr.shape[0] < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Need at least 2 numeric columns to compute correlations",
            showarrow=False,
            font={"size": 16},
        )
        return utils.apply_chart_style(fig, title="Correlation Heatmap", template=template)

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=corr.round(3).values.astype(str),
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b> vs <b>%{x}</b>: %{z:.3f}<extra></extra>",
            colorbar=dict(title="Correlation", thickness=15),
        )
    )
    fig = utils.apply_chart_style(
        fig,
        title="Correlation Heatmap",
        template=template,
        height=min(700, 120 + corr.shape[0] * 45),
    )
    fig.update_xaxes(tickangle=-45)
    return fig


def pair_plot(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    max_cols: int = 5,
    color_col: Optional[str] = None,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Build a pair-plot (scatter matrix) for up to ``max_cols`` numeric
    columns.  For more than ``max_cols`` columns, only the first
    ``max_cols`` (in the given order) are used.
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        fig = go.Figure()
        fig.add_annotation(
            text="Need at least 2 numeric columns for a pair plot",
            showarrow=False,
            font={"size": 16},
        )
        return utils.apply_chart_style(fig, title="Pair Plot", template=template)

    # Cap the number of columns for performance
    cols = numeric_cols[:max_cols]
    dims: List[Any] = []
    for col in cols:
        dims.append(
            go.splom.Dimension(
                label=utils.humanize_column_name(col),
                values=df[col].dropna().values,
            )
        )

    fig = go.Figure(
        data=go.Splom(
            dimensions=dims,
            diagonal_visible=True,
            showupperhalf=False,
            marker=dict(
                size=5,
                opacity=0.6,
                color=config.PRIMARY_COLOR,
            ),
        )
    )
    fig = utils.apply_chart_style(
        fig,
        title="Pair Plot (Scatter Matrix)",
        template=template,
        height=min(1100, 400 + len(cols) * 130),
    )
    fig.update_layout(width=min(1100, 400 + len(cols) * 130))
    return fig


def distribution_matrix(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    max_cols: int = 6,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Build a grid of histograms for numeric columns (up to
    ``max_cols`` columns) in a single figure.
    """
    if numeric_cols is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    cols = numeric_cols[:max_cols]
    if not cols:
        fig = go.Figure()
        fig.add_annotation(
            text="No numeric columns available",
            showarrow=False,
            font={"size": 16},
        )
        return utils.apply_chart_style(fig, title="Distribution Matrix", template=template)

    n_cols = len(cols)
    grid_cols = min(3, n_cols)
    grid_rows = int(np.ceil(n_cols / grid_cols))

    fig = make_subplots(
        rows=grid_rows,
        cols=grid_cols,
        subplot_titles=[utils.humanize_column_name(c) for c in cols],
    )

    for idx, col in enumerate(cols):
        row = idx // grid_cols + 1
        col_pos = idx % grid_cols + 1
        data = df[col].dropna()

        # If the data is numeric, show a histogram; else a bar of counts
        if pd.api.types.is_numeric_dtype(data):
            fig.add_trace(
                go.Histogram(
                    x=data,
                    name=col,
                    marker_color=config.CATEGORICAL_COLORS[idx % len(config.CATEGORICAL_COLORS)],
                    opacity=0.8,
                ),
                row=row,
                col=col_pos,
            )
        else:
            counts = data.value_counts().head(20)
            fig.add_trace(
                go.Bar(
                    x=counts.index.astype(str),
                    y=counts.values,
                    name=col,
                    marker_color=config.CATEGORICAL_COLORS[idx % len(config.CATEGORICAL_COLORS)],
                ),
                row=row,
                col=col_pos,
            )

    fig.update_layout(showlegend=False)
    fig = utils.apply_chart_style(
        fig,
        title="Distribution Matrix",
        template=template,
        height=grid_rows * 360,
    )
    return fig


def missing_value_heatmap(
    df: pd.DataFrame,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Build a heatmap showing the pattern of missing data.

    Each cell is 1 (missing) or 0 (present).  Columns are sorted by
    missing rate; rows are the first ``sample_size`` rows.
    """
    sample = utils.sample_dataframe(df)

    # Sort columns by missing percentage
    missing_pct = sample.isna().mean()
    sorted_cols = missing_pct.sort_values(ascending=False).index.tolist()

    if len(sorted_cols) == 0:
        fig = go.Figure()
        fig.add_annotation(text="No columns available", showarrow=False, font={"size": 16})
        return utils.apply_chart_style(fig, title="Missing Value Heatmap", template=template)

    matrix = sample[sorted_cols].isna().astype(int)

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix.values,
            x=sorted_cols,
            y=list(range(len(matrix))),
            colorscale=[[0, "#10B981"], [1, "#EF4444"]],
            showscale=False,
            hovertemplate="<b>%{x}</b><br>Row: %{y}<br>Missing: %{z}<extra></extra>",
        )
    )
    fig = utils.apply_chart_style(
        fig,
        title=f"Missing Value Pattern (sampled to {len(matrix):,} rows)",
        template=template,
        height=max(300, min(800, 120 + len(sorted_cols) * 40)),
    )
    fig.update_xaxes(tickangle=-45)
    fig.update_yaxes(title_text="Row Index")
    return fig


def category_frequency_chart(
    df: pd.DataFrame,
    categorical_cols: Optional[List[str]] = None,
    top_n: int = 10,
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Build a multi-subplot grid of top-N category frequency bar charts
    for the specified (or auto-detected) categorical columns.
    """
    types = utils.detect_column_types(df)
    if categorical_cols is None or not categorical_cols:
        categorical_cols = types.get(config.CATEGORICAL_TYPE, [])
        # Also include Boolean columns as they are categorical in nature
        categorical_cols += types.get(config.BOOLEAN_TYPE, [])

    if not categorical_cols:
        fig = go.Figure()
        fig.add_annotation(
            text="No categorical columns found in the dataset",
            showarrow=False,
            font={"size": 16},
        )
        return utils.apply_chart_style(fig, title="Category Frequency", template=template)

    cols = categorical_cols[:6]
    grid_cols = min(2, len(cols))
    grid_rows = int(np.ceil(len(cols) / grid_cols))

    fig = make_subplots(
        rows=grid_rows,
        cols=grid_cols,
        subplot_titles=[utils.humanize_column_name(c) for c in cols],
        shared_yaxes=False,
    )

    for idx, col in enumerate(cols):
        row = idx // grid_cols + 1
        col_pos = idx % grid_cols + 1
        counts = df[col].value_counts().head(top_n)

        if counts.empty:
            continue

        fig.add_trace(
            go.Bar(
                x=counts.index.astype(str),
                y=counts.values,
                name=col,
                marker_color=config.CATEGORICAL_COLORS[idx % len(config.CATEGORICAL_COLORS)],
                hovertemplate=f"<b>{col}</b>: %{{x}}<br>Count: %{{y}}<extra></extra>",
            ),
            row=row,
            col=col_pos,
        )

    fig.update_layout(showlegend=False)
    fig = utils.apply_chart_style(
        fig,
        title="Category Frequency",
        template=template,
        height=grid_rows * 400,
    )
    return fig


# ----------------------------------------------------------------------
# Custom Visualization Builder
# ----------------------------------------------------------------------

def build_custom_chart(
    df: pd.DataFrame,
    chart_type: str,
    x_col: str,
    y_col: Optional[str] = None,
    color_col: Optional[str] = None,
    size_col: Optional[str] = None,
    aggregation: str = "count",
    template: str = config.DEFAULT_TEMPLATE,
) -> go.Figure:
    """
    Dispatch to the correct chart builder based on the user's choices
    in the "Custom Visualization" section.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    chart_type : str
        One of the supported chart names.
    x_col : str
        X-axis column.
    y_col : str, optional
        Y-axis column (required for some chart types).
    color_col : str, optional
        Color encoding column.
    size_col : str, optional
        Size encoding column (bubble only).
    aggregation : str
        Aggregation function for bar charts: count/mean/median/sum/
        min/max.
    template : str
        Plotly template name.

    Returns
    -------
    go.Figure
        The generated figure.
    """
    chart_type_key = chart_type.strip().lower()

    if chart_type_key in ("histogram", "hist"):
        return histogram_chart(df, x_col, template=template)

    if chart_type_key in ("kde", "kde distribution", "density"):
        return kde_chart(df, x_col, template=template)

    if chart_type_key in ("bar", "bar chart"):
        return bar_chart(
            df,
            x_col,
            y_col,
            aggregation=aggregation,
            color=config.PRIMARY_COLOR if not color_col else config.SECONDARY_COLOR,
            template=template,
        )

    if chart_type_key in ("pie", "pie chart"):
        return pie_chart(df, x_col, template=template)

    if chart_type_key in ("count", "count plot", "frequency"):
        return count_plot(df, x_col, template=template)

    if chart_type_key in ("line", "line chart", "trend"):
        if y_col is None:
            raise ValueError("Line chart requires a Y-axis column.")
        return line_chart(df, x_col, y_col, color_col=color_col, template=template)

    if chart_type_key in ("scatter", "scatter plot"):
        if y_col is None:
            raise ValueError("Scatter plot requires a Y-axis column.")
        return scatter_plot(df, x_col, y_col, color_col=color_col, size_col=size_col, template=template)

    if chart_type_key in ("bubble", "bubble chart"):
        if y_col is None:
            raise ValueError("Bubble chart requires a Y-axis column.")
        size = size_col or x_col
        return bubble_chart(df, x_col, y_col, size, color_col=color_col, template=template)

    if chart_type_key in ("box", "box plot"):
        if y_col is None:
            raise ValueError("Box plot requires a Y-axis column.")
        return box_plot(df, y_col, x_col=x_col, color_col=color_col, template=template)

    if chart_type_key in ("violin", "violin plot"):
        if y_col is None:
            raise ValueError("Violin plot requires a Y-axis column.")
        return violin_plot(df, y_col, x_col=x_col, color_col=color_col, template=template)

    if chart_type_key in ("strip", "strip plot"):
        if y_col is None:
            raise ValueError("Strip plot requires a Y-axis column.")
        return strip_plot(df, y_col, x_col=x_col, color_col=color_col, template=template)

    if chart_type_key in ("heatmap", "correlation heatmap"):
        return correlation_heatmap(df, template=template)

    if chart_type_key in ("pair", "pair plot", "scatter matrix"):
        return pair_plot(df, template=template)

    if chart_type_key in ("missing", "missing value heatmap"):
        return missing_value_heatmap(df, template=template)

    if chart_type_key in ("distribution matrix", "subplot grid"):
        return distribution_matrix(df, template=template)

    if chart_type_key in ("category frequency",):
        return category_frequency_chart(df, template=template)

    raise ValueError(f"Unsupported chart type: {chart_type}")