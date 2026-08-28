"""
EDA Promo - Utility Module
==========================

Shared helper functions used across the application:

- Column type auto-detection engine
- Dataframe sampling / memory helpers
- Plotly figure styling helpers
- Download buffer helpers
- Safe execution wrappers
"""

from __future__ import annotations

import io
import math
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules import config


# ----------------------------------------------------------------------
# Column Type Detection
# ----------------------------------------------------------------------

def detect_column_types(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    Automatically classify each column of a DataFrame into one of the
    canonical type groups: Numerical, Categorical, Boolean, Datetime,
    or Text.

    The detection logic is heuristic and ordered:

    1. Datetime — if ``pd.to_datetime`` succeeds on a sample.
    2. Boolean — if the column contains only ``True``/``False`` values
       (or 0/1 with exactly two unique values).
    3. Numerical — if the dtype is numeric, or if a string column can
       be coerced to numeric for the majority of non-null values.
    4. Categorical — if the column has low cardinality relative to the
       row count.
    5. Text — everything else (free-form strings).

    Parameters
    ----------
    df : pd.DataFrame
        The input dataset.

    Returns
    -------
    Dict[str, List[str]]
        Mapping of type name -> list of column names.
    """
    result: Dict[str, List[str]] = {
        config.NUMERICAL_TYPE: [],
        config.CATEGORICAL_TYPE: [],
        config.BOOLEAN_TYPE: [],
        config.DATETIME_TYPE: [],
        config.TEXT_TYPE: [],
    }

    n_rows = len(df)

    for col in df.columns:
        series = df[col]
        non_null = series.dropna()

        # Skip fully-empty columns (classify as Text)
        if non_null.empty:
            result[config.TEXT_TYPE].append(col)
            continue

        # 1. Datetime detection
        if _is_datetime_like(series):
            result[config.DATETIME_TYPE].append(col)
            continue

        # 2. Boolean detection
        if _is_boolean_like(series):
            result[config.BOOLEAN_TYPE].append(col)
            continue

        # 3. Numerical detection
        if _is_numeric_like(series):
            result[config.NUMERICAL_TYPE].append(col)
            continue

        # 4. Categorical detection (low cardinality)
        unique_count = series.nunique(dropna=True)
        if n_rows > 0 and unique_count <= max(
            config.HIGH_CARDINALITY_THRESHOLD,
            max(2, int(n_rows * 0.05)),
        ):
            result[config.CATEGORICAL_TYPE].append(col)
            continue

        # 5. Text fallback
        result[config.TEXT_TYPE].append(col)

    return result


def _is_datetime_like(series: pd.Series) -> bool:
    """Return True if the series can be parsed as datetime."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False

    # Quick heuristic: datetime strings usually contain '-' or ':' or '/'
    first = sample.iloc[0]
    if not any(ch in first for ch in ("-", ":", "/")):
        return False

    try:
        pd.to_datetime(sample, errors="raise")
        return True
    except (ValueError, TypeError, OverflowError):
        return False


def _is_boolean_like(series: pd.Series) -> bool:
    """Return True if the series contains only boolean-like values."""
    if pd.api.types.is_bool_dtype(series):
        return True

    non_null = series.dropna()
    if non_null.empty:
        return False

    unique = set(non_null.unique())
    # Accept True/False, 1/0, "True"/"False", "yes"/"no", "Y"/"N"
    bool_sets = [
        {True, False},
        {1, 0},
        {"True", "False"},
        {"true", "false"},
        {"Yes", "No"},
        {"yes", "no"},
        {"Y", "N"},
        {"y", "n"},
    ]
    return any(unique.issubset(s) for s in bool_sets)


def _is_numeric_like(series: pd.Series) -> bool:
    """Return True if the series is numeric or coercible to numeric."""
    if pd.api.types.is_numeric_dtype(series):
        return True

    non_null = series.dropna().astype(str).head(200)
    if non_null.empty:
        return False

    # Try to coerce; require >= 90% success rate
    coerced = pd.to_numeric(non_null, errors="coerce")
    success_rate = coerced.notna().mean()
    return success_rate >= 0.9


# ----------------------------------------------------------------------
# Dataframe Helpers
# ----------------------------------------------------------------------

def get_memory_usage(df: pd.DataFrame) -> int:
    """
    Return the total memory usage of a DataFrame in bytes.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.

    Returns
    -------
    int
        Total bytes consumed.
    """
    return int(df.memory_usage(deep=True).sum())


def sample_dataframe(
    df: pd.DataFrame,
    max_rows: int = config.MAX_SAMPLE_ROWS,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """
    Return a sampled version of the dataframe if it exceeds ``max_rows``.

    Sampling is deterministic (seeded) so the UI remains stable across
    reruns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    max_rows : int, optional
        Maximum number of rows to keep.
    random_state : int, optional
        Seed for reproducible sampling.

    Returns
    -------
    pd.DataFrame
        Sampled dataframe (or the original if already small enough).
    """
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=random_state)


def get_duplicate_count(df: pd.DataFrame) -> int:
    """Return the number of fully-duplicated rows."""
    return int(df.duplicated().sum())


def get_missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a tidy summary table of missing values per column.

    Returns
    -------
    pd.DataFrame
        Columns: Column, Missing Count, Missing Percentage.
    """
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100).round(2) if len(df) else 0
    summary = pd.DataFrame(
        {
            "Column": df.columns,
            "Missing Count": missing_count.values,
            "Missing Percentage": missing_pct.values,
        }
    )
    return summary.sort_values("Missing Count", ascending=False).reset_index(drop=True)


def get_unique_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a per-column unique-value count table."""
    unique_counts = df.nunique(dropna=True)
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Unique Values": unique_counts.values,
        }
    ).sort_values("Unique Values", ascending=False).reset_index(drop=True)


def get_basic_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Return descriptive statistics for all numeric columns.

    Wraps ``df.describe()`` and adds skewness and kurtosis.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not numeric_cols:
        return pd.DataFrame()

    stats = df[numeric_cols].describe().T
    stats["skewness"] = df[numeric_cols].skew()
    stats["kurtosis"] = df[numeric_cols].kurtosis()
    stats["missing"] = df[numeric_cols].isna().sum()
    stats["missing_pct"] = (df[numeric_cols].isna().mean() * 100).round(2)
    return stats.round(4)


def get_correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Pearson correlation matrix for numeric columns.

    Returns an empty DataFrame if there are fewer than two numeric
    columns.
    """
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    return df[numeric_cols].corr(numeric_only=True)


# ----------------------------------------------------------------------
# Plotly Styling Helpers
# ----------------------------------------------------------------------

def apply_chart_style(
    fig: go.Figure,
    title: str = "",
    template: str = config.DEFAULT_TEMPLATE,
    height: int = config.DEFAULT_FIG_HEIGHT,
) -> go.Figure:
    """
    Apply consistent styling to a Plotly figure: title, template,
    font, margins, and hover mode.

    Parameters
    ----------
    fig : go.Figure
        The figure to style (mutated in place).
    title : str, optional
        Chart title.
    template : str, optional
        Plotly template name.
    height : int, optional
        Figure height in pixels.

    Returns
    -------
    go.Figure
        The styled figure (same object).
    """
    fig.update_layout(
        title={
            "text": title,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 18, "family": config.CHART_FONT_FAMILY},
        },
        template=template,
        height=height,
        font={"family": config.CHART_FONT_FAMILY, "color": config.TEXT_COLOR},
        margin={"l": 60, "r": 30, "t": 80, "b": 60},
        hovermode="closest",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def get_plotly_config() -> Dict[str, Any]:
    """Return the shared Plotly display configuration dict."""
    return config.PLOTLY_CONFIG


# ----------------------------------------------------------------------
# Download Helpers
# ----------------------------------------------------------------------

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to CSV bytes (UTF-8 with BOM for Excel)."""
    buffer = io.StringIO()
    df.to_csv(buffer, index=False)
    return buffer.getvalue().encode("utf-8-sig")


def dataframe_to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to XLSX bytes using OpenPyXL."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Cleaned Data")
    return buffer.getvalue()


def figure_to_png_bytes(fig: go.Figure) -> Optional[bytes]:
    """
    Render a Plotly figure to PNG bytes using Kaleido.

    Returns ``None`` if Kaleido is unavailable or rendering fails.
    """
    try:
        import kaleido  # noqa: F401  (ensures the engine is installed)

        png_bytes = fig.to_image(format="png", scale=2, width=1200, height=700)
        return png_bytes
    except Exception:
        return None


def figure_to_html_bytes(fig: go.Figure) -> bytes:
    """Serialize a Plotly figure to a self-contained HTML string."""
    html = fig.to_html(
        include_plotlyjs="cdn",
        full_html=True,
        config=get_plotly_config(),
    )
    return html.encode("utf-8")


# ----------------------------------------------------------------------
# Safe Execution Helpers
# ----------------------------------------------------------------------

def safe_execute(
    func: Callable[..., Any],
    *args: Any,
    default: Any = None,
    **kwargs: Any,
) -> Tuple[Any, Optional[str]]:
    """
    Execute a callable and return ``(result, error_message)``.

    If the callable raises, ``default`` is returned along with a
    human-readable error string.  This keeps the UI resilient to
    individual chart/analysis failures.

    Parameters
    ----------
    func : Callable
        The function to execute.
    *args : Any
        Positional arguments forwarded to ``func``.
    default : Any, optional
        Value returned on failure.
    **kwargs : Any
        Keyword arguments forwarded to ``func``.

    Returns
    -------
    Tuple[Any, Optional[str]]
        ``(result, None)`` on success, ``(default, message)`` on failure.
    """
    try:
        result = func(*args, **kwargs)
        return result, None
    except Exception as exc:  # noqa: BLE001 - intentionally broad
        traceback.print_exc()
        return default, f"{type(exc).__name__}: {exc}"


def format_number(value: Any, precision: int = 2) -> str:
    """
    Format a numeric value for display, handling NaN/Inf gracefully.

    Parameters
    ----------
    value : Any
        Value to format.
    precision : int, optional
        Number of decimal places.

    Returns
    -------
    str
        Formatted string.
    """
    if value is None:
        return "—"
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return "—"
        if num == int(num) and abs(num) < 1e15:
            return f"{int(num):,}"
        return f"{num:,.{precision}f}"
    except (TypeError, ValueError):
        return str(value)


def humanize_column_name(col: str) -> str:
    """
    Convert a raw column name into a human-friendly label.

    Example: ``"customer_age"`` -> ``"Customer Age"``.
    """
    if not isinstance(col, str):
        return str(col)
    return col.replace("_", " ").replace("-", " ").strip().title()