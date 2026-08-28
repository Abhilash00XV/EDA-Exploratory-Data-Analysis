"""
EDA Promo - Configuration Module
================================

Central configuration for the entire application. Contains:
- Application metadata and versioning
- Style constants (theme colors, fonts)
- Column type definitions
- Chart configuration presets
- File upload constraints
- Caching policies

This module is the single source of truth for tunable application
settings.  Values are intentionally isolated here so that frontend
tweaks never require changes to the analytics logic.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Path Configuration
# ----------------------------------------------------------------------

# Root directory of the project (two levels up from this file: modules/ -> root)
ROOT_DIR: Path = Path(__file__).resolve().parent.parent

# Data directories
DOWNLOADS_DIR: Path = ROOT_DIR / "downloads"
TEMP_DIR: Path = ROOT_DIR / "temp"
ASSETS_DIR: Path = ROOT_DIR / "assets"

# Ensure directories exist at import time (safe, idempotent)
for _dir in (DOWNLOADS_DIR, TEMP_DIR, ASSETS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# Application Metadata
# ----------------------------------------------------------------------

APP_NAME: str = "EDA Promo"
APP_TAGLINE: str = "AI-Powered Automated Exploratory Data Analysis"
APP_VERSION: str = "1.0.0"
APP_ICON: str = "📊"
APP_DESCRIPTION: str = (
    "Upload any CSV, XLSX or XLS dataset and instantly receive "
    "professional visualizations, clean data, and human-readable "
    "AI-generated insights — no code required."
)


# ----------------------------------------------------------------------
# Brand / Theme Colors (modern data-analytics palette)
# ----------------------------------------------------------------------

PRIMARY_COLOR: str = "#4F46E5"      # Indigo
SECONDARY_COLOR: str = "#06B6D4"    # Cyan
ACCENT_COLOR: str = "#F59E0B"       # Amber
SUCCESS_COLOR: str = "#10B981"      # Emerald
DANGER_COLOR: str = "#EF4444"       # Red
BACKGROUND_COLOR: str = "#F8FAFC"   # Slate-50
CARD_COLOR: str = "#FFFFFF"
TEXT_COLOR: str = "#1E293B"
MUTED_TEXT_COLOR: str = "#64748B"

# Plotly template names (must be valid Plotly templates)
PLOTLY_TEMPLATES: List[str] = [
    "plotly",
    "plotly_white",
    "plotly_dark",
    "seaborn",
    "ggplot2",
    "presentation",
    "simple_white",
]

# Categorical palette used for bar/pie charts
CATEGORICAL_COLORS: List[str] = [
    "#4F46E5",
    "#06B6D4",
    "#F59E0B",
    "#10B981",
    "#EF4444",
    "#8B5CF6",
    "#EC4899",
    "#14B8A6",
    "#F97316",
    "#6366F1",
]

# Sequential palette used for heatmaps / distributions
HEATMAP_COLORS: List[str] = [
    "#0F172A",
    "#1E3A8A",
    "#2563EB",
    "#06B6D4",
    "#34D399",
    "#FDE047",
    "#FACC15",
]


# ----------------------------------------------------------------------
# Column Type Definitions
# ----------------------------------------------------------------------

# Canonical column type categories used by the auto-detection engine
NUMERICAL_TYPE: str = "Numerical"
CATEGORICAL_TYPE: str = "Categorical"
BOOLEAN_TYPE: str = "Boolean"
DATETIME_TYPE: str = "Datetime"
TEXT_TYPE: str = "Text"

# Ordered list used for UI rendering
COLUMN_TYPE_ORDER: List[str] = [
    NUMERICAL_TYPE,
    CATEGORICAL_TYPE,
    BOOLEAN_TYPE,
    DATETIME_TYPE,
    TEXT_TYPE,
]

# Color mapping per type for the type badges in the UI
COLUMN_TYPE_COLORS: Dict[str, str] = {
    NUMERICAL_TYPE: "#2563EB",      # Blue
    CATEGORICAL_TYPE: "#F59E0B",    # Amber
    BOOLEAN_TYPE: "#10B981",        # Emerald
    DATETIME_TYPE: "#8B5CF6",       # Violet
    TEXT_TYPE: "#64748B",           # Slate
}

# Icons per type
COLUMN_TYPE_ICONS: Dict[str, str] = {
    NUMERICAL_TYPE: "🔢",
    CATEGORICAL_TYPE: "🏷️",
    BOOLEAN_TYPE: "✅",
    DATETIME_TYPE: "📅",
    TEXT_TYPE: "📝",
}


# ----------------------------------------------------------------------
# File Upload Constraints
# ----------------------------------------------------------------------

ALLOWED_EXTENSIONS: List[str] = ["csv", "xlsx", "xls"]
ALLOWED_MIME_TYPES: List[str] = [
    "text/csv",
    "text/plain",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.ms-excel",
    "application/octet-stream",
]

# Max upload size in bytes (500 MB)
MAX_UPLOAD_SIZE_BYTES: int = 500 * 1024 * 1024

# Number of rows to preview in the "Data Preview" section
PREVIEW_ROWS: int = 100

# Sampling threshold: for datasets larger than this, visualizations
# will sample rows to keep the UI responsive.
SAMPLING_THRESHOLD: int = 200_000
MAX_SAMPLE_ROWS: int = 50_000

# Maximum cardinality that we consider "low-cardinality" for
# categorical column analysis.
HIGH_CARDINALITY_THRESHOLD: int = 50

# Minimum unique ratio below which a column is considered "low
# cardinality" / potential target for encoding.
CONSTANT_COLUMN_THRESHOLD: float = 0.005

# Correlation threshold for "strong" relationships
STRONG_CORRELATION_THRESHOLD: float = 0.7

# Skewness threshold for "highly skewed" features
SKEWNESS_THRESHOLD: float = 1.0

# Outlier detection: IQR multiplier
IQR_MULTIPLIER: float = 1.5


# ----------------------------------------------------------------------
# Chart Configuration Presets
# ----------------------------------------------------------------------

# Default figure height (px) used for most charts
DEFAULT_FIG_HEIGHT: int = 450

# Shared font family for plotly figures (fallback chain)
CHART_FONT_FAMILY: str = "Segoe UI, Arial, sans-serif"

# Default chart theme index (points into PLOTLY_TEMPLATES)
DEFAULT_TEMPLATE: str = "plotly_white"

# Plotly config passed to every figure
PLOTLY_CONFIG: Dict[str, object] = {
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "toImageButtonOptions": {
        "format": "png",
        "filename": "eda_promo_chart",
        "height": 700,
        "width": 1200,
        "scale": 2,
    },
}

# Charts generated in "Auto Visualization" mode
AUTO_VISUALIZATION_TYPES: List[str] = [
    "Histogram",
    "KDE Distribution",
    "Bar Chart",
    "Pie Chart",
    "Line Chart",
    "Scatter Plot",
    "Bubble Chart",
    "Box Plot",
    "Violin Plot",
    "Strip Plot",
    "Count Plot",
    "Correlation Heatmap",
    "Pair Plot",
    "Missing Value Heatmap",
    "Distribution Matrix",
    "Category Frequency Chart",
]


# ----------------------------------------------------------------------
# Data Cleaning Defaults
# ----------------------------------------------------------------------

# Fill-strategy display names -> internal keys
FILL_STRATEGIES: Dict[str, str] = {
    "Mean": "mean",
    "Median": "median",
    "Mode": "mode",
    "Constant": "constant",
}

DEFAULT_FILL_CONSTANT: str = "0"

# Encoding approaches
ENCODING_OPTIONS: List[str] = ["Label Encoding", "One-Hot Encoding"]

# Scaling approaches
SCALING_OPTIONS: List[str] = [
    "Min-Max Scaling",
    "Standard Scaling",
    "Robust Scaling",
]


# ----------------------------------------------------------------------
# Streamlit Page Settings
# ----------------------------------------------------------------------

PAGE_LAYOUT: str = "wide"
PAGE_MENU_ITEMS: Dict[str, str] = {
    "Get Help": "https://github.com/eda-promo/eda-promo",
    "Report a bug": "https://github.com/eda-promo/eda-promo/issues",
    "About": (
        f"**{APP_NAME} v{APP_VERSION}** — {APP_TAGLINE}. "
        "Built with Streamlit, Pandas, Plotly & scikit-learn."
    ),
}


# ----------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------

RANDOM_STATE: int = 42

# Date format used when normalizing datetime columns
DATETIME_FORMAT: str = "%Y-%m-%d"

# Bytes formatting units
BYTE_UNITS: List[str] = ["B", "KB", "MB", "GB"]


def format_bytes(num: float) -> str:
    """
    Convert a byte count into a human-readable string.

    Parameters
    ----------
    num : float
        Number of bytes.

    Returns
    -------
    str
        Human readable representation, e.g. ``"2.5 MB"``.
    """
    if num < 0:
        return "0 B"
    if num == 0:
        return "0 B"

    for unit in BYTE_UNITS:
        if abs(num) < 1024.0 or unit == BYTE_UNITS[-1]:
            if unit == "B":
                return f"{num:.0f} {unit}"
            return f"{num:.2f} {unit}"
        num /= 1024.0

    return f"{num:.2f} GB"