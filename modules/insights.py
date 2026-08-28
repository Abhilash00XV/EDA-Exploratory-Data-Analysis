"""
EDA Promo - AI Insight Generator
================================

Automatically analyzes a dataset and produces human-readable insights
in plain language.  The analysis covers:

- Dataset health (shape, missing values, duplicates)
- Correlations (strong positive / negative)
- Skewness
- Outlier detection (IQR method)
- Constant / high-cardinality columns
- Class imbalance in categorical columns
- Missing-value recommendations
- Most common categories
- Largest numerical ranges
- Data-quality issues (mixed types, odd strings)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from modules import config, utils


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

def generate_insights(
    df: pd.DataFrame,
    max_insights: int = 25,
) -> List[Dict[str, str]]:
    """
    Generate a ranked list of human-readable insights.

    Parameters
    ----------
    df : pd.DataFrame
        The input dataset.
    max_insights : int, optional
        Maximum number of insights to return.

    Returns
    -------
    List[Dict[str, str]]
        Each dict has the keys ``icon`` (emoji), ``category``
        (e.g. "Data Quality"), ``message`` (plain-language text), and
        ``severity`` ("info", "warning", "critical", "success").
    """
    insights: List[Dict[str, str]] = []

    types = utils.detect_column_types(df)
    numeric_cols = types.get(config.NUMERICAL_TYPE, [])
    categorical_cols = types.get(config.CATEGORICAL_TYPE, [])
    boolean_cols = types.get(config.BOOLEAN_TYPE, [])
    datetime_cols = types.get(config.DATETIME_TYPE, [])
    text_cols = types.get(config.TEXT_TYPE, [])

    # ------------------------------------------------------------------
    # 1. Dataset Health
    # ------------------------------------------------------------------
    n_rows, n_cols = df.shape
    insights.append(
        {
            "icon": "📊",
            "category": "Dataset Overview",
            "message": (
                f"Your dataset contains **{n_rows:,} rows** and "
                f"**{n_cols} columns**."
            ),
            "severity": "info",
        }
    )

    # Memory usage
    mem_bytes = utils.get_memory_usage(df)
    insights.append(
        {
            "icon": "💾",
            "category": "Dataset Overview",
            "message": f"The dataset occupies approximately **{config.format_bytes(mem_bytes)}** in memory.",
            "severity": "info",
        }
    )

    # Missing values
    missing_total = int(df.isna().sum().sum())
    if missing_total == 0:
        insights.append(
            {
                "icon": "✅",
                "category": "Data Quality",
                "message": "**No missing values** were found — great data quality!",
                "severity": "success",
            }
        )
    else:
        missing_pct = missing_total / (n_rows * n_cols) * 100 if n_rows * n_cols else 0
        insights.append(
            {
                "icon": "⚠️",
                "category": "Data Quality",
                "message": (
                    f"Found **{missing_total:,} missing values** "
                    f"({missing_pct:.1f}% of all cells).  Consider imputing "
                    f"or dropping them."
                ),
                "severity": "warning" if missing_pct > 10 else "info",
            }
        )

    # Duplicates
    dup_count = utils.get_duplicate_count(df)
    if dup_count > 0:
        dup_pct = dup_count / n_rows * 100 if n_rows else 0
        insights.append(
            {
                "icon": "🔁",
                "category": "Data Quality",
                "message": (
                    f"**{dup_count:,} duplicate rows** ({dup_pct:.1f}%) "
                    f"were detected.  Removing them is recommended."
                ),
                "severity": "warning" if dup_pct > 5 else "info",
            }
        )
    else:
        insights.append(
            {
                "icon": "✨",
                "category": "Data Quality",
                "message": "No duplicate rows detected.",
                "severity": "success",
            }
        )

    # ------------------------------------------------------------------
    # 2. Column Type Breakdown
    # ------------------------------------------------------------------
    type_summary = ", ".join(
        f"{config.COLUMN_TYPE_ICONS.get(t, '📄')} **{len(cols)}** {t.lower()}"
        for t, cols in [
            (config.NUMERICAL_TYPE, numeric_cols),
            (config.CATEGORICAL_TYPE, categorical_cols),
            (config.BOOLEAN_TYPE, boolean_cols),
            (config.DATETIME_TYPE, datetime_cols),
            (config.TEXT_TYPE, text_cols),
        ]
        if cols
    )
    if type_summary:
        insights.append(
            {
                "icon": "🧬",
                "category": "Data Types",
                "message": f"Automatic type detection found: {type_summary}.",
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 3. Constant Columns
    # ------------------------------------------------------------------
    constant_cols = _find_constant_columns(df)
    if constant_cols:
        insights.append(
            {
                "icon": "📌",
                "category": "Data Quality",
                "message": (
                    f"**{', '.join(constant_cols[:5])}** "
                    f"{'are' if len(constant_cols) > 1 else 'is'} "
                    f"(almost) constant and carry no predictive information.  "
                    f"Consider dropping."
                ),
                "severity": "warning",
            }
        )

    # ------------------------------------------------------------------
    # 4. High-Cardinality Columns
    # ------------------------------------------------------------------
    high_card_cols = _find_high_cardinality_columns(df, types)
    if high_card_cols:
        insights.append(
            {
                "icon": "🎯",
                "category": "Data Quality",
                "message": (
                    f"**{', '.join(high_card_cols[:5])}** "
                    f"{'have' if len(high_card_cols) > 1 else 'has'} very high cardinality "
                    f"(many unique values).  Consider grouping or excluding "
                    f"from modeling."
                ),
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 5. Skewness
    # ------------------------------------------------------------------
    high_skew = _find_highly_skewed(df, numeric_cols)
    if high_skew:
        skew_msgs = ", ".join(f"**{col}** ({skew:+.2f})" for col, skew in high_skew[:5])
        insights.append(
            {
                "icon": "📈",
                "category": "Distribution",
                "message": (
                    f"Highly skewed features detected: {skew_msgs}.  "
                    f"Consider log/target transformations."
                ),
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 6. Outliers
    # ------------------------------------------------------------------
    outlier_cols = _find_outliers(df, numeric_cols)
    if outlier_cols:
        outlier_msgs = ", ".join(
            f"**{col}** ({count:,} outliers)" for col, count in outlier_cols[:5]
        )
        insights.append(
            {
                "icon": "🔍",
                "category": "Outliers",
                "message": (
                    f"Outliers detected (IQR method) in: {outlier_msgs}.  "
                    f"Review or winsorize these features."
                ),
                "severity": "warning",
            }
        )

    # ------------------------------------------------------------------
    # 7. Correlations
    # ------------------------------------------------------------------
    corr_matrix = utils.get_correlation_matrix(df)
    if not corr_matrix.empty:
        strong_pos, strong_neg = _get_strong_correlations(corr_matrix)
        if strong_pos:
            pairs = ", ".join(
                f"**{a}** & **{b}** ({r:.2f})" for a, b, r in strong_pos[:5]
            )
            insights.append(
                {
                    "icon": "🔺",
                    "category": "Correlations",
                    "message": (
                        f"Strong positive correlations: {pairs}.  "
                        f"These features move together."
                    ),
                    "severity": "info",
                }
            )
        if strong_neg:
            pairs = ", ".join(
                f"**{a}** & **{b}** ({r:.2f})" for a, b, r in strong_neg[:5]
            )
            insights.append(
                {
                    "icon": "🔻",
                    "category": "Correlations",
                    "message": (
                        f"Strong negative correlations: {pairs}.  "
                        f"As one increases, the other decreases."
                    ),
                    "severity": "info",
                }
            )

        # No strong correlations found
        if not strong_pos and not strong_neg and len(corr_matrix.columns) >= 2:
            insights.append(
                {
                    "icon": "🔗",
                    "category": "Correlations",
                    "message": (
                        "No strong linear correlations (|r| ≥ 0.7) found.  "
                        "Features appear largely independent."
                    ),
                    "severity": "success",
                }
            )

    # ------------------------------------------------------------------
    # 8. Class Imbalance
    # ------------------------------------------------------------------
    imbalance_cols = _find_class_imbalance(df, categorical_cols + boolean_cols)
    if imbalance_cols:
        msgs = ", ".join(f"**{col}** (majority {pct:.0f}%)" for col, pct in imbalance_cols[:5])
        insights.append(
            {
                "icon": "⚖️",
                "category": "Class Balance",
                "message": (
                    f"Class imbalance detected in: {msgs}.  "
                    f"Consider resampling for classification tasks."
                ),
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 9. Most Common Categories
    # ------------------------------------------------------------------
    common_cats = _get_most_common_categories(df, categorical_cols + boolean_cols)
    if common_cats:
        msgs = ", ".join(
            f"**{col}** → '{val}' ({pct:.0f}%)"
            for col, val, pct in common_cats[:5]
        )
        insights.append(
            {
                "icon": "♨️",
                "category": "Frequencies",
                "message": f"Most common categories: {msgs}.",
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 10. Largest Numerical Ranges
    # ------------------------------------------------------------------
    ranges = _get_largest_ranges(df, numeric_cols)
    if ranges:
        msgs = ", ".join(f"**{col}** (range {rng:,.0f})" for col, rng in ranges[:5])
        insights.append(
            {
                "icon": "📏",
                "category": "Ranges",
                "message": f"Largest value ranges: {msgs}.",
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 11. Missing-Value Recommendations
    # ------------------------------------------------------------------
    missing_recs = _missing_value_recommendations(df, types)
    if missing_recs:
        msgs = "; ".join(missing_recs[:5])
        insights.append(
            {
                "icon": "🛠️",
                "category": "Recommendations",
                "message": f"Missing-value recommendations: {msgs}.",
                "severity": "info",
            }
        )

    # ------------------------------------------------------------------
    # 12. Data Quality Issues — Mixed Types
    # ------------------------------------------------------------------
    mixed_type_cols = _find_mixed_type_columns(df, types)
    if mixed_type_cols:
        insights.append(
            {
                "icon": "🧩",
                "category": "Data Quality",
                "message": (
                    f"**{', '.join(mixed_type_cols[:5])}** "
                    f"appear to contain mixed types (numbers with text).  "
                    f"Consider cleaning these columns."
                ),
                "severity": "warning",
            }
        )

    # ------------------------------------------------------------------
    # 13. Datetime range / span
    # ------------------------------------------------------------------
    if datetime_cols:
        dt_ranges = _get_datetime_ranges(df, datetime_cols)
        if dt_ranges:
            msgs = ", ".join(
                f"**{col}** spans {start} → {end}"
                for col, start, end in dt_ranges[:3]
            )
            insights.append(
                {
                    "icon": "📅",
                    "category": "Time Series",
                    "message": f"Temporal coverage: {msgs}.",
                    "severity": "info",
                }
            )

    # Sort: critical > warning > info > success (stable within groups)
    severity_order = {"critical": 0, "warning": 1, "info": 2, "success": 3}
    insights.sort(key=lambda i: severity_order.get(i["severity"], 4))

    return insights[:max_insights]


# ----------------------------------------------------------------------
# Individual Insight Helpers
# ----------------------------------------------------------------------

def _find_constant_columns(df: pd.DataFrame) -> List[str]:
    """Return columns with almost no variation."""
    result: List[str] = []
    for col in df.columns:
        unique_count = df[col].nunique(dropna=True)
        if unique_count <= 1:
            result.append(col)
            continue
        if len(df) > 0:
            ratio = unique_count / len(df)
            if ratio < config.CONSTANT_COLUMN_THRESHOLD:
                result.append(col)
    return result


def _find_high_cardinality_columns(
    df: pd.DataFrame,
    types: Dict[str, List[str]],
) -> List[str]:
    """Return categorical columns that are suspiciously high-cardinality."""
    result: List[str] = []
    for col in types.get(config.CATEGORICAL_TYPE, []):
        unique_count = df[col].nunique(dropna=True)
        ratio = unique_count / len(df) if len(df) else 0
        if ratio > 0.5 and unique_count > 100:
            result.append(col)
    return result


def _find_highly_skewed(
    df: pd.DataFrame,
    numeric_cols: List[str],
) -> List[Tuple[str, float]]:
    """Return numeric columns with |skewness| above the threshold."""
    result: List[Tuple[str, float]] = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 10:
            continue
        try:
            skew = series.skew()
            if abs(skew) > config.SKEWNESS_THRESHOLD:
                result.append((col, skew))
        except Exception:
            continue
    result.sort(key=lambda x: abs(x[1]), reverse=True)
    return result


def _find_outliers(
    df: pd.DataFrame,
    numeric_cols: List[str],
) -> List[Tuple[str, int]]:
    """
    Count outliers per numeric column using the IQR method.

    Returns a list of ``(column, outlier_count)`` sorted descending.
    """
    result: List[Tuple[str, int]] = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 10:
            continue
        try:
            q1 = series.quantile(0.25)
            q3 = series.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0 or pd.isna(iqr):
                continue
            lower = q1 - config.IQR_MULTIPLIER * iqr
            upper = q3 + config.IQR_MULTIPLIER * iqr
            count = int(((series < lower) | (series > upper)).sum())
            if count > 0:
                result.append((col, count))
        except Exception:
            continue
    result.sort(key=lambda x: x[1], reverse=True)
    return result


def _get_strong_correlations(
    corr: pd.DataFrame,
) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str, float]]]:
    """Return (positive_pairs, negative_pairs) with |r| >= threshold."""
    upper = corr.where(
        np.triu(np.ones(corr.shape), k=1).astype(bool)
    )
    strong_pos: List[Tuple[str, str, float]] = []
    strong_neg: List[Tuple[str, str, float]] = []

    for col in upper.columns:
        series = upper[col].dropna()
        for idx, val in series.items():
            if pd.isna(val):
                continue
            if val >= config.STRONG_CORRELATION_THRESHOLD:
                strong_pos.append((idx, col, float(val)))
            elif val <= -config.STRONG_CORRELATION_THRESHOLD:
                strong_neg.append((idx, col, float(val)))

    strong_pos.sort(key=lambda x: abs(x[2]), reverse=True)
    strong_neg.sort(key=lambda x: abs(x[2]), reverse=True)
    return strong_pos, strong_neg


def _find_class_imbalance(
    df: pd.DataFrame,
    categorical_cols: List[str],
    imbalance_ratio: float = 0.8,
) -> List[Tuple[str, float]]:
    """
    Detect categorical columns where one class dominates.

    Returns ``(column, majority_percentage)`` sorted by dominance.
    """
    result: List[Tuple[str, float]] = []
    for col in categorical_cols:
        series = df[col].dropna()
        if len(series) < 20:
            continue
        unique_count = series.nunique()
        if unique_count < 2:
            continue
        top_pct = series.value_counts(normalize=True).iloc[0] * 100
        if top_pct >= imbalance_ratio * 100:
            result.append((col, top_pct))
    result.sort(key=lambda x: x[1], reverse=True)
    return result


def _get_most_common_categories(
    df: pd.DataFrame,
    categorical_cols: List[str],
    min_support_pct: float = 30.0,
) -> List[Tuple[str, str, float]]:
    """Return the most dominant category per categorical column."""
    result: List[Tuple[str, str, float]] = []
    for col in categorical_cols:
        series = df[col].dropna()
        if series.empty:
            continue
        counts = series.value_counts(normalize=True)
        top_label = counts.index[0]
        top_pct = counts.iloc[0] * 100
        if top_pct >= min_support_pct:
            result.append((col, str(top_label), top_pct))
    return result


def _get_largest_ranges(
    df: pd.DataFrame,
    numeric_cols: List[str],
) -> List[Tuple[str, float]]:
    """Return numeric columns sorted by (max - min) range."""
    result: List[Tuple[str, float]] = []
    for col in numeric_cols:
        series = df[col].dropna()
        if len(series) < 2:
            continue
        try:
            rng = float(series.max() - series.min())
            if ~np.isinf(rng) and ~np.isnan(rng):
                result.append((col, rng))
        except Exception:
            continue
    result.sort(key=lambda x: x[1], reverse=True)
    return result


def _missing_value_recommendations(
    df: pd.DataFrame,
    types: Dict[str, List[str]],
) -> List[str]:
    """Generate column-specific missing-value recommendations."""
    recommendations: List[str] = []

    for col in df.columns:
        miss_pct = df[col].isna().mean() * 100
        if miss_pct == 0:
            continue

        col_type = None
        for t, cols in types.items():
            if col in cols:
                col_type = t
                break

        if miss_pct > 50:
            recommendations.append(
                f"**{col}** ({miss_pct:.0f}% missing) → consider dropping"
            )
        elif col_type == config.NUMERICAL_TYPE:
            recommendations.append(
                f"**{col}** ({miss_pct:.0f}% missing) → fill with mean/median"
            )
        elif col_type == config.CATEGORICAL_TYPE:
            recommendations.append(
                f"**{col}** ({miss_pct:.0f}% missing) → fill with mode or 'Unknown'"
            )
        elif col_type == config.DATETIME_TYPE:
            recommendations.append(
                f"**{col}** ({miss_pct:.0f}% missing) → investigate before imputing"
            )

    return recommendations


def _find_mixed_type_columns(
    df: pd.DataFrame,
    types: Dict[str, List[str]],
) -> List[str]:
    """
    Heuristic: within columns detected as Text, check whether a large
    fraction of values can be coerced to numbers — a sign of mixed
    dtypes.
    """
    result: List[str] = []
    for col in types.get(config.TEXT_TYPE, []):
        series = df[col].dropna()
        if series.empty:
            continue
        sample = series.astype(str).head(100)
        if sample.empty:
            continue
        numeric_pct = pd.to_numeric(sample, errors="coerce").notna().mean()
        if 0.3 < numeric_pct < 0.9:
            result.append(col)
    return result


def _get_datetime_ranges(
    df: pd.DataFrame,
    datetime_cols: List[str],
) -> List[Tuple[str, str, str]]:
    """Return min → max strings for datetime columns."""
    result: List[Tuple[str, str, str]] = []
    for col in datetime_cols:
        try:
            series = pd.to_datetime(df[col], errors="coerce").dropna()
            if series.empty:
                continue
            result.append(
                (
                    col,
                    series.min().strftime(config.DATETIME_FORMAT),
                    series.max().strftime(config.DATETIME_FORMAT),
                )
            )
        except Exception:
            continue
    return result