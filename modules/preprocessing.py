"""
EDA Promo - Preprocessing Module
================================

Data-cleaning and feature-transformation pipeline.  All operations
are functional: they take a DataFrame and return a new DataFrame,
which makes it safe to preview changes before applying them.

Operations supported:

- Remove duplicate rows
- Drop rows with missing values
- Fill missing values (mean / median / mode / constant)
- Drop columns
- Rename columns
- Convert column data types
- Label encoding
- One-hot encoding
- Min-Max / Standard / Robust scaling
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

from modules import config


# ----------------------------------------------------------------------
# Row-Level Operations
# ----------------------------------------------------------------------

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with fully-duplicated rows removed."""
    return df.drop_duplicates().reset_index(drop=True)


def drop_missing_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with rows containing any NaN removed."""
    return df.dropna().reset_index(drop=True)


def drop_missing_rows_subset(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Drop rows that are missing values in any of the given columns."""
    return df.dropna(subset=columns).reset_index(drop=True)


# ----------------------------------------------------------------------
# Missing Value Imputation
# ----------------------------------------------------------------------

def fill_missing(
    df: pd.DataFrame,
    columns: List[str],
    strategy: str,
    constant_value: Optional[str] = None,
) -> pd.DataFrame:
    """
    Fill missing values in the specified columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns : List[str]
        Columns to impute.
    strategy : str
        One of ``"mean"``, ``"median"``, ``"mode"``, ``"constant"``.
    constant_value : str, optional
        Value used when ``strategy="constant"``.

    Returns
    -------
    pd.DataFrame
        Imputed copy of the input.
    """
    result = df.copy()

    for col in columns:
        if col not in result.columns or result[col].isna().sum() == 0:
            continue

        series = result[col]
        numeric = pd.api.types.is_numeric_dtype(series)

        if strategy == "mean" and numeric:
            fill_value = series.mean()
        elif strategy == "median" and numeric:
            fill_value = series.median()
        elif strategy == "mode":
            mode_values = series.mode(dropna=True)
            fill_value = mode_values.iloc[0] if not mode_values.empty else None
        elif strategy == "constant":
            fill_value = constant_value
        else:
            # Fallback: forward-fill for non-numeric, mean for numeric
            if numeric:
                fill_value = series.mean()
            else:
                fill_value = series.mode(dropna=True).iloc[0] if not series.mode(dropna=True).empty else "Unknown"

        if fill_value is None:
            continue

        result[col] = series.fillna(fill_value)

    return result


# ----------------------------------------------------------------------
# Column-Level Operations
# ----------------------------------------------------------------------

def drop_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """Return a copy of ``df`` with the specified columns removed."""
    columns_to_drop = [c for c in columns if c in df.columns]
    if not columns_to_drop:
        return df.copy()
    return df.drop(columns=columns_to_drop).reset_index(drop=True)


def rename_columns(
    df: pd.DataFrame,
    rename_map: Dict[str, str],
) -> pd.DataFrame:
    """Return a copy of ``df`` with columns renamed per ``rename_map``."""
    # Only keep mapping entries where both old and new names are valid
    clean_map: Dict[str, str] = {}
    for old_name, new_name in rename_map.items():
        if old_name in df.columns and new_name and str(new_name).strip():
            clean_map[old_name] = str(new_name).strip()

    if not clean_map:
        return df.copy()

    return df.rename(columns=clean_map)


def convert_column_type(
    df: pd.DataFrame,
    column: str,
    target_type: str,
) -> pd.DataFrame:
    """
    Convert a single column to the requested pandas type.

    Supported target types: ``int``, ``float``, ``str``, ``bool``,
    ``datetime``, ``category``.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    column : str
        Column to convert.
    target_type : str
        Target type name.

    Returns
    -------
    pd.DataFrame
        Copy with the column converted.

    Raises
    ------
    ValueError
        If the conversion fails for the whole column.
    """
    result = df.copy()
    if column not in result.columns:
        return result

    target = target_type.lower()

    try:
        if target in ("int", "integer", "int64"):
            # Coerce invalid values to NaN first, then convert
            as_numeric = pd.to_numeric(result[column], errors="coerce")
            result[column] = as_numeric.astype("Int64")
        elif target in ("float", "float64", "double"):
            result[column] = pd.to_numeric(result[column], errors="coerce")
        elif target in ("str", "string"):
            result[column] = result[column].astype(str)
        elif target in ("bool", "boolean"):
            mapping = {"true": True, "false": False, "yes": True, "no": False,
                       "y": True, "n": False, "1": True, "0": False}
            converted = result[column].astype(str).str.strip().str.lower().map(mapping)
            if converted.isna().any() and result[column].notna().any():
                # Fall back to pandas bool coercion
                result[column] = result[column].astype(bool)
            else:
                result[column] = converted
        elif target in ("datetime", "date", "timestamp"):
            result[column] = pd.to_datetime(result[column], errors="coerce")
        elif target in ("category", "categorical"):
            result[column] = result[column].astype("category")
        else:
            raise ValueError(f"Unsupported target type: {target_type}")
    except Exception as exc:
        raise ValueError(f"Could not convert column '{column}' to '{target_type}': {exc}") from exc

    return result


# ----------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------

def label_encode(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Apply scikit-learn LabelEncoder to each specified column.

    Unseen categories become ``-1``; NaN stays NaN.
    """
    result = df.copy()
    for col in columns:
        if col not in result.columns:
            continue
        non_null = result[col].dropna()
        if non_null.empty:
            continue

        le = LabelEncoder()
        le.fit(non_null.astype(str))

        mapping = dict(zip(le.classes_, le.transform(le.classes_)))
        result[col] = result[col].apply(
            lambda x: mapping.get(str(x), -1) if pd.notna(x) else np.nan
        )
    return result


def one_hot_encode(
    df: pd.DataFrame,
    columns: List[str],
    drop_first: bool = True,
) -> pd.DataFrame:
    """
    Apply one-hot encoding to the specified columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns : List[str]
        Columns to encode.
    drop_first : bool, optional
        If True, drop the first category per column (avoids
        dummy-variable trap).

    Returns
    -------
    pd.DataFrame
        New dataframe with the original columns replaced by their
        dummy variables.
    """
    columns_to_encode = [c for c in columns if c in df.columns]
    if not columns_to_encode:
        return df.copy()

    dummies = pd.get_dummies(
        df[columns_to_encode],
        prefix=columns_to_encode,
        drop_first=drop_first,
        dummy_na=False,
    )
    dummies = dummies.astype(int)

    result = df.drop(columns=columns_to_encode)
    result = pd.concat([result, dummies], axis=1)
    return result


# ----------------------------------------------------------------------
# Scaling
# ----------------------------------------------------------------------

def scale_columns(
    df: pd.DataFrame,
    columns: List[str],
    method: str,
) -> pd.DataFrame:
    """
    Scale the specified numeric columns using one of the supported
    methods.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    columns : List[str]
        Numeric columns to scale.
    method : str
        One of ``"minmax"``, ``"standard"``, ``"robust"``.

    Returns
    -------
    pd.DataFrame
        New dataframe with scaled columns (originals replaced).
    """
    result = df.copy()
    columns_to_scale = []

    for col in columns:
        if col in result.columns and pd.api.types.is_numeric_dtype(result[col]):
            columns_to_scale.append(col)

    if not columns_to_scale:
        return result

    scaler: Union[MinMaxScaler, StandardScaler, RobustScaler]
    method_key = method.lower()

    if method_key in ("minmax", "min-max", "min_max"):
        scaler = MinMaxScaler()
    elif method_key in ("standard", "std", "zscore", "z-score"):
        scaler = StandardScaler()
    elif method_key in ("robust",):
        scaler = RobustScaler()
    else:
        raise ValueError(f"Unsupported scaling method: {method}")

    scaled = scaler.fit_transform(result[columns_to_scale])
    result[columns_to_scale] = scaled
    return result


# ----------------------------------------------------------------------
# High-Level Pipeline
# ----------------------------------------------------------------------

def apply_cleaning_pipeline(
    df: pd.DataFrame,
    remove_duplicates_flag: bool = False,
    drop_na_flag: bool = False,
    fill_config: Optional[Dict[str, List[str]]] = None,
    columns_to_drop: Optional[List[str]] = None,
    rename_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Convenience wrapper that applies several cleaning operations in a
    fixed, safe order:

    1. Drop columns
    2. Rename columns
    3. Remove duplicates
    4. Drop missing rows
    5. Fill missing values

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    remove_duplicates_flag : bool
        Whether to drop duplicate rows.
    drop_na_flag : bool
        Whether to drop any row containing NaN.
    fill_config : dict, optional
        Mapping ``{"strategy": ["col1", "col2"], ...}`` of
        fill-strategy -> columns.
    columns_to_drop : list, optional
        Columns to remove.
    rename_map : dict, optional
        Old-name -> new-name mapping.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    result = df.copy()

    if columns_to_drop:
        result = drop_columns(result, columns_to_drop)

    if rename_map:
        result = rename_columns(result, rename_map)

    if remove_duplicates_flag:
        result = remove_duplicates(result)

    if drop_na_flag:
        result = drop_missing_rows(result)

    if fill_config:
        for strategy, columns in fill_config.items():
            if columns:
                result = fill_missing(result, columns, strategy)

    return result