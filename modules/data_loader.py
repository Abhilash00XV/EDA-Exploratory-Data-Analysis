"""
EDA Promo - Data Loader Module
==============================

Handles file upload, parsing, and validation for CSV, XLSX, and XLS
files.  Provides:

- Extension / MIME validation
- Robust CSV parsing with encoding fallbacks
- Excel parsing with sheet selection
- Automatic column-name sanitization
- Lightweight dtype inference (via pandas)
- Cached loading for performance
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st

from modules import config


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=10)
def load_dataframe(
    file_bytes: bytes,
    file_name: str,
    sheet_name: Optional[str] = None,
) -> pd.DataFrame:
    """
    Parse an uploaded file into a pandas DataFrame.

    The result is cached by Streamlit keyed on the file bytes and name,
    so re-runs of the app do not re-parse the file.

    Parameters
    ----------
    file_bytes : bytes
        Raw file content from ``st.file_uploader``.
    file_name : str
        Original file name (used to infer the format).
    sheet_name : str, optional
        For Excel files, the sheet to read.  If ``None`` and the file
        has multiple sheets, the first sheet is used.

    Returns
    -------
    pd.DataFrame
        Parsed and sanitized dataframe.

    Raises
    ------
    ValueError
        If the file type is unsupported or the file is empty.
    """
    ext = _get_extension(file_name)
    _validate_extension(ext)

    if ext == "csv":
        df = _read_csv(file_bytes)
    else:
        df = _read_excel(file_bytes, ext, sheet_name)

    if df is None or df.empty:
        raise ValueError("The uploaded file contains no data rows.")

    df = _sanitize_dataframe(df)
    return df


def get_excel_sheets(file_bytes: bytes, file_name: str) -> List[str]:
    """
    Return the sheet names of an Excel file.

    Parameters
    ----------
    file_bytes : bytes
        Raw Excel file content.
    file_name : str
        Original file name.

    Returns
    -------
    List[str]
        Sheet names.  Empty list for non-Excel files.
    """
    ext = _get_extension(file_name)
    if ext not in ("xlsx", "xls"):
        return []

    try:
        xls = pd.ExcelFile(io.BytesIO(file_bytes))
        return xls.sheet_names
    except Exception:
        return []


def validate_upload(uploaded_file) -> Tuple[bool, str]:
    """
    Validate an uploaded file object before parsing.

    Parameters
    ----------
    uploaded_file : UploadedFile
        The object returned by ``st.file_uploader``.

    Returns
    -------
    Tuple[bool, str]
        ``(is_valid, error_message)``.
    """
    if uploaded_file is None:
        return False, "No file selected."

    file_name = uploaded_file.name
    ext = _get_extension(file_name)

    if ext not in config.ALLOWED_EXTENSIONS:
        return False, (
            f"Unsupported file type '.{ext}'. Please upload a "
            f"CSV, XLSX, or XLS file."
        )

    # Size check (Streamlit enforces its own limit, but we double-check)
    file_bytes = uploaded_file.getvalue()
    if len(file_bytes) == 0:
        return False, "The uploaded file is empty."

    if len(file_bytes) > config.MAX_UPLOAD_SIZE_BYTES:
        return False, (
            f"File is too large ({len(file_bytes) / 1e6:.1f} MB). "
            f"Maximum allowed size is {config.MAX_UPLOAD_SIZE_BYTES / 1e6:.0f} MB."
        )

    return True, ""


# ----------------------------------------------------------------------
# Internal Helpers
# ----------------------------------------------------------------------

def _get_extension(file_name: str) -> str:
    """Return the lowercase file extension without the dot."""
    return Path(file_name).suffix.lower().lstrip(".")


def _validate_extension(ext: str) -> None:
    """Raise ValueError if the extension is not supported."""
    if ext not in config.ALLOWED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '.{ext}'. Supported types: "
            f"{', '.join(config.ALLOWED_EXTENSIONS)}."
        )


def _read_csv(file_bytes: bytes) -> pd.DataFrame:
    """
    Read a CSV file with multiple encoding fallbacks and delimiter
    auto-detection.

    Tries, in order:
      1. UTF-8 with the C engine
      2. UTF-8 with the Python engine (handles multi-char delimiters)
      3. latin-1 / cp1252 fallback
    """
    raw = file_bytes

    # Try UTF-8 first
    try:
        return pd.read_csv(io.BytesIO(raw), encoding="utf-8")
    except UnicodeDecodeError:
        pass

    # Try common Windows encodings
    for encoding in ("cp1252", "latin-1", "utf-16"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=encoding)
        except (UnicodeDecodeError, ValueError):
            continue

    # Final fallback: python engine with sep=None (auto-detect)
    try:
        return pd.read_csv(io.BytesIO(raw), encoding="latin-1", sep=None, engine="python")
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc


def _read_excel(
    file_bytes: bytes,
    ext: str,
    sheet_name: Optional[str],
) -> pd.DataFrame:
    """
    Read an Excel file (XLSX or XLS).

    Parameters
    ----------
    file_bytes : bytes
        Raw Excel content.
    ext : str
        File extension (``xlsx`` or ``xls``).
    sheet_name : str, optional
        Sheet to read; defaults to the first sheet.

    Returns
    -------
    pd.DataFrame
        Parsed dataframe.
    """
    engine = "openpyxl" if ext == "xlsx" else "xlrd"

    try:
        if sheet_name is None:
            return pd.read_excel(io.BytesIO(file_bytes), engine=engine)
        return pd.read_excel(
            io.BytesIO(file_bytes), engine=engine, sheet_name=sheet_name
        )
    except Exception as exc:
        raise ValueError(f"Could not parse Excel file: {exc}") from exc


def _sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean up a freshly-parsed dataframe:

    - Strip whitespace from column names
    - Replace empty column names with ``Unnamed: N``
    - De-duplicate identical column names
    - Drop fully-empty columns
    - Reset the index
    """
    # Normalize column names
    new_columns: List[str] = []
    seen: Dict[str, int] = {}

    for col in df.columns:
        name = str(col).strip()
        if name == "" or name.lower().startswith("unnamed:"):
            name = f"Unnamed: {len(new_columns)}"

        # De-duplicate
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0

        new_columns.append(name)

    df.columns = new_columns

    # Drop columns that are entirely empty
    df = df.dropna(axis=1, how="all")

    # Reset index for a clean 0..N-1 range
    df = df.reset_index(drop=True)

    return df