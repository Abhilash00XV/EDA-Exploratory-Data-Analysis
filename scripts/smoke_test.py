"""
EDA Promo — Smoke Test
======================

Runs a comprehensive functional test of every module against the
sample dataset.  Verifies imports, type detection, statistics,
cleaning operations, chart generation, insights, and report building.

Run::

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on the path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# On Windows the console defaults to cp1252 which cannot encode some
# Unicode characters (e.g. arrows, check marks). Reconfigure stdout.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd

errors: list[str] = []


def check(name: str, func) -> None:
    """Run ``func`` and record any failure."""
    try:
        result = func()
        print(f"[OK] {name} → {result}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{name}: {type(exc).__name__}: {exc}")
        print(f"[FAIL] {name} → {exc}")


def main() -> None:
    """Run all smoke tests."""
    # 1. Imports
    def test_imports() -> str:
        from modules import (  # noqa: F401
            config,
            data_loader,
            insights,
            preprocessing,
            report_generator,
            utils,
            visualization,
        )
        return "all modules import"

    check("Imports", test_imports)

    from modules import insights, preprocessing, report_generator, utils, visualization

    # 2. Load sample data
    sample_path = ROOT / "sample_data" / "sample_sales_data.csv"
    df = pd.read_csv(sample_path)

    def test_load() -> str:
        return f"shape={df.shape}"

    check("Sample data", test_load)

    # 3. Type detection
    def test_types() -> str:
        types = utils.detect_column_types(df)
        return ", ".join(f"{k}={len(v)}" for k, v in types.items())

    check("Type detection", test_types)

    # 4. Statistics
    def test_stats() -> str:
        stats = utils.get_basic_statistics(df)
        return f"stats shape={stats.shape}"

    check("Statistics", test_stats)

    # 5. Correlation
    def test_corr() -> str:
        corr = utils.get_correlation_matrix(df)
        return f"corr shape={corr.shape}"

    check("Correlation", test_corr)

    # 6. Insights
    def test_insights() -> str:
        ins = insights.generate_insights(df)
        return f"{len(ins)} insights"

    check("Insights", test_insights)

    # 7. Cleaning
    def test_cleaning() -> str:
        cleaned = preprocessing.remove_duplicates(df)
        cleaned = preprocessing.fill_missing(cleaned, ["age", "rating"], "median")
        cleaned = preprocessing.label_encode(cleaned, ["gender", "country"])
        cleaned = preprocessing.scale_columns(cleaned, ["age", "revenue"], "standard")
        return f"cleaned shape={cleaned.shape}"

    check("Cleaning pipeline", test_cleaning)

    # 8. Visualizations
    def test_hist() -> str:
        fig = visualization.histogram_chart(df, "revenue")
        return f"{len(fig.data)} traces"

    check("Histogram", test_hist)

    def test_kde() -> str:
        fig = visualization.kde_chart(df, "revenue")
        return f"{len(fig.data)} traces"

    check("KDE", test_kde)

    def test_corr_heatmap() -> str:
        fig = visualization.correlation_heatmap(df)
        return f"{len(fig.data)} traces"

    check("Correlation heatmap", test_corr_heatmap)

    def test_pie() -> str:
        fig = visualization.pie_chart(df, "category")
        return f"{len(fig.data)} traces"

    check("Pie chart", test_pie)

    def test_count() -> str:
        fig = visualization.count_plot(df, "country")
        return f"{len(fig.data)} traces"

    check("Count plot", test_count)

    def test_scatter() -> str:
        fig = visualization.scatter_plot(df, "age", "revenue")
        return f"{len(fig.data)} traces"

    check("Scatter plot", test_scatter)

    def test_bubble() -> str:
        fig = visualization.bubble_chart(df, "age", "revenue", "quantity")
        return f"{len(fig.data)} traces"

    check("Bubble chart", test_bubble)

    def test_line() -> str:
        fig = visualization.line_chart(df, "timestamp", "revenue")
        return f"{len(fig.data)} traces"

    check("Line chart", test_line)

    def test_box() -> str:
        fig = visualization.box_plot(df, "revenue", x_col="category")
        return f"{len(fig.data)} traces"

    check("Box plot", test_box)

    def test_violin() -> str:
        fig = visualization.violin_plot(df, "revenue", x_col="category")
        return f"{len(fig.data)} traces"

    check("Violin plot", test_violin)

    def test_strip() -> str:
        fig = visualization.strip_plot(df, "revenue")
        return f"{len(fig.data)} traces"

    check("Strip plot", test_strip)

    def test_pair() -> str:
        fig = visualization.pair_plot(df)
        return f"{len(fig.data)} traces"

    check("Pair plot", test_pair)

    def test_dist_matrix() -> str:
        fig = visualization.distribution_matrix(df)
        return f"{len(fig.data)} traces"

    check("Distribution matrix", test_dist_matrix)

    def test_missing_heatmap() -> str:
        fig = visualization.missing_value_heatmap(df)
        return f"{len(fig.data)} traces"

    check("Missing heatmap", test_missing_heatmap)

    def test_cat_freq() -> str:
        fig = visualization.category_frequency_chart(df)
        return f"{len(fig.data)} traces"

    check("Category frequency", test_cat_freq)

    # 9. Custom chart builder
    def test_custom() -> str:
        fig = visualization.build_custom_chart(
            df, "Bar Chart", "category", y_col="revenue", aggregation="mean"
        )
        return f"{len(fig.data)} traces"

    check("Custom chart builder", test_custom)

    # 10. Report generator
    def test_report() -> str:
        ins = insights.generate_insights(df)
        html = report_generator.generate_html_report(df, ins)
        return f"{len(html):,} chars"

    check("HTML report", test_report)

    # 11. Excel export
    def test_excel() -> str:
        buf = utils.dataframe_to_excel_bytes(df)
        return f"{len(buf):,} bytes"

    check("Excel export", test_excel)

    print()
    if errors:
        print(f"FAILED: {len(errors)} test(s) failed")
        for err in errors:
            print(f"  - {err}")
        sys.exit(1)
    else:
        print("ALL SMOKE TESTS PASSED ✅")


if __name__ == "__main__":
    main()