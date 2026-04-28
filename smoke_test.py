"""Lightweight smoke tests for the Employee Promotion EDA Storybook app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from app import CONFIG, validate_selected_feature
from app_config import REPORTS_DIR
from charts import (
    build_categorical_count_chart,
    build_numeric_histogram,
    save_chart_figure,
)
from data_loader import REQUIRED_COLUMNS, load_dataset
from eda_summary import build_dataset_summary_bundle
from insights import export_insights_markdown, generate_dataset_insights


@dataclass(frozen=True)
class SmokeTestResult:
    """Represents the result of one smoke test."""

    name: str
    passed: bool
    details: str


def run_test(name: str, test_fn: Callable[[], str]) -> SmokeTestResult:
    """Execute a smoke test and capture its result."""
    try:
        details = test_fn()
    except Exception as exc:  # pragma: no cover - smoke tests are runtime checks
        return SmokeTestResult(name=name, passed=False, details=str(exc))
    return SmokeTestResult(name=name, passed=True, details=details)


def test_dataset_loading() -> str:
    """Test dataset loading and schema validation."""
    df = load_dataset()
    if df.shape != (54808, 13):
        raise AssertionError(f"Unexpected dataset shape: {df.shape}")
    missing_required = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_required:
        raise AssertionError(f"Missing required columns: {missing_required}")
    return "Dataset loaded successfully with expected shape and columns."


def test_summary_calculations() -> str:
    """Test core summary calculations."""
    df = load_dataset()
    summary_bundle = build_dataset_summary_bundle(df)
    overview = summary_bundle["overview"]
    if overview.row_count != 54808 or overview.column_count != 13:
        raise AssertionError("Dataset overview values are incorrect.")
    target_distribution = summary_bundle["target_distribution"]
    if target_distribution.counts.get(1) != 4668:
        raise AssertionError("Promoted target count is incorrect.")
    return "Summary bundle produced expected overview and target metrics."


def test_categorical_chart() -> str:
    """Test one categorical chart build."""
    df = load_dataset()
    fig = build_categorical_count_chart(df, "department")
    if not hasattr(fig, "savefig"):
        raise AssertionError("Categorical chart did not return a Matplotlib figure.")
    return "Categorical chart rendered successfully for `department`."


def test_numeric_chart() -> str:
    """Test one numeric chart build."""
    df = load_dataset()
    fig = build_numeric_histogram(df, "avg_training_score")
    if not hasattr(fig, "savefig"):
        raise AssertionError("Numeric chart did not return a Matplotlib figure.")
    return "Numeric histogram rendered successfully for `avg_training_score`."


def test_insight_function() -> str:
    """Test one insight generator."""
    df = load_dataset()
    insights = generate_dataset_insights(df)
    if not insights:
        raise AssertionError("No dataset insights were generated.")
    if not any("imbalanced" in insight.lower() for insight in insights):
        raise AssertionError("Expected imbalance insight was not generated.")
    return "Dataset insight generation returned meaningful text."


def test_section_configuration() -> str:
    """Test section and feature configuration used by the Streamlit app."""
    if len(CONFIG.sections) != 6:
        raise AssertionError(f"Unexpected section count: {len(CONFIG.sections)}")
    validate_selected_feature("department", CONFIG.categorical_columns, "categorical feature")
    validate_selected_feature("age", CONFIG.numeric_columns, "numeric feature")
    return "Section configuration and feature validation behave as expected."


def test_chart_export() -> str:
    """Test chart export to the output folder."""
    df = load_dataset()
    fig = build_categorical_count_chart(df, "department")
    output_path = save_chart_figure(fig, "smoke_test_department_count_chart")
    if not output_path.exists():
        raise AssertionError(f"Chart export failed: {output_path}")
    return f"Chart export succeeded: {output_path.name}"


def test_insight_export() -> str:
    """Test markdown insight export to the output folder."""
    df = load_dataset()
    insights = generate_dataset_insights(df)
    output_path = export_insights_markdown(insights, report_name="smoke_test_insights")
    if not output_path.exists():
        raise AssertionError(f"Insight export failed: {output_path}")
    return f"Insight export succeeded: {output_path.name}"


def write_report(results: list[SmokeTestResult]) -> Path:
    """Write the smoke test report to the reports output folder."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "smoke_test_report.md"

    passed_count = sum(result.passed for result in results)
    failed_count = len(results) - passed_count

    lines = [
        "# Smoke Test Report",
        "",
        f"- Passed: {passed_count}",
        f"- Failed: {failed_count}",
        "",
        "## Results",
        "",
    ]

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        lines.append(f"- `{status}` {result.name}: {result.details}")

    lines.extend(
        [
            "",
            "## Note",
            "",
            "- Streamlit browser-level section switching could not be fully exercised here because opening a local server is sandbox-restricted in this environment.",
            "- The configuration and section-routing prerequisites were still checked programmatically.",
            "",
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    """Run the smoke test suite in the recommended Step 13 order."""
    tests: list[tuple[str, Callable[[], str]]] = [
        ("Dataset Loading", test_dataset_loading),
        ("Summary Calculations", test_summary_calculations),
        ("Categorical Chart", test_categorical_chart),
        ("Numeric Chart", test_numeric_chart),
        ("Insight Function", test_insight_function),
        ("Section Configuration", test_section_configuration),
        ("Chart Export", test_chart_export),
        ("Insight Export", test_insight_export),
    ]

    results = [run_test(name, test_fn) for name, test_fn in tests]
    report_path = write_report(results)

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {result.name}: {result.details}")
    print(f"\nReport written to: {report_path}")

    if any(not result.passed for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
