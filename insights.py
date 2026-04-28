"""Architecture definitions for rule-based insight generation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app_config import REPORTS_DIR
from eda_summary import (
    build_categorical_summary,
    build_dataset_overview,
    build_missing_value_summary,
    build_numeric_summary,
    build_promotion_rate_by_category,
    build_target_distribution,
)


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Ensure insight functions receive a non-empty DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if df.empty:
        raise ValueError("The dataset is empty and cannot be summarized.")


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Ensure the requested column exists in the dataset."""
    if column not in df.columns:
        raise ValueError(f"The column '{column}' does not exist in the dataset.")


def _format_value(value: object) -> str:
    """Format values so they read naturally inside text insights."""
    if pd.isna(value):
        return "Missing"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def ensure_reports_output_dir(path: Path = REPORTS_DIR) -> Path:
    """Create the report output directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def generate_dataset_insights(df: pd.DataFrame) -> list[str]:
    """Generate high-level insights for the full dataset."""
    _validate_dataframe(df)

    overview = build_dataset_overview(df)
    missing = build_missing_value_summary(df)
    target = build_target_distribution(df)

    insights: list[str] = [
        "The dataset contains "
        f"{overview.row_count:,} rows and {overview.column_count} columns, "
        "which is large enough for meaningful beginner EDA work.",
        "The target is imbalanced: "
        f"{target.percentages.get(1, 0.0):.2f}% of employees are promoted and "
        f"{target.percentages.get(0, 0.0):.2f}% are not promoted.",
    ]

    most_missing_column = max(missing.counts, key=missing.counts.get)
    most_missing_count = missing.counts[most_missing_column]
    most_missing_pct = missing.percentages[most_missing_column]
    if most_missing_count > 0:
        insights.append(
            f"The column `{most_missing_column}` needs attention because it has "
            f"{most_missing_count:,} missing values ({most_missing_pct:.2f}%)."
        )

    if overview.duplicate_rows == 0:
        insights.append("The dataset does not contain duplicate rows, which simplifies cleaning.")
    else:
        insights.append(
            f"The dataset contains {overview.duplicate_rows:,} duplicate rows that should be reviewed."
        )

    awards_rates = build_promotion_rate_by_category(df, "awards_won")
    if not awards_rates.empty:
        awards_row = awards_rates[
            awards_rates["awards_won"].astype(str).isin(["1", "1.0"])
        ]
        if not awards_row.empty:
            awards_rate = float(awards_row.iloc[0]["promotion_rate"])
            insights.append(
                "Employees who won awards stand out strongly: "
                f"`awards_won = 1` has a promotion rate of {awards_rate:.2f}%."
            )

    return insights


def generate_categorical_insights(df: pd.DataFrame, column: str) -> list[str]:
    """Generate insights for a categorical feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    category_summary = build_categorical_summary(df, column)
    promotion_summary = build_promotion_rate_by_category(df, column)

    insights: list[str] = []

    if not category_summary.empty:
        most_common = category_summary.iloc[0]
        insights.append(
            f"The most common `{column}` value is `{_format_value(most_common[column])}`, "
            f"with {int(most_common['count']):,} employees "
            f"({float(most_common['percentage']):.2f}%)."
        )

    if not promotion_summary.empty:
        highest = promotion_summary.iloc[0]
        lowest = promotion_summary.iloc[-1]
        insights.append(
            f"The highest promotion rate in `{column}` is for "
            f"`{_format_value(highest[column])}` at {float(highest['promotion_rate']):.2f}%."
        )
        insights.append(
            f"The lowest promotion rate in `{column}` is for "
            f"`{_format_value(lowest[column])}` at {float(lowest['promotion_rate']):.2f}%."
        )

        gap = float(highest["promotion_rate"]) - float(lowest["promotion_rate"])
        if gap >= 10:
            insights.append(
                f"The promotion gap across `{column}` categories is large at {gap:.2f} percentage points."
            )
        elif gap >= 5:
            insights.append(
                f"There is a noticeable difference across `{column}` categories, with a gap of {gap:.2f} percentage points."
            )

    return insights


def generate_numeric_insights(df: pd.DataFrame, column: str) -> list[str]:
    """Generate insights for a numeric feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"The column '{column}' is not numeric.")

    numeric_summary = build_numeric_summary(df)
    summary_row = numeric_summary.loc[numeric_summary["column"] == column]
    if summary_row.empty:
        return []

    summary_row = summary_row.iloc[0]
    promoted = df.loc[df["is_promoted"] == 1, column].dropna()
    not_promoted = df.loc[df["is_promoted"] == 0, column].dropna()

    insights: list[str] = [
        f"`{column}` ranges from {_format_value(summary_row['min'])} to "
        f"{_format_value(summary_row['max'])}, with an overall mean of {_format_value(summary_row['mean'])}.",
    ]

    missing_count = int(summary_row["missing_count"])
    missing_percentage = float(summary_row["missing_percentage"])
    if missing_count > 0:
        insights.append(
            f"`{column}` contains {missing_count:,} missing values ({missing_percentage:.2f}%), so it may need special handling."
        )

    if not promoted.empty and not not_promoted.empty:
        promoted_mean = float(promoted.mean())
        not_promoted_mean = float(not_promoted.mean())
        difference = promoted_mean - not_promoted_mean

        if difference > 0:
            insights.append(
                f"Promoted employees have a higher average `{column}` "
                f"({promoted_mean:.2f}) than non-promoted employees ({not_promoted_mean:.2f})."
            )
        elif difference < 0:
            insights.append(
                f"Promoted employees have a lower average `{column}` "
                f"({promoted_mean:.2f}) than non-promoted employees ({not_promoted_mean:.2f})."
            )
        else:
            insights.append(
                f"Promoted and non-promoted employees have the same average `{column}` ({promoted_mean:.2f})."
            )

        if abs(difference) >= 5:
            insights.append(
                f"The average difference in `{column}` is quite large at {abs(difference):.2f} units."
            )

    return insights


def export_insights_markdown(
    insights: list[str],
    report_name: str = "eda_summary.md",
    output_dir: Path = REPORTS_DIR,
) -> Path:
    """Export insight text to a markdown report."""
    if not insights:
        raise ValueError("Cannot export an empty list of insights.")

    output_path = ensure_reports_output_dir(output_dir)
    safe_name = report_name.strip().replace("\\", "_").replace("/", "_")
    if not safe_name.endswith(".md"):
        safe_name = f"{safe_name}.md"

    final_path = output_path / safe_name
    lines = ["# EDA Insights Summary", ""]
    lines.extend(f"- {insight}" for insight in insights)
    final_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return final_path
