"""Architecture definitions for dataset summary and EDA reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DatasetOverview:
    """Container for top-level dataset facts used by the app."""

    row_count: int
    column_count: int
    columns: tuple[str, ...]
    duplicate_rows: int


@dataclass(frozen=True)
class TargetDistribution:
    """Container for target-class counts and ratios."""

    target_column: str
    counts: dict[int, int]
    percentages: dict[int, float]


@dataclass(frozen=True)
class MissingValueSummary:
    """Container for missing-value counts and percentages."""

    counts: dict[str, int]
    percentages: dict[str, float]


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Ensure summary functions receive a non-empty DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if df.empty:
        raise ValueError("The dataset is empty and cannot be summarized.")


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Ensure the requested column exists in the DataFrame."""
    if column not in df.columns:
        raise ValueError(f"The column '{column}' does not exist in the dataset.")


def build_dataset_overview(df: pd.DataFrame) -> DatasetOverview:
    """Build a high-level overview of the dataset."""
    _validate_dataframe(df)
    return DatasetOverview(
        row_count=int(df.shape[0]),
        column_count=int(df.shape[1]),
        columns=tuple(df.columns.tolist()),
        duplicate_rows=int(df.duplicated().sum()),
    )


def build_dtypes_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a table of columns and their pandas data types."""
    _validate_dataframe(df)
    return pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
        }
    )


def build_missing_value_summary(df: pd.DataFrame) -> MissingValueSummary:
    """Build a missing-value summary for all columns."""
    _validate_dataframe(df)
    counts = df.isna().sum().astype(int)
    percentages = ((counts / len(df)) * 100).round(2)
    return MissingValueSummary(
        counts=counts.to_dict(),
        percentages=percentages.to_dict(),
    )


def build_missing_values_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted table of missing counts and percentages."""
    _validate_dataframe(df)
    summary = build_missing_value_summary(df)
    table = pd.DataFrame(
        {
            "column": list(summary.counts.keys()),
            "missing_count": list(summary.counts.values()),
            "missing_percentage": list(summary.percentages.values()),
        }
    )
    return table.sort_values(
        by=["missing_count", "column"], ascending=[False, True]
    ).reset_index(drop=True)


def build_target_distribution(
    df: pd.DataFrame, target_column: str = "is_promoted"
) -> TargetDistribution:
    """Build counts and percentages for the target column."""
    _validate_dataframe(df)
    _validate_column(df, target_column)

    counts_series = df[target_column].value_counts(dropna=False).sort_index()
    percentages_series = ((counts_series / len(df)) * 100).round(2)

    return TargetDistribution(
        target_column=target_column,
        counts={int(key): int(value) for key, value in counts_series.items()},
        percentages={
            int(key): float(value) for key, value in percentages_series.items()
        },
    )


def build_target_distribution_table(
    df: pd.DataFrame, target_column: str = "is_promoted"
) -> pd.DataFrame:
    """Return target counts and percentages in table form."""
    distribution = build_target_distribution(df, target_column=target_column)
    return pd.DataFrame(
        {
            "target_value": list(distribution.counts.keys()),
            "count": list(distribution.counts.values()),
            "percentage": list(distribution.percentages.values()),
        }
    )


def build_numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return numeric summary statistics for display in the app."""
    _validate_dataframe(df)
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()

    summary = numeric_df.describe().transpose().reset_index()
    summary = summary.rename(columns={"index": "column"})
    summary["missing_count"] = numeric_df.isna().sum().values
    summary["missing_percentage"] = ((numeric_df.isna().sum() / len(df)) * 100).round(2).values
    return summary


def build_categorical_summary(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Return category counts and percentages for a selected feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    counts = df[column].value_counts(dropna=False)
    percentages = ((counts / len(df)) * 100).round(2)

    summary = pd.DataFrame(
        {
            column: counts.index,
            "count": counts.values,
            "percentage": percentages.values,
        }
    )
    summary[column] = summary[column].where(summary[column].notna(), "Missing")
    return summary.reset_index(drop=True)


def build_promotion_rate_by_category(
    df: pd.DataFrame,
    column: str,
    target_column: str = "is_promoted",
) -> pd.DataFrame:
    """Return promotion rate statistics for each category in a feature."""
    _validate_dataframe(df)
    _validate_column(df, column)
    _validate_column(df, target_column)

    grouped = (
        df.groupby(column, dropna=False)[target_column]
        .agg(["count", "mean"])
        .reset_index()
        .rename(columns={"mean": "promotion_rate"})
    )
    grouped["promotion_rate"] = (grouped["promotion_rate"] * 100).round(2)
    grouped[column] = grouped[column].where(grouped[column].notna(), "Missing")
    return grouped.sort_values(
        by=["promotion_rate", "count"], ascending=[False, False]
    ).reset_index(drop=True)


def build_dataset_summary_bundle(df: pd.DataFrame) -> dict[str, Any]:
    """Collect the main summary outputs used across the app."""
    _validate_dataframe(df)
    return {
        "overview": build_dataset_overview(df),
        "dtypes_table": build_dtypes_table(df),
        "missing_value_summary": build_missing_value_summary(df),
        "missing_values_table": build_missing_values_table(df),
        "target_distribution": build_target_distribution(df),
        "target_distribution_table": build_target_distribution_table(df),
        "numeric_summary": build_numeric_summary(df),
    }
