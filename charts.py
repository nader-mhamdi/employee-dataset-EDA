"""Architecture definitions for chart creation and export."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd
import seaborn as sns

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import missingno as msno
from matplotlib.figure import Figure

from app_config import CHARTS_DIR
from eda_summary import (
    build_categorical_summary,
    build_missing_values_table,
    build_promotion_rate_by_category,
)


DEFAULT_FIGSIZE = (12, 6)
MAX_CATEGORIES = 15


def _validate_dataframe(df: pd.DataFrame) -> None:
    """Ensure chart functions receive a non-empty DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if df.empty:
        raise ValueError("The dataset is empty and cannot be charted.")


def _validate_column(df: pd.DataFrame, column: str) -> None:
    """Ensure the requested column exists in the dataset."""
    if column not in df.columns:
        raise ValueError(f"The column '{column}' does not exist in the dataset.")


def _limit_categories(
    table: pd.DataFrame,
    value_column: str,
    max_categories: int = MAX_CATEGORIES,
) -> pd.DataFrame:
    """Keep only the most important categories when a feature has many values."""
    if len(table) <= max_categories:
        return table.copy()
    return table.sort_values(by=value_column, ascending=False).head(max_categories)


def ensure_chart_output_dir(path: Path = CHARTS_DIR) -> Path:
    """Create the chart output directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_chart_name(name: str) -> str:
    """Convert a chart title into a safe file name."""
    return (
        name.strip().lower().replace(" ", "_").replace("/", "_").replace("\\", "_")
    )


def save_chart_figure(
    fig: Figure, file_name: str, output_dir: Path = CHARTS_DIR
) -> Path:
    """Save a figure object to the charts output directory."""
    if not hasattr(fig, "savefig"):
        raise TypeError("The provided figure object cannot be saved.")

    output_path = ensure_chart_output_dir(output_dir)
    safe_name = sanitize_chart_name(file_name)
    if not safe_name.endswith(".png"):
        safe_name = f"{safe_name}.png"

    final_path = output_path / safe_name
    fig.savefig(final_path, dpi=200, bbox_inches="tight")
    return final_path


def build_missing_values_chart(df: pd.DataFrame) -> Figure:
    """Build a chart that summarizes missing values in the dataset."""
    _validate_dataframe(df)

    missing_table = build_missing_values_table(df)
    sample_df = df.sample(min(1000, len(df)), random_state=42)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6), gridspec_kw={"width_ratios": [1, 1.3]})

    sns.barplot(
        data=missing_table,
        x="missing_count",
        y="column",
        ax=axes[0],
        color="#2f7ed8",
    )
    axes[0].set_title("Missing Values by Column")
    axes[0].set_xlabel("Missing Count")
    axes[0].set_ylabel("Column")

    msno.matrix(sample_df, ax=axes[1], sparkline=False, color=(0.12, 0.47, 0.71))
    axes[1].set_title("Missing Value Matrix (Sampled Rows)")

    fig.tight_layout()
    return fig


def build_categorical_count_chart(df: pd.DataFrame, column: str) -> Figure:
    """Build a count chart for a categorical feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    summary = build_categorical_summary(df, column)
    summary = _limit_categories(summary, "count")
    if summary.empty:
        raise ValueError(f"There is no chartable data available for '{column}'.")

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    sns.barplot(data=summary, x=column, y="count", ax=ax, color="#3c8d5a")
    ax.set_title(f"{column.replace('_', ' ').title()} Distribution")
    ax.set_xlabel(column.replace("_", " ").title())
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def build_categorical_promotion_rate_chart(df: pd.DataFrame, column: str) -> Figure:
    """Build a promotion-rate chart for a categorical feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    summary = build_promotion_rate_by_category(df, column)
    summary = _limit_categories(summary, "count")
    if summary.empty:
        raise ValueError(f"There is no promotion-rate data available for '{column}'.")

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    sns.barplot(data=summary, x=column, y="promotion_rate", ax=ax, color="#d97706")
    ax.set_title(f"Promotion Rate by {column.replace('_', ' ').title()}")
    ax.set_xlabel(column.replace("_", " ").title())
    ax.set_ylabel("Promotion Rate (%)")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    return fig


def build_numeric_histogram(df: pd.DataFrame, column: str) -> Figure:
    """Build a histogram for a numeric feature."""
    _validate_dataframe(df)
    _validate_column(df, column)

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"The column '{column}' is not numeric.")

    plot_df = df[[column]].dropna()
    if plot_df.empty:
        raise ValueError(
            f"The column '{column}' has no non-missing values available for a histogram."
        )

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    sns.histplot(data=plot_df, x=column, bins=20, kde=True, ax=ax, color="#7c3aed")
    ax.set_title(f"Distribution of {column.replace('_', ' ').title()}")
    ax.set_xlabel(column.replace("_", " ").title())
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    return fig


def build_numeric_boxplot(df: pd.DataFrame, column: str) -> Figure:
    """Build a box plot grouped by `is_promoted`."""
    _validate_dataframe(df)
    _validate_column(df, column)
    _validate_column(df, "is_promoted")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"The column '{column}' is not numeric.")

    plot_df = df[[column, "is_promoted"]].dropna()
    if plot_df.empty:
        raise ValueError(
            f"The column '{column}' has no non-missing values available for a box plot."
        )

    fig, ax = plt.subplots(figsize=DEFAULT_FIGSIZE)
    sns.boxplot(data=plot_df, x="is_promoted", y=column, ax=ax, color="#86bf91")
    ax.set_title(f"{column.replace('_', ' ').title()} by Promotion Status")
    ax.set_xlabel("Is Promoted")
    ax.set_ylabel(column.replace("_", " ").title())
    fig.tight_layout()
    return fig
