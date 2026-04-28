"""Helpers for loading and validating the employee promotion dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    import streamlit as st
except ImportError:  # pragma: no cover - streamlit is optional during import
    st = None


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "input" / "employee_promotion.csv"
REQUIRED_COLUMNS = (
    "employee_id",
    "department",
    "region",
    "education",
    "gender",
    "recruitment_channel",
    "no_of_trainings",
    "age",
    "previous_year_rating",
    "length_of_service",
    "awards_won",
    "avg_training_score",
    "is_promoted",
)


class DatasetLoadError(Exception):
    """Raised when the dataset cannot be loaded or validated."""


def resolve_dataset_path(dataset_path: str | Path | None = None) -> Path:
    """Return an absolute path for the dataset file."""
    if dataset_path is None:
        return DEFAULT_DATASET_PATH

    path = Path(dataset_path)
    if path.is_absolute():
        return path
    if path.exists():
        return path.resolve()
    return PROJECT_ROOT / path


def validate_dataset_file(path: str | Path) -> Path:
    """Ensure the dataset file exists and looks like a readable CSV."""
    resolved_path = resolve_dataset_path(path)

    if not resolved_path.exists():
        raise DatasetLoadError(
            "Dataset file not found. Expected a CSV at "
            f"'{resolved_path}'. Place the file inside '01-EDA/input/'."
        )

    if not resolved_path.is_file():
        raise DatasetLoadError(
            f"Expected a dataset file, but found a directory at '{resolved_path}'."
        )

    if resolved_path.suffix.lower() != ".csv":
        raise DatasetLoadError(
            f"Expected a CSV file, but received '{resolved_path.name}'."
        )

    return resolved_path


def find_missing_columns(columns: Iterable[str]) -> list[str]:
    """Return required columns that are missing from the dataset."""
    return [column for column in REQUIRED_COLUMNS if column not in set(columns)]


def validate_required_columns(df: pd.DataFrame) -> None:
    """Raise an error if any required columns are missing."""
    missing_columns = find_missing_columns(df.columns)
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        raise DatasetLoadError(
            "The dataset is missing required columns: "
            f"{missing_list}. Please check '01-EDA/input/employee_promotion.csv'."
        )


def load_dataset(dataset_path: str | Path | None = None) -> pd.DataFrame:
    """Load the employee promotion dataset and validate its structure."""
    validated_path = validate_dataset_file(dataset_path or DEFAULT_DATASET_PATH)

    try:
        df = pd.read_csv(validated_path)
    except Exception as exc:  # pragma: no cover - depends on local file state
        raise DatasetLoadError(
            f"Failed to read the dataset at '{validated_path}'."
        ) from exc

    if df.empty:
        raise DatasetLoadError(
            f"The dataset at '{validated_path}' is empty and cannot be analyzed."
        )

    validate_required_columns(df)
    return df.copy()


if st is not None:

    @st.cache_data(show_spinner=False)
    def load_dataset_cached(dataset_path: str | Path | None = None) -> pd.DataFrame:
        """Load the dataset with Streamlit caching enabled."""
        return load_dataset(dataset_path)

else:

    def load_dataset_cached(dataset_path: str | Path | None = None) -> pd.DataFrame:
        """Fallback cached loader when Streamlit is unavailable."""
        return load_dataset(dataset_path)
