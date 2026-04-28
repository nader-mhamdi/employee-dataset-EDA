"""Shared configuration and architecture constants for the EDA app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from data_loader import DEFAULT_DATASET_PATH, PROJECT_ROOT


APP_TITLE = "Employee Promotion EDA Storybook"
APP_ICON = "📊"
APP_LAYOUT = "wide"

DATASET_OVERVIEW_SECTION = "Dataset Overview"
MISSING_VALUES_SECTION = "Missing Values"
TARGET_ANALYSIS_SECTION = "Target Analysis"
CATEGORICAL_ANALYSIS_SECTION = "Categorical Analysis"
NUMERIC_ANALYSIS_SECTION = "Numeric Analysis"
AUTO_INSIGHTS_SECTION = "Auto Insights Summary"

APP_SECTIONS = (
    DATASET_OVERVIEW_SECTION,
    MISSING_VALUES_SECTION,
    TARGET_ANALYSIS_SECTION,
    CATEGORICAL_ANALYSIS_SECTION,
    NUMERIC_ANALYSIS_SECTION,
    AUTO_INSIGHTS_SECTION,
)

CATEGORICAL_COLUMNS = (
    "department",
    "region",
    "education",
    "gender",
    "recruitment_channel",
    "awards_won",
)

NUMERIC_COLUMNS = (
    "age",
    "no_of_trainings",
    "previous_year_rating",
    "length_of_service",
    "avg_training_score",
)

OUTPUT_DIR = PROJECT_ROOT / "ouput"
CHARTS_DIR = OUTPUT_DIR / "charts"
REPORTS_DIR = OUTPUT_DIR / "reports"


@dataclass(frozen=True)
class AppPaths:
    """Centralized file and folder locations used by the app."""

    project_root: Path = PROJECT_ROOT
    dataset_path: Path = DEFAULT_DATASET_PATH
    output_dir: Path = OUTPUT_DIR
    charts_dir: Path = CHARTS_DIR
    reports_dir: Path = REPORTS_DIR


@dataclass(frozen=True)
class AppConfig:
    """High-level app configuration shared across modules."""

    title: str = APP_TITLE
    icon: str = APP_ICON
    layout: str = APP_LAYOUT
    sections: tuple[str, ...] = APP_SECTIONS
    categorical_columns: tuple[str, ...] = CATEGORICAL_COLUMNS
    numeric_columns: tuple[str, ...] = NUMERIC_COLUMNS
    paths: AppPaths = AppPaths()


def build_section_descriptions() -> Mapping[str, str]:
    """Return a short explanation for each top-level app section."""
    return {
        DATASET_OVERVIEW_SECTION: "Inspect dataset shape, columns, sample rows, and types.",
        MISSING_VALUES_SECTION: "Review missing-value counts, percentages, and null visualizations.",
        TARGET_ANALYSIS_SECTION: "Study the `is_promoted` distribution and class imbalance.",
        CATEGORICAL_ANALYSIS_SECTION: "Compare category counts and promotion rates by group.",
        NUMERIC_ANALYSIS_SECTION: "Explore numeric distributions and differences by promotion.",
        AUTO_INSIGHTS_SECTION: "Read short automatically generated summary insights.",
    }


def build_feature_groups() -> Mapping[str, tuple[str, ...]]:
    """Return the feature groups used in the sidebar and section routing."""
    return {
        "categorical": CATEGORICAL_COLUMNS,
        "numeric": NUMERIC_COLUMNS,
    }


def build_output_paths() -> AppPaths:
    """Expose output paths for modules that save charts or reports."""
    return AppPaths()
