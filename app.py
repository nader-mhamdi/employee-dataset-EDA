"""Streamlit user interface for the Employee Promotion EDA Storybook app."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Iterable

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app_config import (
    APP_ICON,
    APP_LAYOUT,
    APP_TITLE,
    AUTO_INSIGHTS_SECTION,
    CATEGORICAL_ANALYSIS_SECTION,
    MISSING_VALUES_SECTION,
    NUMERIC_ANALYSIS_SECTION,
    REPORTS_DIR,
    TARGET_ANALYSIS_SECTION,
    AppConfig,
    build_feature_groups,
    build_section_descriptions,
)
from charts import (
    build_categorical_count_chart,
    build_categorical_promotion_rate_chart,
    build_missing_values_chart,
    build_numeric_boxplot,
    build_numeric_histogram,
    save_chart_figure,
)
from data_loader import DatasetLoadError, load_dataset_cached
from eda_summary import (
    build_categorical_summary,
    build_dataset_overview,
    build_dataset_summary_bundle,
    build_numeric_summary,
    build_promotion_rate_by_category,
    build_target_distribution,
    build_target_distribution_table,
)
from insights import (
    export_insights_markdown,
    generate_categorical_insights,
    generate_dataset_insights,
    generate_numeric_insights,
)


CONFIG = AppConfig()


def configure_page() -> None:
    """Apply the main Streamlit page configuration."""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=APP_ICON,
        layout=APP_LAYOUT,
    )


def deduplicate_insights(insights: Iterable[str]) -> list[str]:
    """Remove repeated insights while preserving their order."""
    return list(OrderedDict.fromkeys(insights))


def validate_selected_feature(
    selected_feature: str,
    allowed_features: Iterable[str],
    feature_label: str,
) -> None:
    """Ensure a selected feature is allowed for the active section."""
    if selected_feature not in allowed_features:
        raise ValueError(
            f"The selected {feature_label} '{selected_feature}' is not available in this section."
        )


def display_insights(insights: list[str], limit: int = 3) -> None:
    """Render a short list of automatic insights."""
    if not insights:
        st.info("No automatic insights are available for this section yet.")
        return

    st.subheader("Auto Insights")
    for insight in insights[:limit]:
        st.markdown(f"- {insight}")


def ensure_reports_output_dir() -> None:
    """Create the reports output directory if it does not exist."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def sanitize_output_name(name: str) -> str:
    """Create a safe file name for exported reports."""
    return (
        name.strip()
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
    )


def export_dataframe_csv(df: pd.DataFrame, file_name: str) -> str:
    """Export a DataFrame to the reports directory as CSV."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Only pandas DataFrames can be exported as CSV.")
    if df.empty:
        raise ValueError("There is no table data to export for this section.")

    ensure_reports_output_dir()
    safe_name = sanitize_output_name(file_name)
    if not safe_name.endswith(".csv"):
        safe_name = f"{safe_name}.csv"

    output_path = REPORTS_DIR / safe_name
    df.to_csv(output_path, index=False)
    return str(output_path)


def render_table_export_button(
    label: str,
    df: pd.DataFrame,
    file_name: str,
    key: str,
) -> None:
    """Render a button that exports a DataFrame and shows the saved location."""
    if st.button(label, key=key):
        try:
            saved_path = export_dataframe_csv(df, file_name)
        except (TypeError, ValueError) as exc:
            st.warning(str(exc))
        except Exception as exc:  # pragma: no cover - UI safety net
            st.error(f"Could not save the CSV report: {exc}")
        else:
            st.success(f"Saved report to `{saved_path}`")


def display_and_optionally_save_chart(
    fig: object,
    chart_name: str,
    save_charts: bool,
) -> None:
    """Display a Matplotlib figure and optionally export it to disk."""
    st.pyplot(fig, width="stretch")
    if save_charts:
        try:
            saved_path = save_chart_figure(fig, chart_name)
        except Exception as exc:  # pragma: no cover - filesystem/runtime dependent
            st.warning(f"Could not save the chart: {exc}")
        else:
            st.caption(f"Saved chart to `{saved_path}`")
    plt.close(fig)


def render_chart_safely(
    builder: Callable[..., object],
    chart_name: str,
    save_charts: bool,
    *builder_args: Any,
) -> None:
    """Build and render a chart while handling plotting errors gracefully."""
    try:
        fig = builder(*builder_args)
    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:  # pragma: no cover - plotting/runtime dependent
        st.error(f"Could not render the chart '{chart_name}': {exc}")
    else:
        display_and_optionally_save_chart(fig, chart_name, save_charts)


def build_missing_section_insights(df: pd.DataFrame) -> list[str]:
    """Create focused missing-value insights for the missing-values section."""
    dataset_insights = generate_dataset_insights(df)
    filtered = [
        insight
        for insight in dataset_insights
        if "missing" in insight.lower() or "duplicate" in insight.lower()
    ]
    return filtered


def build_target_section_insights(df: pd.DataFrame) -> list[str]:
    """Create focused target-distribution insights."""
    target = build_target_distribution(df)
    promoted_count = target.counts.get(1, 0)
    promoted_pct = target.percentages.get(1, 0.0)
    not_promoted_count = target.counts.get(0, 0)
    not_promoted_pct = target.percentages.get(0, 0.0)

    insights = [
        f"There are {promoted_count:,} promoted employees ({promoted_pct:.2f}%) and {not_promoted_count:,} non-promoted employees ({not_promoted_pct:.2f}%).",
        "The target is strongly imbalanced, so accuracy alone would be misleading in later machine learning steps.",
    ]
    if promoted_pct < 10:
        insights.append(
            "Because the promoted class is small, recall and F1-score will matter more than raw accuracy."
        )
    return insights


def build_auto_summary_insights(df: pd.DataFrame) -> list[str]:
    """Compile the most useful summary insights for the final section."""
    insights: list[str] = []
    insights.extend(generate_dataset_insights(df))
    insights.extend(generate_categorical_insights(df, "department"))
    insights.extend(generate_categorical_insights(df, "awards_won"))
    insights.extend(generate_numeric_insights(df, "avg_training_score"))
    insights.extend(generate_numeric_insights(df, "previous_year_rating"))
    return deduplicate_insights(insights)


def render_dataset_overview(df: pd.DataFrame) -> list[str]:
    """Render the dataset overview section."""
    overview = build_dataset_overview(df)
    summary_bundle = build_dataset_summary_bundle(df)
    target = summary_bundle["target_distribution"]
    missing_table = summary_bundle["missing_values_table"]
    columns_with_missing = int((missing_table["missing_count"] > 0).sum())

    st.header("Dataset Overview")
    st.write("Start here to understand the overall shape and structure of the employee promotion dataset.")

    metric_cols = st.columns(5)
    metric_cols[0].metric("Rows", f"{overview.row_count:,}")
    metric_cols[1].metric("Columns", overview.column_count)
    metric_cols[2].metric("Duplicates", f"{overview.duplicate_rows:,}")
    metric_cols[3].metric("Promoted Rate", f"{target.percentages.get(1, 0.0):.2f}%")
    metric_cols[4].metric("Columns With Missing Data", columns_with_missing)

    st.subheader("Preview")
    st.dataframe(df.head(), width="stretch")

    st.subheader("Columns")
    st.write(", ".join(overview.columns))

    st.subheader("Data Types")
    st.dataframe(summary_bundle["dtypes_table"], width="stretch")
    render_table_export_button(
        "Save Data Types CSV",
        summary_bundle["dtypes_table"],
        "dataset_dtypes",
        "save_dataset_dtypes",
    )

    with st.expander("Numeric Summary"):
        st.dataframe(summary_bundle["numeric_summary"], width="stretch")
        render_table_export_button(
            "Save Numeric Summary CSV",
            summary_bundle["numeric_summary"],
            "numeric_summary",
            "save_numeric_summary",
        )

    return generate_dataset_insights(df)


def render_missing_values(df: pd.DataFrame, save_charts: bool) -> list[str]:
    """Render the missing-values section."""
    summary_bundle = build_dataset_summary_bundle(df)
    missing_table = summary_bundle["missing_values_table"]
    columns_with_missing = missing_table.loc[missing_table["missing_count"] > 0]

    st.header("Missing Values")
    st.write("This section highlights which columns need cleaning attention before machine learning.")

    metric_cols = st.columns(3)
    metric_cols[0].metric("Columns With Missing Values", int(len(columns_with_missing)))
    metric_cols[1].metric("Total Missing Cells", f"{int(missing_table['missing_count'].sum()):,}")
    if not columns_with_missing.empty:
        top_missing = columns_with_missing.iloc[0]
        metric_cols[2].metric(
            "Most Missing Column",
            str(top_missing["column"]),
            f"{float(top_missing['missing_percentage']):.2f}%",
        )
    else:
        metric_cols[2].metric("Most Missing Column", "None", "0.00%")

    st.subheader("Missing Value Table")
    st.dataframe(missing_table, width="stretch")
    render_table_export_button(
        "Save Missing Values CSV",
        missing_table,
        "missing_values",
        "save_missing_values",
    )

    render_chart_safely(
        build_missing_values_chart,
        "missing_values_overview",
        save_charts,
        df,
    )

    return build_missing_section_insights(df)


def render_target_analysis(df: pd.DataFrame, save_charts: bool) -> list[str]:
    """Render the target-analysis section."""
    st.header("Target Analysis")
    st.write("The target variable is `is_promoted`, so understanding its balance is essential before modeling.")

    target_table = build_target_distribution_table(df)
    promoted_row = target_table.loc[target_table["target_value"] == 1].iloc[0]
    not_promoted_row = target_table.loc[target_table["target_value"] == 0].iloc[0]

    metric_cols = st.columns(3)
    metric_cols[0].metric("Promoted Employees", f"{int(promoted_row['count']):,}")
    metric_cols[1].metric("Not Promoted Employees", f"{int(not_promoted_row['count']):,}")
    metric_cols[2].metric("Promoted Share", f"{float(promoted_row['percentage']):.2f}%")

    st.subheader("Target Distribution Table")
    st.dataframe(target_table, width="stretch")
    render_table_export_button(
        "Save Target Distribution CSV",
        target_table,
        "target_distribution",
        "save_target_distribution",
    )

    render_chart_safely(
        build_categorical_count_chart,
        "target_distribution",
        save_charts,
        df,
        "is_promoted",
    )

    return build_target_section_insights(df)


def render_categorical_analysis(
    df: pd.DataFrame,
    column: str,
    save_charts: bool,
) -> list[str]:
    """Render categorical charts and tables for a selected feature."""
    validate_selected_feature(column, CONFIG.categorical_columns, "categorical feature")

    category_summary = build_categorical_summary(df, column)
    promotion_summary = build_promotion_rate_by_category(df, column)
    top_category = category_summary.iloc[0]
    top_promotion_group = promotion_summary.iloc[0]

    st.header("Categorical Analysis")
    st.write(f"Use this section to compare distribution and promotion rate patterns for `{column}`.")

    metric_cols = st.columns(3)
    metric_cols[0].metric("Unique Categories", int(df[column].nunique(dropna=True)))
    metric_cols[1].metric(
        "Most Common Category",
        str(top_category[column]),
        f"{float(top_category['percentage']):.2f}%",
    )
    metric_cols[2].metric(
        "Highest Promotion Group",
        str(top_promotion_group[column]),
        f"{float(top_promotion_group['promotion_rate']):.2f}%",
    )

    st.subheader("Category Summary")
    st.dataframe(category_summary, width="stretch")
    render_table_export_button(
        "Save Category Summary CSV",
        category_summary,
        f"{column}_category_summary",
        f"save_{column}_category_summary",
    )

    left_col, right_col = st.columns(2)
    with left_col:
        render_chart_safely(
            build_categorical_count_chart,
            f"{column}_count_chart",
            save_charts,
            df,
            column,
        )
    with right_col:
        render_chart_safely(
            build_categorical_promotion_rate_chart,
            f"{column}_promotion_rate_chart",
            save_charts,
            df,
            column,
        )

    with st.expander("Promotion Rate Table"):
        st.dataframe(promotion_summary, width="stretch")
        render_table_export_button(
            "Save Promotion Rate CSV",
            promotion_summary,
            f"promotion_rates_by_{column}",
            f"save_{column}_promotion_rates",
        )

    return generate_categorical_insights(df, column)


def render_numeric_analysis(
    df: pd.DataFrame,
    column: str,
    save_charts: bool,
) -> list[str]:
    """Render numeric charts and summary data for a selected feature."""
    validate_selected_feature(column, CONFIG.numeric_columns, "numeric feature")

    st.header("Numeric Analysis")
    st.write(f"Use this section to explore the shape and promotion-related behavior of `{column}`.")

    numeric_summary = build_numeric_summary(df)
    summary_row = numeric_summary.loc[numeric_summary["column"] == column]
    if summary_row.empty:
        raise ValueError(
            f"No summary statistics are available for the selected numeric feature '{column}'."
        )

    summary_values = summary_row.iloc[0]
    promoted_mean = df.loc[df["is_promoted"] == 1, column].dropna().mean()
    not_promoted_mean = df.loc[df["is_promoted"] == 0, column].dropna().mean()

    metric_cols = st.columns(4)
    metric_cols[0].metric("Mean", f"{float(summary_values['mean']):.2f}")
    metric_cols[1].metric("Median", f"{float(summary_values['50%']):.2f}")
    metric_cols[2].metric("Missing %", f"{float(summary_values['missing_percentage']):.2f}%")
    metric_cols[3].metric(
        "Promoted vs Not Promoted Mean",
        f"{float(promoted_mean):.2f}",
        f"{float(promoted_mean - not_promoted_mean):.2f}",
    )

    st.subheader("Feature Summary")
    st.dataframe(summary_row, width="stretch")
    render_table_export_button(
        "Save Feature Summary CSV",
        summary_row,
        f"{column}_feature_summary",
        f"save_{column}_feature_summary",
    )

    left_col, right_col = st.columns(2)
    with left_col:
        render_chart_safely(
            build_numeric_histogram,
            f"{column}_histogram",
            save_charts,
            df,
            column,
        )
    with right_col:
        render_chart_safely(
            build_numeric_boxplot,
            f"{column}_boxplot",
            save_charts,
            df,
            column,
        )

    return generate_numeric_insights(df, column)


def render_auto_insights_summary(df: pd.DataFrame) -> list[str]:
    """Render the compiled summary-insights section."""
    insights = build_auto_summary_insights(df)
    st.header("Auto Insights Summary")
    st.write("This section gathers the app's strongest rule-based observations in one place.")
    for insight in insights:
        st.markdown(f"- {insight}")

    if st.button("Save Auto Insights Markdown", key="save_auto_insights_markdown"):
        try:
            report_path = export_insights_markdown(
                insights,
                report_name="eda_summary",
            )
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:  # pragma: no cover - filesystem/runtime dependent
            st.error(f"Could not save the markdown report: {exc}")
        else:
            st.success(f"Saved report to `{report_path}`")
    return insights


def render_sidebar(
    df: pd.DataFrame,
) -> tuple[str, str, str, bool]:
    """Render sidebar controls and return the active selections."""
    overview = build_dataset_overview(df)
    feature_groups = build_feature_groups()

    with st.sidebar:
        st.title("Controls")
        st.caption(f"Dataset: `{CONFIG.paths.dataset_path.name}`")
        st.caption(f"Rows: {overview.row_count:,} | Columns: {overview.column_count}")

        section = st.selectbox("Select Section", CONFIG.sections)
        categorical_column = st.selectbox(
            "Categorical Feature",
            feature_groups["categorical"],
            index=0,
            disabled=section != CATEGORICAL_ANALYSIS_SECTION,
        )
        numeric_column = st.selectbox(
            "Numeric Feature",
            feature_groups["numeric"],
            index=0,
            disabled=section != NUMERIC_ANALYSIS_SECTION,
        )
        save_charts = st.checkbox("Save charts to `ouput/charts`", value=False)

    return section, categorical_column, numeric_column, save_charts


def render_export_controls(current_insights: list[str]) -> None:
    """Render sidebar controls for exporting the current insight list."""
    with st.sidebar:
        st.divider()
        report_name = st.text_input("Insights Report Name", value="eda_summary")
        if st.button("Export Current Insights", width="stretch"):
            try:
                report_path = export_insights_markdown(current_insights, report_name=report_name)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.success(f"Insights exported to `{report_path}`")


def render_section(
    df: pd.DataFrame,
    section: str,
    categorical_column: str,
    numeric_column: str,
    save_charts: bool,
) -> list[str]:
    """Route to the selected section and return the visible insights."""
    try:
        if section == MISSING_VALUES_SECTION:
            return render_missing_values(df, save_charts)

        if section == TARGET_ANALYSIS_SECTION:
            return render_target_analysis(df, save_charts)

        if section == CATEGORICAL_ANALYSIS_SECTION:
            return render_categorical_analysis(df, categorical_column, save_charts)

        if section == NUMERIC_ANALYSIS_SECTION:
            return render_numeric_analysis(df, numeric_column, save_charts)

        if section == AUTO_INSIGHTS_SECTION:
            return render_auto_insights_summary(df)

        return render_dataset_overview(df)
    except ValueError as exc:
        st.warning(str(exc))
        return []
    except Exception as exc:  # pragma: no cover - UI safety net
        st.error(f"An unexpected error occurred while rendering this section: {exc}")
        return []


def main() -> None:
    """Run the Streamlit app."""
    configure_page()
    st.title(APP_TITLE)
    st.caption("A beginner-friendly interactive guide to exploring employee promotion data.")

    section_descriptions = build_section_descriptions()

    try:
        df = load_dataset_cached()
    except DatasetLoadError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:  # pragma: no cover - defensive UI fallback
        st.error(f"Unexpected error while loading the dataset: {exc}")
        st.stop()

    section, categorical_column, numeric_column, save_charts = render_sidebar(df)
    st.info(section_descriptions.get(section, "Explore the selected section."))

    current_insights = render_section(
        df,
        section,
        categorical_column,
        numeric_column,
        save_charts,
    )
    if section != AUTO_INSIGHTS_SECTION:
        display_insights(current_insights)
    render_export_controls(current_insights)


if __name__ == "__main__":
    main()
