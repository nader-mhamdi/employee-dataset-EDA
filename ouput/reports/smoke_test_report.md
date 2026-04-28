# Smoke Test Report

- Passed: 8
- Failed: 0

## Results

- `PASS` Dataset Loading: Dataset loaded successfully with expected shape and columns.
- `PASS` Summary Calculations: Summary bundle produced expected overview and target metrics.
- `PASS` Categorical Chart: Categorical chart rendered successfully for `department`.
- `PASS` Numeric Chart: Numeric histogram rendered successfully for `avg_training_score`.
- `PASS` Insight Function: Dataset insight generation returned meaningful text.
- `PASS` Section Configuration: Section configuration and feature validation behave as expected.
- `PASS` Chart Export: Chart export succeeded: smoke_test_department_count_chart.png
- `PASS` Insight Export: Insight export succeeded: smoke_test_insights.md

## Note

- Streamlit browser-level section switching could not be fully exercised here because opening a local server is sandbox-restricted in this environment.
- The configuration and section-routing prerequisites were still checked programmatically.
