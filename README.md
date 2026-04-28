# Employee Promotion EDA Storybook

A beginner-friendly Streamlit app for exploring the employee promotion dataset with:

- dataset overview
- missing-value analysis
- target imbalance analysis
- categorical feature analysis
- numeric feature analysis
- automatic plain-language insights


## Requirements

- Python `3.11+` recommended
- `pip`
- virtual environment support with `venv`

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the App

```bash
source .venv/bin/activate
streamlit run app.py
```

## App Sections

- `Dataset Overview`
- `Missing Values`
- `Target Analysis`
- `Categorical Analysis`
- `Numeric Analysis`
- `Auto Insights Summary`

## Outputs

Generated files are saved here:

- charts: `ouput/charts/`
- reports: `ouput/reports/`

Examples:

- saved chart images
- exported CSV summary tables
- exported markdown insight reports
- smoke test report

## Notes

- The folder name `ouput/` is intentional in this project and is used consistently by the app.
- The app is designed for educational purposes for beginner AI students.
