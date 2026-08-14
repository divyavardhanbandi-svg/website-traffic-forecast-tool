# Website Traffic Forecast Tool

A simple, self-contained tool that forecasts future website traffic from
historical daily visit data — no external APIs or paid services required.

## How it works

1. **Load data** — Reads daily traffic (date + visit count) from a CSV, filling
   any missing calendar days.
2. **Model** — Fits a Holt-Winters Exponential Smoothing model
   (`statsmodels`) capturing:
   - **Trend**: overall growth or decline over time
   - **Weekly seasonality**: recurring day-of-week patterns (e.g., weekday peaks)
3. **Backtest** — Holds out the most recent N days, forecasts them, and compares
   against actuals to report **MAPE** (Mean Absolute Percentage Error).
4. **Forecast** — Retrains on the full dataset and projects traffic forward,
   with a 95% confidence interval band.

## Project structure

```
website-traffic-forecast/
├── app.py                     # Streamlit dashboard (main entry point)
├── forecaster.py              # Model training, backtesting, forecasting
├── data_generator.py          # Synthetic sample data generator
├── requirements.txt
└── sample_data/
    └── sample_traffic.csv     # Pre-generated demo dataset (365 days)
```

## Setup

```bash
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app.py
```

In the UI you can:
- Use the built-in synthetic sample data, or upload your own CSV
- Map your CSV's date/visits column names if they differ
- Adjust the forecast horizon (7–90 days) and backtest window
- View historical trend, backtest accuracy, and future forecast charts
- Download the forecast as a CSV

## Run without the UI (quick test)

```python
from forecaster import load_traffic_csv, evaluate_model, forecast_future

df = load_traffic_csv("sample_data/sample_traffic.csv")

# Check accuracy
eval_result = evaluate_model(df, test_days=14)
print("MAPE:", eval_result["mape"], "%")

# Forecast next 30 days
forecast_df = forecast_future(df, horizon_days=30)
print(forecast_df)
```

## CSV format

Your uploaded file just needs two columns (any names — you map them in the UI):

| date       | visits |
|------------|--------|
| 2024-01-01 | 1168   |
| 2024-01-02 | 1090   |
| ...        | ...    |

## Extending this project

- **Multiple seasonality**: add monthly/yearly cycles for longer histories
  (e.g., switch to `Prophet` or `statsmodels` SARIMAX for holiday effects).
- **External regressors**: factor in marketing spend, campaigns, or
  seasonality events (Black Friday, product launches) as extra features.
- **Per-channel forecasts**: break traffic down by source (organic, paid,
  referral) and forecast each separately.
- **Automated retraining**: schedule a daily/weekly job to refresh the model
  as new traffic data comes in (e.g., via Airflow or a cron job).
- **Cloud deployment**: connect directly to Google Analytics API or a cloud
  data warehouse (BigQuery/Redshift) instead of manual CSV upload.

## Notes

This is a **base/starter project** — kept intentionally simple with a single,
well-understood statistical model (Holt-Winters) rather than heavier deep
learning approaches, so it's easy to run, explain, and extend.
