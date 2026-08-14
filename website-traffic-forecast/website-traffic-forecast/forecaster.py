"""
forecaster.py
--------------
Time-series forecasting logic for website traffic.

Uses Holt-Winters Exponential Smoothing (statsmodels) to capture:
  - Trend (traffic growing/declining over time)
  - Weekly seasonality (day-of-week patterns)

This is a lightweight, dependency-friendly alternative to heavier tools
like Prophet, and works well for daily traffic data with a clear weekly cycle.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error


def load_traffic_csv(file_path: str, date_col: str = "date", visits_col: str = "visits") -> pd.DataFrame:
    """
    Loads a CSV file and standardizes it to columns ['date', 'visits'].

    Args:
        file_path: Path to the CSV file.
        date_col: Name of the date column in the source file.
        visits_col: Name of the visits/traffic column in the source file.

    Returns:
        DataFrame sorted by date with a continuous daily index.
    """
    df = pd.read_csv(file_path)
    df = df.rename(columns={date_col: "date", visits_col: "visits"})
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # Fill any missing calendar days so seasonality detection stays accurate.
    full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    df = df.set_index("date").reindex(full_range)
    df["visits"] = df["visits"].interpolate(method="linear").round().astype(int)
    df.index.name = "date"
    df = df.reset_index()

    return df


def train_test_split_series(df: pd.DataFrame, test_days: int = 14):
    """Splits the series into train/test for backtesting accuracy."""
    if len(df) <= test_days:
        test_days = max(1, len(df) // 5)
    train = df.iloc[: -test_days]
    test = df.iloc[-test_days:]
    return train, test


def fit_model(train_visits: pd.Series, seasonal_periods: int = 7):
    """
    Fits a Holt-Winters model with additive trend and weekly seasonality.

    Args:
        train_visits: Series of historical visit counts (indexed by day).
        seasonal_periods: Length of the seasonal cycle (7 = weekly).

    Returns:
        Fitted statsmodels results object.
    """
    model = ExponentialSmoothing(
        train_visits,
        trend="add",
        seasonal="add",
        seasonal_periods=seasonal_periods,
        initialization_method="estimated",
    )
    return model.fit(optimized=True)


def evaluate_model(df: pd.DataFrame, test_days: int = 14) -> dict:
    """
    Backtests the model on the most recent `test_days` of real data
    to report forecast accuracy (MAPE).

    Returns:
        dict with mape (%), test_days used, and a comparison DataFrame.
    """
    train, test = train_test_split_series(df, test_days)

    fitted = fit_model(train.set_index("date")["visits"], seasonal_periods=7)
    predictions = fitted.forecast(len(test))

    mape = mean_absolute_percentage_error(test["visits"].values, predictions.values) * 100

    comparison = pd.DataFrame(
        {
            "date": test["date"].values,
            "actual": test["visits"].values,
            "predicted": predictions.round().astype(int).values,
        }
    )

    return {"mape": round(float(mape), 2), "test_days": len(test), "comparison": comparison}


def forecast_future(df: pd.DataFrame, horizon_days: int = 30) -> pd.DataFrame:
    """
    Trains on the FULL dataset and forecasts `horizon_days` into the future.

    Args:
        df: Full historical DataFrame with columns ['date', 'visits'].
        horizon_days: Number of future days to predict.

    Returns:
        DataFrame with columns ['date', 'forecast', 'lower_bound', 'upper_bound'].
    """
    series = df.set_index("date")["visits"]
    fitted = fit_model(series, seasonal_periods=7)

    forecast_values = fitted.forecast(horizon_days)

    # Simple confidence band using the model's residual standard deviation.
    residual_std = np.std(fitted.resid)
    margin = 1.96 * residual_std  # ~95% interval

    future_dates = pd.date_range(
        start=df["date"].max() + pd.Timedelta(days=1), periods=horizon_days, freq="D"
    )

    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast": forecast_values.round().astype(int).values,
        }
    )
    forecast_df["lower_bound"] = (forecast_df["forecast"] - margin).clip(lower=0).round().astype(int)
    forecast_df["upper_bound"] = (forecast_df["forecast"] + margin).round().astype(int)

    return forecast_df
