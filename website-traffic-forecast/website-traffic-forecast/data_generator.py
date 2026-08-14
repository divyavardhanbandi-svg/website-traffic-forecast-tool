"""
data_generator.py
-------------------
Generates a synthetic website traffic dataset with:
  - An overall upward trend
  - Weekly seasonality (higher traffic on weekdays, lower on weekends)
  - Random daily noise

Useful for demoing the forecast tool without needing real analytics data.
"""

import numpy as np
import pandas as pd


def generate_sample_traffic(
    start_date: str = "2024-01-01",
    days: int = 365,
    base_visits: int = 1000,
    trend_per_day: float = 2.5,
    weekly_amplitude: float = 150,
    noise_std: float = 60,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Creates a DataFrame with columns ['date', 'visits'].

    Args:
        start_date: First date of the series (YYYY-MM-DD).
        days: Number of days to generate.
        base_visits: Starting average daily visits.
        trend_per_day: Average daily growth in visits (linear trend).
        weekly_amplitude: Strength of the weekly (day-of-week) seasonal swing.
        noise_std: Standard deviation of random daily noise.
        seed: Random seed for reproducibility.

    Returns:
        pandas DataFrame with a daily date range and simulated visit counts.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=days, freq="D")

    day_index = np.arange(days)
    trend = base_visits + trend_per_day * day_index

    # Weekly seasonality: weekdays (Mon-Fri) peak, weekends dip.
    day_of_week = dates.dayofweek  # Monday=0 ... Sunday=6
    weekly_pattern = np.where(day_of_week < 5, 1.0, -1.0) * weekly_amplitude

    noise = rng.normal(0, noise_std, size=days)

    visits = trend + weekly_pattern + noise
    visits = np.clip(visits, a_min=0, a_max=None).round().astype(int)

    return pd.DataFrame({"date": dates, "visits": visits})


if __name__ == "__main__":
    df = generate_sample_traffic()
    df.to_csv("sample_data/sample_traffic.csv", index=False)
    print(f"Generated {len(df)} rows -> sample_data/sample_traffic.csv")
    print(df.head())
