"""
app.py
-------
Website Traffic Forecast Tool - Streamlit App

Upload historical daily traffic data (or use built-in sample data) and get
a future traffic forecast with trend + weekly seasonality, plus backtested
accuracy metrics.

Run with:
    streamlit run app.py
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from data_generator import generate_sample_traffic
from forecaster import evaluate_model, forecast_future, load_traffic_csv

st.set_page_config(page_title="Website Traffic Forecast Tool", page_icon="📈", layout="wide")

st.title("📈 Website Traffic Forecast Tool")
st.write(
    "Upload your historical daily website traffic (date + visits), or try the "
    "built-in sample data, to forecast future traffic using trend + weekly seasonality."
)

# ---------- Sidebar: Data source & settings ----------
st.sidebar.header("1. Data Source")
data_source = st.sidebar.radio("Choose data source:", ["Use sample data", "Upload CSV"])

df = None

if data_source == "Use sample data":
    days = st.sidebar.slider("Days of sample history to generate", 60, 730, 365, step=30)
    df = generate_sample_traffic(days=days)
    st.sidebar.success(f"Generated {len(df)} days of sample traffic data.")
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        # Peek at columns so the user can map them if names differ.
        preview = pd.read_csv(uploaded_file)
        uploaded_file.seek(0)

        st.sidebar.markdown("**Map your columns:**")
        date_col = st.sidebar.selectbox("Date column", preview.columns, index=0)
        visits_col = st.sidebar.selectbox(
            "Visits/traffic column", preview.columns, index=min(1, len(preview.columns) - 1)
        )

        df = load_traffic_csv(uploaded_file, date_col=date_col, visits_col=visits_col)

st.sidebar.header("2. Forecast Settings")
horizon_days = st.sidebar.slider("Days to forecast into the future", 7, 90, 30)
test_days = st.sidebar.slider("Backtest window (days)", 7, 60, 14)

run_button = st.sidebar.button("🔮 Run Forecast", type="primary")

# ---------- Main ----------
if df is None:
    st.info("Choose a data source in the sidebar to get started.")
    st.stop()

st.header("Historical Traffic")
fig1, ax1 = plt.subplots(figsize=(10, 4))
ax1.plot(df["date"], df["visits"], color="#4C72B0", linewidth=1.2)
ax1.set_xlabel("Date")
ax1.set_ylabel("Visits")
ax1.set_title("Historical Website Traffic")
ax1.grid(alpha=0.3)
st.pyplot(fig1)

with st.expander("View raw data"):
    st.dataframe(df, use_container_width=True, hide_index=True)

if run_button:
    if len(df) < 30:
        st.error("Please provide at least 30 days of data for a reliable forecast.")
        st.stop()

    with st.spinner("Backtesting model accuracy..."):
        eval_result = evaluate_model(df, test_days=test_days)

    with st.spinner("Forecasting future traffic..."):
        forecast_df = forecast_future(df, horizon_days=horizon_days)

    st.header("Model Accuracy (Backtest)")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric(
            "Mean Absolute % Error (MAPE)",
            f"{eval_result['mape']}%",
            help="Lower is better. Computed by holding out the last N days and comparing predictions to actuals.",
        )
        st.caption(f"Backtested on the last {eval_result['test_days']} days of actual data.")
    with col2:
        fig2, ax2 = plt.subplots(figsize=(8, 3.5))
        comp = eval_result["comparison"]
        ax2.plot(comp["date"], comp["actual"], label="Actual", color="#4C72B0", marker="o", markersize=3)
        ax2.plot(comp["date"], comp["predicted"], label="Predicted", color="#DD8452", marker="o", markersize=3)
        ax2.set_title("Backtest: Actual vs Predicted")
        ax2.legend()
        ax2.grid(alpha=0.3)
        plt.xticks(rotation=30)
        st.pyplot(fig2)

    st.header(f"Forecast: Next {horizon_days} Days")

    fig3, ax3 = plt.subplots(figsize=(10, 4.5))
    ax3.plot(df["date"], df["visits"], label="Historical", color="#4C72B0", linewidth=1)
    ax3.plot(forecast_df["date"], forecast_df["forecast"], label="Forecast", color="#DD8452", linewidth=1.5)
    ax3.fill_between(
        forecast_df["date"],
        forecast_df["lower_bound"],
        forecast_df["upper_bound"],
        color="#DD8452",
        alpha=0.2,
        label="95% Confidence Interval",
    )
    ax3.set_xlabel("Date")
    ax3.set_ylabel("Visits")
    ax3.set_title("Website Traffic Forecast")
    ax3.legend()
    ax3.grid(alpha=0.3)
    st.pyplot(fig3)

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Avg. Forecasted Daily Visits", f"{int(forecast_df['forecast'].mean()):,}")
    col_b.metric("Total Forecasted Visits", f"{int(forecast_df['forecast'].sum()):,}")
    trend_change = forecast_df["forecast"].iloc[-1] - forecast_df["forecast"].iloc[0]
    col_c.metric("Trend Over Horizon", f"{trend_change:+,} visits")

    st.subheader("Forecast Data")
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    st.download_button(
        "⬇️ Download Forecast as CSV",
        data=forecast_df.to_csv(index=False).encode("utf-8"),
        file_name="traffic_forecast.csv",
        mime="text/csv",
    )

st.sidebar.markdown("---")
st.sidebar.caption(
    "Model: Holt-Winters Exponential Smoothing (additive trend + weekly seasonality). "
    "Works best with 2+ months of daily data."
)
