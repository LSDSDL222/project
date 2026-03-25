import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from financial_models import (
    fetch_data, check_stationarity, fit_arima, fit_garch, fit_ml_model
)

st.set_page_config(page_title="Financial Data Analysis Webapp", layout="wide")

st.title("Financial Data Analysis: Return and Volatility Prediction")
st.markdown("""
**Problem Statement:** The project aims to forecast stock returns and volatility using classical time series models (ARIMA, GARCH) and machine learning (Random Forest).
We evaluate the constraints, stationarity conditions, and differences among these models to guide algorithmic trading strategies.
""")

# Sidebar settings
st.sidebar.header("Data Parameters")
ticker = st.sidebar.text_input("Stock Ticker", "AAPL")
start_date = st.sidebar.date_input("Start Date", datetime.today() - timedelta(days=365*3))
end_date = st.sidebar.date_input("End Date", datetime.today())

@st.cache_data
def load_data(ticker, start, end):
    return fetch_data(ticker, start, end)

data = load_data(ticker, start_date, end_date)

if data.empty:
    st.error("No data found for the selected ticker and dates.")
    st.stop()

# Basic Visualization
st.header("1. Data Exploration & Stationarity Check")
col1, col2 = st.columns(2)
with col1:
    st.subheader(f"{ticker} Closing Prices")
    fig = go.Figure(data=go.Scatter(x=data.index, y=data['Close'], mode='lines', name='Close Price'))
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader(f"{ticker} Daily Returns")
    fig2 = go.Figure(data=go.Scatter(x=data.index, y=data['Return'], mode='lines', name='Returns', line=dict(color='orange')))
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Stationarity Check (ADF Test)")
is_stationary, adf_output = check_stationarity(data['Return'].dropna())
if is_stationary:
    st.success("✅ The return series is stationary. Suitable for ARMA modeling.")
else:
    st.warning("⚠️ The return series is non-stationary. Differencing (d>0) is required.")
st.json(adf_output)


st.header("2. Simple Models: ARIMA for Returns")
st.sidebar.header("ARIMA Parameters")
p = st.sidebar.slider("AR (p)", 0, 5, 1)
d = st.sidebar.slider("I (d)", 0, 2, 0)
q = st.sidebar.slider("MA (q)", 0, 5, 1)
forecast_steps = st.sidebar.slider("Forecast Steps", 1, 30, 10)

if st.button("Fit ARIMA Model"):
    with st.spinner("Fitting ARIMA..."):
        try:
            arima_fit, arima_forecast = fit_arima(data['Return'].dropna(), p, d, q, steps=forecast_steps)
            st.success("ARIMA model fitted successfully.")
            
            st.write(arima_fit.summary().tables[1])
            
            # Plot forecast
            forecast_index = pd.date_range(start=data.index[-1] + timedelta(days=1), periods=forecast_steps, freq='B')
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=data.index[-100:], y=data['Return'].iloc[-100:], mode='lines', name='Historical Returns'))
            fig3.add_trace(go.Scatter(x=forecast_index, y=arima_forecast, mode='lines', name='ARIMA Forecast', line=dict(color='red')))
            st.plotly_chart(fig3, use_container_width=True)
        except Exception as e:
            st.error(f"Error fitting ARIMA: {e}")

st.header("3. Volatility Model: GARCH")
st.sidebar.header("GARCH Parameters")
garch_p = st.sidebar.slider("GARCH p", 1, 3, 1)
garch_q = st.sidebar.slider("GARCH q", 1, 3, 1)

if st.button("Fit GARCH Model"):
    with st.spinner("Fitting GARCH..."):
        garch_fit, garch_forecast = fit_garch(data['Return'].dropna(), p=garch_p, q=garch_q)
        st.success("GARCH model fitted successfully.")
        st.write(garch_fit.summary())
        
        # Plot conditional volatility
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=data.index, y=garch_fit.conditional_volatility, mode='lines', name='Conditional Volatility', line=dict(color='purple')))
        st.plotly_chart(fig4, use_container_width=True)

st.header("4. Proposed Model: Machine Learning for Prediction")
st.sidebar.header("ML Hyperparameters")
n_estimators = st.sidebar.slider("Number of Trees", 10, 200, 100)
max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
lags = st.sidebar.slider("Feature Lags", 1, 10, 5)

if st.button("Fit Random Forest Model"):
    with st.spinner("Training Machine Learning Model..."):
        ml_model, predictions, y_test, mse, mae = fit_ml_model(data, n_estimators, max_depth, lags)
        
        st.success("Random Forest trained successfully.")
        col_m1, col_m2 = st.columns(2)
        col_m1.metric("Mean Squared Error (MSE)", f"{mse:.6f}")
        col_m2.metric("Mean Absolute Error (MAE)", f"{mae:.6f}")
        
        # Plot Predictions vs Actual
        fig5 = go.Figure()
        fig5.add_trace(go.Scatter(x=y_test.index, y=y_test.values, mode='lines', name='Actual Returns', opacity=0.6))
        fig5.add_trace(go.Scatter(x=y_test.index, y=predictions, mode='lines', name='RF Predicted Returns', opacity=0.8, line=dict(color='green')))
        st.plotly_chart(fig5, use_container_width=True)

st.markdown("---")
st.header("5. Model Comparison & Conclusion")
st.markdown("""
* **ARIMA**: Best for capturing linear dependencies in stationary time series. Limited by its assumption of constant volatility.
* **GARCH**: Excellently models volatility clustering and heteroskedasticity (often present in financial data).
* **Random Forest (ML)**: Captures non-linear relationships and interactions among lagged features without strict assumptions about stationarity, but can overfit and lacks explainability compared to classical models.
""")

st.markdown("### References")
st.markdown("""
1. Tsay, R. S. (2010). *Analysis of Financial Time Series*. John Wiley & Sons.
2. Box, G. E. P., et al. (2015). *Time Series Analysis: Forecasting and Control*.
3. Scikit-learn documentation: Random Forest Regression.
""")
