import yfinance as yf
import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from arch import arch_model
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

def fetch_data(ticker, start_date, end_date):
    """
    Fetch historical stock data using Yahoo Finance.
    """
    data = yf.download(ticker, start=start_date, end=end_date)
    # Calculate daily returns
    data['Return'] = data['Close'].pct_change().dropna()
    return data.dropna()

def check_stationarity(timeseries):
    """
    Perform Dickey-Fuller test to check for stationarity.
    Null Hypothesis: Time series is non-stationary.
    """
    result = adfuller(timeseries, autolag='AIC')
    output = {
        'Test Statistic': result[0],
        'p-value': result[1],
        'Lags Used': result[2],
        'Number of Observations Used': result[3],
        'Critical Values': result[4]
    }
    is_stationary = result[1] <= 0.05
    return is_stationary, output

def fit_arima(train_data, p, d, q, steps=10):
    """
    Fit an ARIMA model and forecast the next `steps`.
    """
    model = ARIMA(train_data, order=(p, d, q))
    model_fit = model.fit()
    forecast = model_fit.forecast(steps=steps)
    return model_fit, forecast

def fit_garch(returns, p=1, q=1):
    """
    Fit a GARCH(p,q) model to predict volatility.
    Note: Returns should be scaled (e.g., multiplied by 100) for better convergence.
    """
    scaled_returns = returns * 100
    # Rescale returns to avoid optimizer warnings
    model = arch_model(scaled_returns, vol='Garch', p=p, q=q, rescale=False)
    model_fit = model.fit(disp='off')
    forecast = model_fit.forecast(horizon=5)
    return model_fit, forecast

def create_ml_features(data, lags=5):
    """
    Create lagged features for Machine Learning models.
    """
    df = data[['Close', 'Return']].copy()
    for i in range(1, lags + 1):
        df[f'Return_Lag_{i}'] = df['Return'].shift(i)
        df[f'Close_Lag_{i}'] = df['Close'].shift(i)
    # Target variable is next day's return
    df['Target_Return'] = df['Return'].shift(-1)
    return df.dropna()

def fit_ml_model(data, n_estimators=100, max_depth=None, lags=5):
    """
    Fit a Random Forest Regressor to predict next day's return.
    """
    df = create_ml_features(data, lags=lags)
    
    features = [col for col in df.columns if 'Lag' in col]
    X = df[features]
    y = df['Target_Return']
    
    # Chronological train-test split (80-20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    
    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    
    return model, predictions, y_test, mse, mae
