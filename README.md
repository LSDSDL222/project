# Financial Data Analysis Webapp

This project is a comprehensive financial data analysis tool designed for stock return prediction and volatility modeling. It fulfills the requirements for the Financial Computing group project.

## Features
- **Data Exploration**: Fetch historical stock data and check for stationarity (ADF Test).
- **Time Series Modeling**: Implement ARIMA for returns and GARCH for volatility.
- **Machine Learning**: Random Forest Regressor for non-linear return prediction.
- **Interactive UI**: Adjust model parameters dynamically using Streamlit.
- **Static Report**: Includes a detailed report (`report.html`) covering problem statements, model evaluation, and references.

## How to Run Locally
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Deployment to Streamlit Cloud
1. Upload this folder to a public GitHub repository.
2. Sign in to [Streamlit Cloud](https://share.streamlit.io/).
3. Click "New app" and select your GitHub repository, branch, and `app.py` as the main file.
4. Click "Deploy!"
