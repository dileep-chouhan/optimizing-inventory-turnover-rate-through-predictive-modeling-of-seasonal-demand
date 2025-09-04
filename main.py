import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
# --- 1. Synthetic Data Generation ---
# Generate synthetic data for sales over time, incorporating seasonality
np.random.seed(42)  # for reproducibility
dates = pd.date_range(start='2020-01-01', periods=365*3, freq='D')
sales = 100 + 50 * np.sin(2 * np.pi * np.arange(len(dates)) / 365) + 20 * np.random.randn(len(dates))
df = pd.DataFrame({'Date': dates, 'Sales': sales})
# --- 2. Data Preprocessing and Feature Engineering ---
df['Month'] = df['Date'].dt.month
df['Year'] = df['Date'].dt.year
df['DayOfYear'] = df['Date'].dt.dayofyear
# --- 3. Time Series Decomposition ---
# Decompose the time series into trend, seasonal, and residual components
decomposition = sm.tsa.seasonal_decompose(df['Sales'], model='additive', period=365)
trend = decomposition.trend
seasonal = decomposition.seasonal
residual = decomposition.resid
# --- 4. Model Building (Simple example -  Moving Average) ---
#Calculate a simple 7-day moving average to smooth the data
df['MovingAverage'] = df['Sales'].rolling(window=7).mean()
# --- 5. Visualization ---
# Plot the original time series and the moving average
plt.figure(figsize=(12, 6))
plt.plot(df['Date'], df['Sales'], label='Original Sales')
plt.plot(df['Date'], df['MovingAverage'], label='7-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.title('Sales with 7-Day Moving Average')
plt.legend()
plt.grid(True)
plt.tight_layout()
# Save the plot to a file
output_filename = 'sales_moving_average.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Plot the time series decomposition
plt.figure(figsize=(12, 8))
plt.subplot(411)
plt.plot(df['Date'], df['Sales'], label='Original')
plt.legend(loc='upper left')
plt.subplot(412)
plt.plot(df['Date'], trend, label='Trend')
plt.legend(loc='upper left')
plt.subplot(413)
plt.plot(df['Date'], seasonal, label='Seasonality')
plt.legend(loc='upper left')
plt.subplot(414)
plt.plot(df['Date'], residual, label='Residuals')
plt.legend(loc='upper left')
plt.tight_layout()
output_filename = 'time_series_decomposition.png'
plt.savefig(output_filename)
print(f"Plot saved to {output_filename}")
#Note:  This is a simplified example.  A more robust model (e.g., ARIMA, Prophet) would be needed for a real-world application.  
#Further analysis, model selection, and evaluation are necessary for optimal inventory management.