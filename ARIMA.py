import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import statsmodels.api as sm

# Load your train and test data CSVs
train = pd.read_csv('train_data.csv', parse_dates=['order_date'])
test = pd.read_csv('test_data.csv', parse_dates=['order_date'])

# Optional: set order_date as index for ease of timeseries operations
train.set_index('order_date', inplace=True)
test.set_index('order_date', inplace=True)

# Check train data sales series
y_train = train['Sales']
y_test = test['Sales']

# Fit ARIMA model (adjust order(p,d,q) as needed)
# Example uses order (5,1,0)
model = sm.tsa.ARIMA(y_train, order=(5,1,0))
arima_fit = model.fit()

# Forecast for test period length
forecast = arima_fit.forecast(steps=len(test))

# Evaluate forecast accuracy
mae = mean_absolute_error(y_test, forecast)
rmse = np.sqrt(mean_squared_error(y_test, forecast))

print(f'ARIMA MAE: {mae:.2f}')
print(f'ARIMA RMSE: {rmse:.2f}')

# Plot actual vs forecast
plt.figure(figsize=(14,7))
plt.plot(test.index, y_test, label='Actual Sales')
plt.plot(test.index, forecast, label='ARIMA Forecast')
plt.legend()
plt.title('ARIMA Forecast vs Actual Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.grid(True)
plt.show()
