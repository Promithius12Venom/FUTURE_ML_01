import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np

# Load train and test CSV files, parse only 'order_date'
train = pd.read_csv('train_data.csv', parse_dates=['order_date'])
test = pd.read_csv('test_data.csv', parse_dates=['order_date'])

# Prepare data for Prophet - columns must be 'ds' and 'y'
train_prophet = train.rename(columns={'order_date': 'ds', 'Sales': 'y'})[['ds', 'y']]

# Initialize and fit the Prophet model
model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
model.fit(train_prophet)

# Create future dataframe for the test period length
future = model.make_future_dataframe(periods=len(test), freq='D')

# Generate forecast
forecast = model.predict(future)

# Extract forecast values corresponding to test period length
y_pred = forecast['yhat'].tail(len(test)).values
y_true = test['Sales'].values

# Calculate accuracy metrics
mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))

print(f'MAE: {mae:.2f}')
print(f'RMSE: {rmse:.2f}')

# Plot actual vs forecasted sales
plt.figure(figsize=(14,6))
plt.plot(test['order_date'], y_true, label='Actual Sales')
plt.plot(test['order_date'], y_pred, label='Forecasted Sales')
plt.xlabel('Order Date')
plt.ylabel('Sales')
plt.title('Prophet Forecast vs Actual Sales')
plt.legend()
plt.grid(True)
plt.show()

