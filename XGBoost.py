import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

# Load data
train = pd.read_csv('train_data.csv', parse_dates=['order_date'])
test = pd.read_csv('test_data.csv', parse_dates=['order_date'])

# Feature engineering
for df in [train, test]:
    df['month'] = df['order_date'].dt.month
    df['day_of_week'] = df['order_date'].dt.dayofweek
    df['day'] = df['order_date'].dt.day
    df['year'] = df['order_date'].dt.year

# Create lag feature for train
train['lag_1'] = train['Sales'].shift(1)

# For test lag_1, append last row from train
last_train_row = train.iloc[[-1]]
test = pd.concat([last_train_row, test], ignore_index=True)
test['lag_1'] = test['Sales'].shift(1)
test = test.iloc[1:].reset_index(drop=True)

# Select features
features = ['month', 'day_of_week', 'day', 'year', 'lag_1']

# Ensure all features are numeric
for col in features:
    train[col] = pd.to_numeric(train[col], errors='coerce')
    test[col] = pd.to_numeric(test[col], errors='coerce')

X_train = train[features].dropna()
y_train = train.loc[X_train.index, 'Sales']
X_test = test[features].dropna()
y_test = test.loc[X_test.index, 'Sales']

# Train XGBoost model
model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
model.fit(X_train, y_train)

# Predict and evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f'XGBoost MAE: {mae:.2f}')
print(f'XGBoost RMSE: {rmse:.2f}')

# Plot actual vs predicted sales
plt.figure(figsize=(14,6))
plt.plot(test.loc[X_test.index, 'order_date'], y_test, label='Actual Sales')
plt.plot(test.loc[X_test.index, 'order_date'], y_pred, label='Predicted Sales')
plt.title('XGBoost Forecast vs Actual Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.grid(True)
plt.show()
