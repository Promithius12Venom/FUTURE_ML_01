import pandas as pd
import numpy as np


# Load your data
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\cleaned_data.csv"
data = pd.read_csv(file_path, encoding='latin1')

# Check your dataframe columns
print("Columns:", data.columns)

# Rename 'Order Date' to 'date'
data.rename(columns={'Order Date': 'date'}, inplace=True)

# Convert 'date' from string/object to datetime
data['date'] = pd.to_datetime(data['date'])

# Use 'Sales'  and use 'ME' for period end monthly frequency
monthly_data = data.resample('ME', on='date')['Sales'].sum().reset_index()

# 1. 3-month rolling average
monthly_data['rolling_avg_3m'] = monthly_data['Sales'].rolling(window=3).mean()

# 2. Define example holiday and promotion periods (customize these dates as needed)
holiday_dates = pd.to_datetime(['2023-12-01', '2024-01-01'])
promotion_dates = pd.to_datetime(['2023-06-01', '2023-11-01'])

# 3. Create indicator variables for holiday/promotion months
monthly_periods = monthly_data['date'].dt.to_period('M')
holiday_periods = holiday_dates.to_period('M')
promotion_periods = promotion_dates.to_period('M')

monthly_data['is_holiday_month'] = monthly_periods.isin(holiday_periods).astype(int)
monthly_data['is_promotion_month'] = monthly_periods.isin(promotion_periods).astype(int)

# 4. Month&quarter features
monthly_data['month'] = monthly_data['date'].dt.month
monthly_data['quarter'] = monthly_data['date'].dt.quarter

# 5. Sine/cosine periodic features
monthly_data['sin_month'] = np.sin(2 * np.pi * monthly_data['month'] / 12)
monthly_data['cos_month'] = np.cos(2 * np.pi * monthly_data['month'] / 12)

# Convert 'date' column to datetime
data['date'] = pd.to_datetime(data['date'])

# Aggregate sales by month (monthly totals) using month end as grouping
monthly_totals = data.resample('ME', on='date')['Sales'].sum().reset_index()

monthly_data.to_csv('Data_structure_&_engineering.csv', index=False)


print(monthly_data.head())
