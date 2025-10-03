import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt


# Load cleaned data
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\cleaned_data.csv"
df = pd.read_csv(file_path, parse_dates=['Order Date'])
df.rename(columns={'Order Date': 'order_date'}, inplace=True)
df.set_index('order_date', inplace=True)

# Calculate split date (6 months before the last date)
last_date = df.index.max()
split_date = last_date - pd.DateOffset(months=6)

# Use boolean masks for train/test splits
train = df[df.index <= split_date]
test = df[df.index > split_date]

print(f"Train range: {train.index.min()} -- {train.index.max()}")
print(f"Test range: {test.index.min()} -- {test.index.max()}")
#optionally save to CSV
train.to_csv('train_data.csv')  
test.to_csv('test_data.csv')

