import pandas as pd

# Load your data
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\Sample - Superstore.csv"
df = pd.read_csv(file_path, encoding='latin1')

# Specify the date column name
date_col = 'Order Date'  # Replace with actual date column name

# Convert to datetime
df[date_col] = pd.to_datetime(df[date_col], errors='coerce')

# Align to daily granularity
df_daily = df.copy()
df_daily[date_col] = df_daily[date_col].dt.floor('D')  # Floor datetime to day

# Aggregate numeric columns by day (example sum)
daily_agg = df_daily.groupby(date_col).sum().reset_index()

# Align to weekly granularity (weeks start on Monday)
df_weekly = df.copy()
df_weekly[date_col] = df_weekly[date_col].dt.to_period('W').apply(lambda r: r.start_time)
weekly_agg = df_weekly.groupby(date_col).sum().reset_index()

# Align to monthly granularity (month start)
df_monthly = df.copy()
df_monthly[date_col] = df_monthly[date_col].dt.to_period('M').apply(lambda r: r.start_time)
monthly_agg = df_monthly.groupby(date_col).sum().reset_index()

# Save aggregated data if needed
daily_agg.to_csv('daily_aggregated.csv', index=False)
weekly_agg.to_csv('weekly_aggregated.csv', index=False)
monthly_agg.to_csv('monthly_aggregated.csv', index=False)
