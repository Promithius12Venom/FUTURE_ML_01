import pandas as pd

# Load your dataset
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\Sample - Superstore.csv"
df = pd.read_csv(file_path, encoding='latin1')

# Fill missing values for numeric columns with the mean
numeric_cols = df.select_dtypes(include='number').columns
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill missing values for categorical columns with the mode (most common value)
categorical_cols = df.select_dtypes(include='object').columns
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Forward fill for remaining missing values (good for time series)
df = df.ffill()

# Backward fill for any remaining missing values
df = df.bfill()

# Optionally, drop rows with any missing data still present
df = df.dropna()

# Save cleaned dataset
df.to_csv('cleaned_data.csv', index=False)
