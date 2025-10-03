import pandas as pd

# Load the dataset with correct encoding
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\Sample - Superstore.csv"
df = pd.read_csv(file_path, encoding='latin1')

# Configure pandas to display all columns and rows
pd.set_option('display.max_columns',21)   # Show all columns
pd.set_option('display.max_rows', 9993)      # Show all rows

# Print entire dataframe
print(df)
