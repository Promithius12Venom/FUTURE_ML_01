import pandas as pd

# Load your dataset
df = pd.read_csv('cleaned_data_no_outliers.csv')

# Show all column names to verify spelling/capitalization
print("Available columns:", df.columns.tolist())

# Standardize column names by stripping whitespace and converting to lowercase
df.columns = df.columns.str.strip().str.lower()

# If you suspect a date column, identify the correct name by printing column list
# For example, your date column may be named 'order date', 'date', 'invoice date', etc.
date_cols = [col for col in df.columns if 'date' in col]
print("Date columns found:", date_cols)

# Convert all columns containing 'date' in their name to datetime format
for col in date_cols:
    df[col] = pd.to_datetime(df[col], errors='coerce')

# Remove extra whitespace from all string columns
str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].str.strip()

# Remove unwanted symbols from numeric columns stored as strings (if any)
if 'sales' in df.columns:
    df['sales'] = df['sales'].replace('[\$,]', '', regex=True).astype(float)

# Convert postal codes to string type (if exists)
if 'postal code' in df.columns:
    df['postal code'] = df['postal code'].astype(str).str.strip()

# Save cleaned data
df.to_csv('Fixed_formatting_data.csv', index=False)

print("Formatting issues fixed and data saved to Fixed_formatting_data.csv.")
