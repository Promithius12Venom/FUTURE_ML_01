import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\Sample - Superstore.csv"
df = pd.read_csv(file_path, encoding='latin1')

# Visualize boxplots for numeric columns to identify outliers
numeric_cols = df.select_dtypes(include='number').columns
for col in numeric_cols:
    plt.figure()
    df.boxplot(column=col)
    plt.title(f'Boxplot for {col}')
    plt.show()

# Define a function to detect and cap outliers based on IQR
def handle_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Output count of detected outliers
    print(f'Outliers detected in {column}: {(data[column] < lower_bound).sum() + (data[column] > upper_bound).sum()}')
    
    # Cap outliers to lower and upper bounds
    data.loc[data[column] < lower_bound, column] = lower_bound
    data.loc[data[column] > upper_bound, column] = upper_bound

# Apply outlier handling on relevant numeric columns (e.g., Sales, Quantity, Profit)
for col in ['Sales', 'Quantity', 'Profit']:
    handle_outliers_iqr(df, col)

# Re-check boxplots post outlier treatment
for col in ['Sales', 'Quantity', 'Profit']:
    plt.figure()
    df.boxplot(column=col)
    plt.title(f'Boxplot after Outlier Handling for {col}')
    plt.show()

        # Check total number of duplicate rows
    num_duplicates = df.duplicated().sum()
    print(f'Total duplicate rows: {num_duplicates}')

# Remove duplicate rows, keeping the first occurrence
df_cleaned = df.drop_duplicates()

# Confirm duplicates removed
print(f'Dataset shape after duplicates removed: {df_cleaned.shape}')
df = df_cleaned


# Save cleaned data for further steps like feature engineering and modeling
df.to_csv('cleaned_data_no_outliers.csv', index=False)
