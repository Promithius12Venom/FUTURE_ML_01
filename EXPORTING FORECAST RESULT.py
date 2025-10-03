import pandas as pd
import numpy as np

# Load train DataFrame
train_file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\train_data.csv"
train = pd.read_csv(train_file_path)

# Load test DataFrame
test_file_path = r"C:\Users\ANURAG KUMAR\FUTURE_ML_01\test_data.csv"
test = pd.read_csv(test_file_path, parse_dates=['order_date'])

# Generate dummy predictions (replace with your actual model output)
y_pred = np.random.randint(10, 100, size=len(test))
test_with_pred = test.copy()
test_with_pred['Predicted_Sales'] = y_pred

train_with_pred = train.copy()
train_with_pred['Predicted_Sales'] = train_with_pred['Sales']

combined_results = pd.concat([train_with_pred, test_with_pred], ignore_index=True)

test_with_pred.to_csv('test_with_forecast.csv', index=False)
# combined_results.to_csv('all_with_forecast.csv', index=False)

print('Export complete: test_with_forecast.csv')
