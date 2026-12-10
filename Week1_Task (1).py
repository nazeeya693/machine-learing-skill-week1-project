# Sales Prediction Using Machine Learning
# Exported from Week1_Task.ipynb


# --- Notebook cell 1 ---
import pandas as pd

df = pd.read_csv("Sample - Superstore.csv", encoding='latin1')

print("Dataset Loaded Successfully!")

# --- Notebook cell 2 ---
df.head()

# --- Notebook cell 3 ---
# Check missing values
print("Missing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# --- Notebook cell 4 ---
# Remove duplicate rows
df = df.drop_duplicates()

print("Duplicate rows removed successfully!")

# Check duplicates again
print("Remaining duplicates:", df.duplicated().sum())

# --- Notebook cell 5 ---
# Check missing values
print(df.isnull().sum())

# --- Notebook cell 6 ---
# Remove rows containing missing values
df = df.dropna()

print("Missing values handled successfully!")
print(df.isnull().sum())

# --- Notebook cell 7 ---
# Remove extra spaces from text columns
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()

print("Extra spaces removed successfully!")

# --- Notebook cell 8 ---
# Check data types
print(df.dtypes)

# --- Notebook cell 9 ---
# Convert columns into datetime format
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])

print(df[['Order Date', 'Ship Date']].dtypes)

# --- Notebook cell 10 ---
# Convert date columns into datetime format
df['Order Date'] = pd.to_datetime(df['Order Date'])
df['Ship Date'] = pd.to_datetime(df['Ship Date'])

print("Date conversion completed!")
print(df[['Order Date', 'Ship Date']].dtypes)

# --- Notebook cell 11 ---
# Create a new column for total sales
df['Total Sales'] = df['Sales'] * df['Quantity']

print(df[['Sales', 'Quantity', 'Total Sales']].head())

# --- Notebook cell 12 ---
# Check final dataset information
print("Dataset Shape:", df.shape)

print("\nMissing Values:")
print(df.isnull().sum().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nFinal Dataset:")
display(df.head())

# --- Notebook cell 13 ---
# Save the cleaned dataset
df.to_csv("Cleaned_Superstore.csv", index=False)

print("Cleaned dataset saved successfully!")

# --- Notebook cell 14 ---
# Remove the unnecessary calculated column
df = df.drop(columns=['Total Sales'])

# Save the corrected dataset
df.to_csv("Cleaned_Superstore.csv", index=False)

print("Dataset corrected and saved successfully!")

# --- Notebook cell 15 ---
print("PROJECT: Superstore Dataset Analysis")
print("Dataset: Sample - Superstore.csv")
print("Tools Used: Python, Jupyter Notebook, Pandas, NumPy")

print("\nTasks Completed:")
print("1. Dataset Loading")
print("2. Data Previewing")
print("3. Missing Value Checking")
print("4. Duplicate Removal")
print("5. Handling Missing Values")
print("6. Removing Extra Spaces")
print("7. Checking Data Types")
print("8. Date Conversion")
print("9. Data Preprocessing")
print("10. Final Dataset Verification")
print("11. Saving Cleaned Dataset")

# --- Notebook cell 16 ---
import sys
!{sys.executable} -m pip install scikit-learn

# --- Notebook cell 17 ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

print("All ML libraries imported successfully!")

# --- Notebook cell 18 ---
# Create Order Month feature
df['Order_Month'] = df['Order Date'].dt.month

# Select input features
features = [
    'Quantity',
    'Discount',
    'Order_Month',
    'Segment',
    'Ship Mode',
    'Region',
    'Category',
    'Sub-Category'
]

# Input and target variables
X = df[features]
y = df['Sales']

print("Input Features:")
display(X.head())

print("\nTarget Variable:")
display(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

# --- Notebook cell 19 ---
# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# --- Notebook cell 20 ---
X_train_encoded = pd.get_dummies(X_train, drop_first=True)
X_test_encoded = pd.get_dummies(X_test, drop_first=True)

X_test_encoded = X_test_encoded.reindex(
    columns=X_train_encoded.columns,
    fill_value=0
)

print("Training Encoded Shape:", X_train_encoded.shape)
print("Testing Encoded Shape:", X_test_encoded.shape)

# --- Notebook cell 21 ---
model = LinearRegression()

model.fit(X_train_encoded, y_train)

print("Model training completed successfully!")

# --- Notebook cell 22 ---
y_pred = model.predict(X_test_encoded)

print("Sales prediction completed!")
print("First 10 Predictions:")
print(y_pred[:10])

# --- Notebook cell 23 ---
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

# --- Notebook cell 24 ---
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": y_pred
})

display(results.head(10))

# --- Notebook cell 25 ---
plt.figure(figsize=(8, 5))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.show()

# --- Notebook cell 26 ---
df.to_csv("Cleaned_Superstore.csv", index=False)

print("Cleaned dataset saved successfully!")
