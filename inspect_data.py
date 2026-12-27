
import pandas as pd

# Load the dataset
df = pd.read_excel(
    "dataset/default of credit card clients.xls",
    header=1
)

# Dataset dimensions
print("Dataset Shape:", df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# First five rows
print("\nFirst 5 Rows:")
print(df.head())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Target distribution
target = "default payment next month"

print("\nTarget Class Distribution:")
print(df[target].value_counts())

print("\nTarget Class Percentage:")
print(df[target].value_counts(normalize=True) * 100)
