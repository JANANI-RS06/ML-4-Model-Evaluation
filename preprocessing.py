
import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_excel(
    "dataset/default of credit card clients.xls",
    header=1
)

# Separate features and target
X = df.drop(
    columns=["ID", "default payment next month"]
)

y = df["default payment next month"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())
