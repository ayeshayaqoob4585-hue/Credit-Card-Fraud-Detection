
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Dataset
df = pd.read_csv("dataset/creditcard.csv")

print("Dataset Loaded Successfully!")

# Separate Features and Target
X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# Feature Scaling
scaler = StandardScaler()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

# Create Required Folders
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save Scaler
joblib.dump(scaler, "models/scaler.pkl")

# Save Training and Testing Data
X_train.to_csv("results/X_train.csv", index=False)
X_test.to_csv("results/X_test.csv", index=False)

y_train.to_csv("results/y_train.csv", index=False)
y_test.to_csv("results/y_test.csv", index=False)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY!")
print("Scaler saved in models/scaler.pkl")
print("Training and testing datasets saved in results folder.")
